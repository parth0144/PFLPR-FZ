import copy
import os
import time
import h5py
import torch
from flcore.servers.serverpflpr import PFLPR


class PFLPRFZ(PFLPR):
    """
    PFLPRFZ: extends PFLPR with class-conditional (crisp / fuzzy / smooth)
    aggregation of the shared classifier head, and with class-level
    evaluation metrics.

    Motivation (see problem statement): PFLPR's rule
        w_k = exp(-alpha * ||phi_k - phi_g||_2)
    assigns ONE weight per client to the WHOLE head. A client holding
    few classes still drifts on the rows of classes it does not hold
    (every local sample is a negative example for them), which inflates
    its overall distance and can suppress its influence on the rows of
    classes it DOES hold and few other clients do. This class replaces
    that single scalar with a per-client, per-class weight.

    --agg_mode selects the aggregation rule (all compared on the same
    codebase / same client / same eval so the ablation is fair):

      "count"  - sample-count weighted average, WHOLE head (FedAvg-style
                 baseline; ignores per-class structure entirely).
      "pflpr"  - PFLPR's own rule (Eq. 8-10), WHOLE head. Reuses
                 PFLPR.aggregate_parameters() unchanged.
      "crisp"  - per-class row aggregation, weight = client's sample
                 count for that class (the omega rule in the write-up,
                 with lambda controlling how much weight non-holders keep).
      "fuzzy"  - per-class row aggregation, weight = fuzzy reliability
                 (support x deviation, Takagi-Sugeno) x sample count.
      "smooth" - same two inputs as "fuzzy", combined with a plain
                 formula instead of fuzzy rules. Non-fuzzy control arm:
                 isolates whether "fuzzy" beats "smooth" because of the
                 fuzzy inference itself, or just because it uses the two
                 inputs (support, deviation) at all.
    """

    # 3x3 Takagi-Sugeno rule table: rows = support {LOW,MED,HIGH},
    # columns = deviation {CLOSE,MODERATE,FAR}. See problem statement.
    RULES = torch.tensor([
        [0.60, 0.35, 0.10],
        [0.85, 0.70, 0.45],
        [1.00, 0.90, 0.75],
    ])
    # "fuzzy_v2" (declared BEFORE the noisy-client runs, 2026-12-04):
    # same CLOSE column, but a far-off row loses much more trust, also
    # when the client has many examples (MANY/FAR 0.75 -> 0.35), and the
    # weight is r * log(1 + n) instead of r * n, so the count no longer
    # swamps the trust score. Reported next to "fuzzy" (v1), never instead.
    RULES_V2 = torch.tensor([
        [0.60, 0.30, 0.05],
        [0.85, 0.55, 0.20],
        [1.00, 0.75, 0.35],
    ])
    # fixed support breakpoints, in raw sample counts (log-scaled below):
    # a count means the same thing every round, so these do not adapt.
    SUPPORT_BREAKPOINTS = (5.0, 25.0, 100.0)

    def __init__(self, args, times):
        super().__init__(args, times)

        self.agg_mode = getattr(args, 'agg_mode', 'pflpr')
        # lambda in [0,1]: influence a non-holder still gets on a class
        # row it has zero samples of (0 = excluded entirely). Used by
        # "crisp", "fuzzy" and "smooth".
        self.nonholder_lambda = getattr(args, 'nonholder_lambda', 0.0)
        # gamma for the "smooth" control arm's r = exp(-gamma * dev / (1+supp))
        self.fuzzy_gamma = getattr(args, 'fuzzy_gamma', 1.0)
        # sensitivity study: defaults reproduce the class constants above
        self.support_bp = tuple(getattr(args, 'support_bp', self.SUPPORT_BREAKPOINTS))
        self.dev_pct = list(getattr(args, 'dev_pct', [0.1, 0.5, 0.9]))
        shift = getattr(args, 'rule_shift', 0.0)
        self.rules = (self.RULES + shift).clamp(0.05, 1.0) if shift else self.RULES

        # id -> client, so we can pull sample_per_class for whoever was
        # actually sampled+uploaded this round (receive_models() only
        # keeps ids/weights/models, not the client objects themselves)
        self.id_to_client = {c.id: c for c in self.clients}

        # Definition 1 (write-up): client support of class c = number of
        # clients that hold at least one training sample of c. The
        # under-represented classes are the ceil(C/3) classes with the
        # lowest client support (ties broken by fewer total samples).
        C = self.num_classes
        counts_all = torch.stack([c.sample_per_class for c in self.clients])  # (K, C)
        # sanity check: every client's class counts cover ALL its training images
        bad = [c.id for c in self.clients if int(c.sample_per_class.sum()) != c.train_samples]
        print("[PFLPRFZ] class counts cover all training images:",
              "yes" if not bad else f"NO for clients {bad}")
        self.client_support = (counts_all > 0).sum(dim=0)                     # (C,)
        total_samples = counts_all.sum(dim=0)
        n_under = max(1, -(-C // 3))
        order = sorted(range(C), key=lambda c: (self.client_support[c].item(),
                                                total_samples[c].item(), c))
        self.underrep_classes = torch.tensor(order[:n_under])
        print("[PFLPRFZ] client support per class:", self.client_support.tolist())
        print("[PFLPRFZ] under-represented classes (lowest client support):",
              self.underrep_classes.tolist())

        # running deviation-percentile fallback for classes with < 3
        # holders in the current round (percentiles are meaningless then)
        self._prev_dev_bp = {}

        # per-round class-level metrics, for the plots/tables the base
        # PFLPR evaluation does not produce
        self.rs_worst_class_recall = []
        self.rs_mean_recall_underrep = []
        self.rs_macro_f1 = []
        self.rs_worst_client_acc = []
        # per-class recall at every evaluation round: list of length-C lists
        # (NaN where a class has no test samples) + last confusion matrix
        self.rs_class_recall = []
        self.last_confusion = None
        # filled only when some clients have noisy labels
        self.rs_clean_acc = []
        self.rs_noisy_acc = []
        self.noisy_client_ids = [c.id for c in self.clients if getattr(c, 'is_noisy', False)]
        if self.noisy_client_ids:
            print("[PFLPRFZ] clients with noisy labels:", self.noisy_client_ids)

        print(f"\n[PFLPRFZ] aggregation mode = {self.agg_mode}, "
              f"nonholder_lambda = {self.nonholder_lambda}")
        print(f"[PFLPRFZ] alpha = {self.alpha}, lamda = {args.lamda}, support_bp = {self.support_bp}, "
              f"dev_pct = {self.dev_pct}, rules = {self.rules.tolist()}, "
              f"hetero = {getattr(args, 'hetero_models', 0)}")

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------
    def aggregate_parameters(self):
        if self.agg_mode == 'pflpr':
            # reuse PFLPR's Eq. 8-10 exactly, unchanged
            return super().aggregate_parameters()

        assert len(self.uploaded_models) > 0
        C = self.num_classes

        if self.agg_mode == 'count':
            self._aggregate_whole_head_by_count()
            return

        # "crisp" / "fuzzy" / "smooth": per-class row aggregation
        heads = self.uploaded_models
        counts = torch.stack([
            self.id_to_client[cid].sample_per_class for cid in self.uploaded_ids
        ])  # (N_clients, C)

        new_weight = self.global_head.weight.data.clone()
        new_bias = self.global_head.bias.data.clone()

        for c in range(C):
            holder_idx = (counts[:, c] > 0).nonzero(as_tuple=True)[0]
            if len(holder_idx) == 0:
                continue  # no participating client holds class c: keep previous row

            support = counts[holder_idx, c]

            if self.agg_mode == 'crisp':
                w_row = support.clone()
            elif self.agg_mode == 'crisp_log':
                # control for fuzzy_v2: the log count alone, no trust
                w_row = torch.log1p(support)
            else:  # 'fuzzy', 'fuzzy_v2' or 'smooth'
                # .cpu(): head weights live on the training device (cuda/mps)
                # but the counts and fuzzy tables are CPU tensors; keep the
                # whole reliability computation on CPU to avoid device mixes
                deviation = torch.stack([
                    torch.norm(heads[i].weight.data[c] - self.global_head.weight.data[c])
                    for i in holder_idx
                ]).cpu()
                if self.agg_mode == 'fuzzy':
                    r = self._fuzzy_reliability(support, deviation, c)
                    w_row = r * support
                elif self.agg_mode == 'fuzzy_v2':
                    r = self._fuzzy_reliability(support, deviation, c, rules=self.RULES_V2)
                    w_row = r * torch.log1p(support)
                else:
                    r = self._smooth_reliability(support, deviation)
                    w_row = r * support

            # non-holders keep a small, controllable share of the row
            nonholder_idx = (counts[:, c] == 0).nonzero(as_tuple=True)[0]
            if self.nonholder_lambda > 0 and len(nonholder_idx) > 0:
                mean_support = counts.sum(dim=1) / C
                extra_idx = torch.cat([holder_idx, nonholder_idx])
                extra_w = torch.cat([
                    w_row, self.nonholder_lambda * mean_support[nonholder_idx]
                ])
            else:
                extra_idx, extra_w = holder_idx, w_row

            extra_w = extra_w / extra_w.sum()
            row_w = torch.zeros_like(self.global_head.weight.data[c])
            row_b = torch.zeros_like(self.global_head.bias.data[c])
            for i, w in zip(extra_idx.tolist(), extra_w.tolist()):
                row_w += w * heads[i].weight.data[c]
                row_b += w * heads[i].bias.data[c]
            new_weight[c] = row_w
            new_bias[c] = row_b

        self.global_head.weight.data = new_weight
        self.global_head.bias.data = new_bias

    def _aggregate_whole_head_by_count(self):
        """Arm B: plain sample-count weighted average of the whole head."""
        total = sum(self.uploaded_weights)
        weights = [w / total for w in self.uploaded_weights]

        new_head = copy.deepcopy(self.uploaded_models[0])
        for p in new_head.parameters():
            p.data.zero_()
        for w, head in zip(weights, self.uploaded_models):
            for sp, cp in zip(new_head.parameters(), head.parameters()):
                sp.data += cp.data.clone() * w
        self.global_head = new_head

    # ------------------------------------------------------------------
    # Fuzzy / smooth reliability
    # ------------------------------------------------------------------
    def _triangular_sets(self, x, lo, mid, hi):
        low = ((mid - x) / (mid - lo + 1e-8)).clamp(0, 1)
        high = ((x - mid) / (hi - mid + 1e-8)).clamp(0, 1)
        med = 1 - torch.maximum(low, high)
        return torch.stack([low, med, high], dim=-1)  # (N, 3)

    def _fuzzy_reliability(self, support, deviation, class_idx, rules=None):
        if rules is None:
            rules = self.rules
        s = torch.log1p(support)
        s_bp = torch.log1p(torch.tensor(self.support_bp))
        mu_support = self._triangular_sets(s, *s_bp)  # (N, 3)

        if len(deviation) >= 3:
            d_bp = torch.quantile(deviation, torch.tensor(self.dev_pct))
            self._prev_dev_bp[class_idx] = d_bp
        else:
            d_bp = self._prev_dev_bp.get(
                class_idx, torch.tensor([0.0, deviation.mean().item(), deviation.max().item() + 1e-6])
            )
        mu_dev = self._triangular_sets(deviation, *d_bp)  # (N, 3)

        fire = mu_support.unsqueeze(2) * mu_dev.unsqueeze(1)  # (N, 3, 3), product t-norm
        r = (fire * rules).sum(dim=(1, 2)) / fire.sum(dim=(1, 2)).clamp(min=1e-8)
        return r

    def _smooth_reliability(self, support, deviation):
        s = support / support.max()
        d = deviation / deviation.max().clamp(min=1e-8)
        return torch.exp(-self.fuzzy_gamma * d / (1 + s))

    # ------------------------------------------------------------------
    # Class-level evaluation (worst-class recall, macro-F1, etc.)
    # ------------------------------------------------------------------
    def evaluate(self, acc=None, loss=None):
        super().evaluate(acc=acc, loss=loss)
        self.evaluate_class_metrics()

    def evaluate_class_metrics(self, underrep_tertile=1):
        C = self.num_classes
        confusion = torch.zeros(C, C)
        client_accs = []

        # accuracy split by clean / noisy clients (label-noise test only)
        group_correct = {False: 0.0, True: 0.0}
        group_total = {False: 0.0, True: 0.0}
        for client in self.clients:
            cm = client.test_metrics_per_class()
            confusion += cm
            n = cm.sum().item()
            client_accs.append((torch.diag(cm).sum().item() / n) if n > 0 else float('nan'))
            noisy = bool(getattr(client, 'is_noisy', False))
            group_correct[noisy] += torch.diag(cm).sum().item()
            group_total[noisy] += n
        if group_total[True] > 0:
            clean_acc = group_correct[False] / max(group_total[False], 1)
            noisy_acc = group_correct[True] / group_total[True]
            self.rs_clean_acc.append(clean_acc)
            self.rs_noisy_acc.append(noisy_acc)
            print("Accuracy on clean clients: {:.4f}, on noisy clients: {:.4f}".format(clean_acc, noisy_acc))

        support = confusion.sum(dim=1)          # true-class totals: how many test samples of class c
        predicted_as = confusion.sum(dim=0)      # how many samples were predicted as class c
        tp = torch.diag(confusion)

        recall = torch.where(support > 0, tp / support.clamp(min=1), torch.full((C,), float('nan')))
        precision = torch.where(predicted_as > 0, tp / predicted_as.clamp(min=1), torch.full((C,), float('nan')))
        f1 = torch.where((precision + recall) > 0,
                          2 * precision * recall / (precision + recall).clamp(min=1e-8),
                          torch.zeros(C))
        valid = ~torch.isnan(recall)

        # recall on the under-represented classes defined by CLIENT support
        # (Definition 1), skipping any with no test samples anywhere
        ur = self.underrep_classes
        ur_recall = recall[ur]
        underrep_recall = ur_recall[~torch.isnan(ur_recall)]

        worst_class = recall[valid].min().item()
        mean_underrep = underrep_recall.mean().item() if len(underrep_recall) else float('nan')
        worst_client = min(a for a in client_accs if a == a)  # skip NaNs

        self.rs_worst_class_recall.append(worst_class)
        self.rs_mean_recall_underrep.append(mean_underrep)
        self.rs_macro_f1.append(f1[valid].mean().item())
        self.rs_worst_client_acc.append(worst_client)
        self.rs_class_recall.append(recall.tolist())
        self.last_confusion = confusion.clone()

        print("Worst-class recall: {:.4f}".format(worst_class))
        print("Mean recall on under-represented classes: {:.4f}".format(mean_underrep))
        print("Macro-F1: {:.4f}".format(f1[valid].mean().item()))
        print("Worst-client accuracy: {:.4f}".format(worst_client))

    def save_results(self):
        algo = self.dataset + "_" + self.algorithm
        result_path = "../results/"
        if not os.path.exists(result_path):
            os.makedirs(result_path)

        if len(self.rs_test_acc):
            algo = algo + "_" + self.goal + "_" + str(self.times)
            file_path = result_path + "{}.h5".format(algo)
            print("File path: " + file_path)

            with h5py.File(file_path, 'w') as hf:
                hf.create_dataset('rs_test_acc', data=self.rs_test_acc)
                hf.create_dataset('rs_test_auc', data=self.rs_test_auc)
                hf.create_dataset('rs_train_loss', data=self.rs_train_loss)
                hf.create_dataset('rs_worst_class_recall', data=self.rs_worst_class_recall)
                hf.create_dataset('rs_mean_recall_underrep', data=self.rs_mean_recall_underrep)
                hf.create_dataset('rs_macro_f1', data=self.rs_macro_f1)
                hf.create_dataset('rs_worst_client_acc', data=self.rs_worst_client_acc)
                hf.create_dataset('rs_class_recall', data=torch.tensor(self.rs_class_recall).numpy())
                hf.create_dataset('final_confusion', data=self.last_confusion.numpy())
                hf.create_dataset('underrep_classes', data=self.underrep_classes.numpy())
                hf.create_dataset('client_support', data=self.client_support.numpy())
                if self.noisy_client_ids:
                    hf.create_dataset('rs_clean_acc', data=self.rs_clean_acc)
                    hf.create_dataset('rs_noisy_acc', data=self.rs_noisy_acc)
                    hf.create_dataset('noisy_client_ids', data=self.noisy_client_ids)
