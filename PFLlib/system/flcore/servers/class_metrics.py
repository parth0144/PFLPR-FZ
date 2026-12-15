"""
Class-level metrics for ANY PFLlib server, so the baselines (LG-FedAvg,
FedRep, FedROD, FedProto, FedGH, FedPAC) report exactly the same numbers
as PFLPRFZ: worst-class recall, mean recall on under-represented classes,
macro-F1, worst-client accuracy, per-class recall, and (in label-noise
runs) accuracy on clean vs noisy clients.

Usage (main.py, after the server is built, with --class_metrics):
    attach_class_metrics(server)

The server's own train loop is unchanged: it still calls self.evaluate()
and self.save_results(); the mixin adds the extra metrics on top and
writes them into the same .h5 file.
"""
import math
import os
import h5py
import torch
from utils.data_utils import read_client_data


def _client_logits(client, x):
    """Scores the client would use to predict, following its own test_metrics()."""
    name = type(client).__name__
    model = client.model
    if name == "clientROD":
        rep = model.base(x)
        return model.head(rep) + client.head(rep)
    if name == "clientProto":
        protos = client.global_protos
        if protos is None:
            return None
        rep = model.base(x)
        scores = torch.full((x.shape[0], client.num_classes), float("-inf"), device=rep.device)
        for j, p in protos.items():
            if type(p) != type([]):
                # same distance as clientProto.test_metrics (MSE), negated
                scores[:, j] = -((rep - p.to(rep.device)) ** 2).mean(dim=1)
        return scores
    return model(x)


def client_confusion(client):
    """confusion[true, pred] on the client's own test split, or None if it cannot predict yet."""
    C = client.num_classes
    confusion = torch.zeros(C, C)
    client.model.eval()
    with torch.no_grad():
        for x, y in client.load_test_data():
            if type(x) == type([]):
                x[0] = x[0].to(client.device)
            else:
                x = x.to(client.device)
            logits = _client_logits(client, x)
            if logits is None:
                return None
            pred = torch.argmax(logits, dim=1).cpu()
            y = y.cpu()
            confusion += torch.bincount(y * C + pred, minlength=C * C).view(C, C).float()
    return confusion


class ClassMetricsMixin:
    def _init_class_metrics(self):
        C = self.num_classes
        counts = torch.zeros(len(self.clients), C)
        for k, client in enumerate(self.clients):
            for _, y in read_client_data(self.dataset, client.id, is_train=True, few_shot=self.few_shot):
                counts[k, int(y)] += 1
        # same definition as PFLPRFZ: the ceil(C/3) classes held by the
        # fewest clients, ties broken by fewer training images
        self.client_support = (counts > 0).sum(dim=0)
        # per-client training counts, to split each client's test images by
        # how many training images of that class the SAME client has
        self._cm_counts = counts
        total = counts.sum(dim=0)
        order = sorted(range(C), key=lambda c: (self.client_support[c].item(), total[c].item(), c))
        self.underrep_classes = torch.tensor(order[:max(1, -(-C // 3))])
        self.noisy_client_ids = [c.id for c in self.clients if getattr(c, "is_noisy", False)]

        self.rs_worst_class_recall = []
        self.rs_mean_recall_underrep = []
        self.rs_macro_f1 = []
        self.rs_worst_client_acc = []
        self.rs_class_recall = []
        self.rs_clean_acc = []
        self.rs_noisy_acc = []
        self.rs_rare_recall = []      # class has 1-19 training images on that client
        self.rs_absent_recall = []    # class has 0 training images on that client
        self.rs_abundant_acc = []     # class has >= 100 training images on that client
        self.last_confusion = torch.zeros(C, C)

    def evaluate(self, acc=None, loss=None):
        super().evaluate(acc=acc, loss=loss)
        if getattr(self, "eval_new_clients", False):
            return
        self._class_metrics()

    def _class_metrics(self):
        C = self.num_classes
        nan = float("nan")
        confusion = torch.zeros(C, C)
        client_accs = []
        g_correct = {False: 0.0, True: 0.0}
        g_total = {False: 0.0, True: 0.0}
        bands = {"rare": [0.0, 0.0], "absent": [0.0, 0.0], "abundant": [0.0, 0.0]}
        for k, client in enumerate(self.clients):
            cm = client_confusion(client)
            if cm is None:  # e.g. FedProto before the first prototypes exist
                for lst in (self.rs_worst_class_recall, self.rs_mean_recall_underrep,
                            self.rs_macro_f1, self.rs_worst_client_acc):
                    lst.append(nan)
                self.rs_class_recall.append([nan] * C)
                for lst in (self.rs_rare_recall, self.rs_absent_recall, self.rs_abundant_acc):
                    lst.append(nan)
                if self.noisy_client_ids:
                    self.rs_clean_acc.append(nan)
                    self.rs_noisy_acc.append(nan)
                return
            confusion += cm
            cnt = self._cm_counts[k]
            for band, mask in (("rare", (cnt >= 1) & (cnt < 20)), ("absent", cnt == 0),
                               ("abundant", cnt >= 100)):
                bands[band][0] += torch.diag(cm)[mask].sum().item()
                bands[band][1] += cm[mask].sum().item()
            n = cm.sum().item()
            client_accs.append(torch.diag(cm).sum().item() / n if n > 0 else nan)
            noisy = bool(getattr(client, "is_noisy", False))
            g_correct[noisy] += torch.diag(cm).sum().item()
            g_total[noisy] += n

        support = confusion.sum(dim=1)
        predicted = confusion.sum(dim=0)
        tp = torch.diag(confusion)
        recall = torch.where(support > 0, tp / support.clamp(min=1), torch.full((C,), nan))
        precision = torch.where(predicted > 0, tp / predicted.clamp(min=1), torch.full((C,), nan))
        f1 = torch.where((precision + recall) > 0,
                         2 * precision * recall / (precision + recall).clamp(min=1e-8),
                         torch.zeros(C))
        valid = ~torch.isnan(recall)
        ur = recall[self.underrep_classes]
        ur = ur[~torch.isnan(ur)]

        self.rs_worst_class_recall.append(recall[valid].min().item())
        self.rs_mean_recall_underrep.append(ur.mean().item() if len(ur) else nan)
        self.rs_macro_f1.append(f1[valid].mean().item())
        self.rs_worst_client_acc.append(min(a for a in client_accs if not math.isnan(a)))
        self.rs_class_recall.append(recall.tolist())
        self.last_confusion = confusion
        self.rs_rare_recall.append(bands["rare"][0] / bands["rare"][1] if bands["rare"][1] else nan)
        self.rs_absent_recall.append(bands["absent"][0] / bands["absent"][1] if bands["absent"][1] else nan)
        self.rs_abundant_acc.append(bands["abundant"][0] / bands["abundant"][1] if bands["abundant"][1] else nan)
        print("Rare-class recall (1-19 train imgs on client): {:.4f}".format(self.rs_rare_recall[-1]))
        if self.noisy_client_ids:
            self.rs_clean_acc.append(g_correct[False] / max(g_total[False], 1))
            self.rs_noisy_acc.append(g_correct[True] / max(g_total[True], 1))

        print("Worst-class recall: {:.4f}".format(self.rs_worst_class_recall[-1]))
        print("Macro-F1: {:.4f}".format(self.rs_macro_f1[-1]))
        print("Worst-client accuracy: {:.4f}".format(self.rs_worst_client_acc[-1]))

    def save_results(self):
        super().save_results()
        if not len(self.rs_test_acc):
            return
        name = "{}_{}_{}_{}".format(self.dataset, self.algorithm, self.goal, self.times)
        file_path = os.path.join("../results/", name + ".h5")
        with h5py.File(file_path, "a") as hf:
            hf.create_dataset("rs_worst_class_recall", data=self.rs_worst_class_recall)
            hf.create_dataset("rs_mean_recall_underrep", data=self.rs_mean_recall_underrep)
            hf.create_dataset("rs_macro_f1", data=self.rs_macro_f1)
            hf.create_dataset("rs_worst_client_acc", data=self.rs_worst_client_acc)
            hf.create_dataset("rs_class_recall", data=torch.tensor(self.rs_class_recall).numpy())
            hf.create_dataset("final_confusion", data=self.last_confusion.numpy())
            hf.create_dataset("underrep_classes", data=self.underrep_classes.numpy())
            hf.create_dataset("client_support", data=self.client_support.numpy())
            hf.create_dataset("rs_rare_recall", data=self.rs_rare_recall)
            hf.create_dataset("rs_absent_recall", data=self.rs_absent_recall)
            hf.create_dataset("rs_abundant_acc", data=self.rs_abundant_acc)
            if self.noisy_client_ids:
                hf.create_dataset("rs_clean_acc", data=self.rs_clean_acc)
                hf.create_dataset("rs_noisy_acc", data=self.rs_noisy_acc)
                hf.create_dataset("noisy_client_ids", data=self.noisy_client_ids)


def attach_class_metrics(server):
    """Give an already-built server the class-level metrics, without touching its own code."""
    cls = type(server)
    server.__class__ = type(cls.__name__, (ClassMetricsMixin, cls), {})
    server._init_class_metrics()
    return server
