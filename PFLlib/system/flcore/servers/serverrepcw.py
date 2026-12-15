"""
FedRepCW: FedRep (shared feature extractor, personal head) + class-wise
shrinkage of each client's personal head toward a class-wise global head.

Server, every round:
  * body: plain FedRep aggregation (unchanged).
  * head: for every class c, a global row built ONLY from the uploaded
    clients that hold c, weighted by their sample count of c:
        G_c = sum_k n_kc * W_k[c] / sum_k n_kc
    (rows no uploaded client holds keep their previous value; a row that
    has never had a holder is never used).

Client k, when it is selected (before evaluation and training):
        W_k[c] <- lam_kc * G_c + (1 - lam_kc) * W_k[c],
        lam_kc = tau / (tau + n_kc)
  so classes with many local images stay personal, rare classes borrow
  from the group, and classes with no local images take the group row.
  --cw_mix_bias 0 keeps the client's own bias (its own class prior) and
  only borrows the weight rows.

tau = 0 gives plain FedRep exactly (lam = 0 everywhere).
"""
import copy
import random
import torch
from flcore.servers.serverrep import FedRep
from utils.data_utils import read_client_data


class FedRepCW(FedRep):
    def __init__(self, args, times):
        super().__init__(args, times)
        self.tau = float(args.cw_tau)
        self.mix_bias = bool(args.cw_mix_bias)
        C = self.num_classes

        # per-client training counts, as the client itself sees them
        # (its own, possibly noisy, labels)
        rows = []
        for c in self.clients:
            if getattr(c, "_noisy_labels", None) is not None:
                labels = c._noisy_labels
            else:
                labels = torch.tensor([int(y) for _, y in read_client_data(
                    self.dataset, c.id, is_train=True, few_shot=self.few_shot)], dtype=torch.long)
            rows.append(torch.bincount(labels, minlength=C).float())
        self.counts = torch.stack(rows)                       # (K, C)
        self.id_to_idx = {c.id: k for k, c in enumerate(self.clients)}

        head = self.clients[0].model.head
        self.g_weight = torch.zeros_like(head.weight.data).cpu()
        self.g_bias = torch.zeros_like(head.bias.data).cpu()
        self.g_valid = torch.zeros(C, dtype=torch.bool)
        print(f"[FedRepCW] tau = {self.tau}, mix bias = {self.mix_bias}")

    # ------------------------------------------------------------------
    def send_models(self):
        super().send_models()                                  # shared body to everyone
        if self.tau <= 0 or not self.g_valid.any():
            return
        rows = self.g_valid.nonzero(as_tuple=True)[0]
        for client in self.selected_clients:
            n = self.counts[self.id_to_idx[client.id], rows]   # (R,)
            lam = (self.tau / (self.tau + n))
            W = client.model.head.weight.data
            b = client.model.head.bias.data
            dev = W.device
            lam_d = lam.to(dev)
            W[rows] = lam_d.unsqueeze(1) * self.g_weight[rows].to(dev) + (1 - lam_d.unsqueeze(1)) * W[rows]
            if self.mix_bias:
                b[rows] = lam_d * self.g_bias[rows].to(dev) + (1 - lam_d) * b[rows]

    def receive_models(self):
        assert (len(self.selected_clients) > 0)
        active_clients = random.sample(
            self.selected_clients, int((1 - self.client_drop_rate) * self.current_num_join_clients))

        self.uploaded_weights = []
        self.uploaded_models = []
        self.uploaded_heads = []
        self.uploaded_idx = []
        tot_samples = 0
        for client in active_clients:
            client_time_cost = client.train_time_cost['total_cost'] / client.train_time_cost['num_rounds'] + \
                client.send_time_cost['total_cost'] / client.send_time_cost['num_rounds']
            if client_time_cost <= self.time_threthold:
                tot_samples += client.train_samples
                self.uploaded_weights.append(client.train_samples)
                self.uploaded_models.append(client.model.base)
                self.uploaded_heads.append((client.model.head.weight.data.detach().cpu().clone(),
                                            client.model.head.bias.data.detach().cpu().clone()))
                self.uploaded_idx.append(self.id_to_idx[client.id])
        for i, w in enumerate(self.uploaded_weights):
            self.uploaded_weights[i] = w / tot_samples

    def aggregate_parameters(self):
        super().aggregate_parameters()                         # FedRep body aggregation
        if not self.uploaded_heads:
            return
        n = self.counts[self.uploaded_idx]                     # (U, C)
        Ws = torch.stack([w for w, _ in self.uploaded_heads])  # (U, C, D)
        bs = torch.stack([b for _, b in self.uploaded_heads])  # (U, C)
        tot = n.sum(dim=0)                                     # (C,)
        held = tot > 0
        wts = n / tot.clamp(min=1)                             # holder-only, count-weighted
        self.g_weight[held] = torch.einsum('uc,ucd->cd', wts, Ws)[held]
        self.g_bias[held] = (wts * bs).sum(dim=0)[held]
        self.g_valid |= held
