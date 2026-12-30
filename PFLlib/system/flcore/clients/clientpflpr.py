import copy
import torch
import numpy as np
import time
from flcore.clients.clientbase import Client
from utils.data_utils import read_client_data


class clientPFLPR(Client):
    """
    Client for PFLPR: Personalized Federated Learning with Prototype
    Representation and Robust Aggregation.

    The feature extractor (self.model.base) is trained fully locally and
    never leaves the client. Only the classifier (self.model.head) is
    uploaded to the server for robust aggregation.
    """
    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)

        # mixed architectures: client k takes feature extractor k mod 4
        if getattr(args, 'hetero_models', 0):
            self.model.base = copy.deepcopy(args.hetero_bases[id % len(args.hetero_bases)])
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate)
            self.learning_rate_scheduler = torch.optim.lr_scheduler.ExponentialLR(
                optimizer=self.optimizer, gamma=args.learning_rate_decay_gamma)

        # weight of the prototype alignment loss in the joint loss (Eq. 6)
        self.lamda = args.lamda

        # per-class sample counts, used by PFLPRFZ (crisp / fuzzy / smooth
        # per-class aggregation) to decide how much this client should
        # influence each row of the shared head.
        # Counted over the FULL training list, not the batched loader: the
        # loader shuffles and drops the last partial batch (drop_last=True),
        # which left up to batch_size-1 random images uncounted and could
        # make a client with very few images of a class look like a
        # non-holder (fixed 2026-12-04). With label noise on, the client
        # counts its own (noisy) labels, as a real client would.
        if self._noisy_labels is not None:
            labels = self._noisy_labels
        else:
            labels = torch.tensor([int(y) for _, y in read_client_data(
                self.dataset, self.id, is_train=True, few_shot=self.few_shot)], dtype=torch.long)
        self.sample_per_class = torch.bincount(labels, minlength=self.num_classes).float()

    def train(self):
        trainloader = self.load_train_data()
        start_time = time.time()

        self.model.train()

        max_local_epochs = self.local_epochs
        if self.train_slow:
            max_local_epochs = np.random.randint(1, max_local_epochs // 2)

        for epoch in range(max_local_epochs):
            for i, (x, y) in enumerate(trainloader):
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                if self.train_slow:
                    time.sleep(0.1 * np.abs(np.random.rand()))

                rep = self.model.base(x)
                output = self.model.head(rep)

                loss = self.loss(output, y)
                loss += self.lamda * self.prototype_loss(rep, y)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        if self.learning_rate_decay:
            self.learning_rate_scheduler.step()

        self.train_time_cost['num_rounds'] += 1
        self.train_time_cost['total_cost'] += time.time() - start_time

    def prototype_loss(self, rep, y):
        """
        Eq. (3)-(4) of PFLPR: the prototype for class c is the mean feature
        of that class within the current batch. Pulling each sample's
        feature toward its own class prototype improves intra-class
        compactness and counters the representation bias caused by
        non-IID local data.
        """
        proto_targets = torch.zeros_like(rep)
        for c in torch.unique(y):
            idx = (y == c)
            # detach: the prototype is a target, not a learnable parameter
            proto_targets[idx] = rep[idx].mean(dim=0).detach()

        return torch.mean(torch.sum((rep - proto_targets) ** 2, dim=1))

    def set_parameters(self, head):
        # only the classifier is received from the server (Sect. 4.4, step 4)
        for new_param, old_param in zip(head.parameters(), self.model.head.parameters()):
            old_param.data = new_param.data.clone()

    def test_metrics_per_class(self):
        """
        Full confusion matrix on this client's own test set:
        confusion[true_c, pred_c] = count. From this the server can
        derive per-class recall, precision, and macro-F1 — metrics the
        original PFLPR evaluation does not report, since
        serverbase.test_metrics() only returns an aggregate accuracy.
        """
        testloader = self.load_test_data()
        self.model.eval()

        C = self.num_classes
        confusion = torch.zeros(C, C)  # rows = true label, cols = predicted label
        with torch.no_grad():
            for x, y in testloader:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device).cpu()
                pred = torch.argmax(self.model(x), dim=1).cpu()
                idx = y * C + pred
                confusion += torch.bincount(idx, minlength=C * C).view(C, C).float()

        return confusion
