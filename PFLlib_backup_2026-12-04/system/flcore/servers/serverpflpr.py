import copy
import random
import time
import torch
from flcore.clients.clientpflpr import clientPFLPR
from flcore.servers.serverbase import Server


class PFLPR(Server):
    """
    PFLPR: Personalized Federated Learning with Prototype Representation
    and Robust Aggregation.

    Only classifier (head) parameters are exchanged between clients and
    the server; each client's feature extractor (base) stays local and
    personalized, so the scheme also tolerates heterogeneous backbones
    across clients. The server aggregates classifiers with weights based
    on how close each client's classifier is to the current global one
    (Eqs. 8-10), instead of plain sample-count weighting.
    """
    def __init__(self, args, times):
        super().__init__(args, times)

        # select slow clients
        self.set_slow_clients()
        self.set_clients(clientPFLPR)

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")

        self.Budget = []
        # controls how sharply distance penalizes a client's weight (Eq. 9)
        self.alpha = args.alpha
        self.global_head = copy.deepcopy(self.clients[0].model.head)

    def train(self):
        for i in range(self.global_rounds+1):
            s_t = time.time()
            self.selected_clients = self.select_clients()
            self.send_models()

            if i % self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                print("\nEvaluate personalized models")
                self.evaluate()

            for client in self.selected_clients:
                client.train()

            self.receive_models()
            self.aggregate_parameters()

            self.Budget.append(time.time() - s_t)
            print('-'*25, 'time cost', '-'*25, self.Budget[-1])

            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break

        print("\nBest accuracy.")
        print(max(self.rs_test_acc))
        print("\nAverage time cost per round.")
        print(sum(self.Budget[1:])/len(self.Budget[1:]))

        self.save_results()

        if self.num_new_clients > 0:
            self.eval_new_clients = True
            self.set_new_clients(clientPFLPR)
            print(f"\n-------------Fine tuning round-------------")
            print("\nEvaluate new clients")
            self.evaluate()

    def send_models(self):
        assert (len(self.clients) > 0)

        for client in self.clients:
            start_time = time.time()

            client.set_parameters(self.global_head)

            client.send_time_cost['num_rounds'] += 1
            client.send_time_cost['total_cost'] += 2 * (time.time() - start_time)

    def receive_models(self):
        assert (len(self.selected_clients) > 0)

        active_clients = random.sample(
            self.selected_clients, int((1-self.client_drop_rate) * self.current_num_join_clients))

        self.uploaded_ids = []
        self.uploaded_weights = []
        self.uploaded_models = []
        tot_samples = 0
        for client in active_clients:
            try:
                client_time_cost = client.train_time_cost['total_cost'] / client.train_time_cost['num_rounds'] + \
                        client.send_time_cost['total_cost'] / client.send_time_cost['num_rounds']
            except ZeroDivisionError:
                client_time_cost = 0
            if client_time_cost <= self.time_threthold:
                tot_samples += client.train_samples
                self.uploaded_ids.append(client.id)
                self.uploaded_weights.append(client.train_samples)
                self.uploaded_models.append(copy.deepcopy(client.model.head))
        for i, w in enumerate(self.uploaded_weights):
            self.uploaded_weights[i] = w / tot_samples

    def aggregate_parameters(self):
        assert (len(self.uploaded_models) > 0)

        # Eq. (8): Euclidean distance between each client's classifier and
        # the current global classifier
        global_vec = torch.cat([p.data.view(-1) for p in self.global_head.parameters()])

        weights = []
        for head in self.uploaded_models:
            client_vec = torch.cat([p.data.view(-1) for p in head.parameters()])
            dist = torch.norm(client_vec - global_vec, p=2)
            # Eq. (9): a classifier closer to the current global one gets a
            # larger aggregation weight
            weights.append(torch.exp(-self.alpha * dist).item())

        total_w = sum(weights)
        if total_w == 0:
            weights = [1.0 for _ in weights]
            total_w = len(weights)

        new_head = copy.deepcopy(self.uploaded_models[0])
        for param in new_head.parameters():
            param.data.zero_()

        # Eq. (10): normalized, distance-weighted aggregation of classifiers
        for w, head in zip(weights, self.uploaded_models):
            for server_param, client_param in zip(new_head.parameters(), head.parameters()):
                server_param.data += client_param.data.clone() * (w / total_w)

        self.global_head = new_head
