"""
partition_stats.py

How "rare" are the classes in a PFLlib Dirichlet partition, WITHOUT
downloading the images?

CIFAR-10 / CIFAR-100 are class-balanced (6000 / 600 images per class after
PFLlib merges train+test), and PFLlib's Dirichlet split plus the 75/25
train/test split only depend on the label array and the numpy seed. So running
the same separate_data() + split_data() on a dummy label array with the same
class counts and the same seed (np.random.seed(1), as in generate_*.py)
reproduces the exact per-client class counts that generate_Cifar100.py would
produce. MNIST is read from the already-generated files instead.

    python partition_stats.py                 # MNIST, CIFAR-10, CIFAR-100 at alpha 0.1
    python partition_stats.py 0.05 0.1 0.5    # several alphas
"""
import contextlib
import glob
import io
import math
import random
import sys

import numpy as np

import utils.dataset_utils as du

NUM_CLIENTS = 20
JOIN_RATIO = 0.5          # -jr used by run_pflprfz_experiments.sh
LOW_SUPPORT = 5           # first breakpoint of the fuzzy "support" input


def simulate(num_classes, per_class, alpha):
    """Per-client TRAIN class counts, shape (clients, classes), as PFLlib would make them."""
    random.seed(1)
    np.random.seed(1)
    du.alpha = alpha
    labels = np.repeat(np.arange(num_classes), per_class)
    dummy = np.arange(len(labels))
    with contextlib.redirect_stdout(io.StringIO()):
        X, y, _ = du.separate_data((dummy, labels), NUM_CLIENTS, num_classes,
                                   niid=True, balance=False, partition="dir")
        train, _ = du.split_data(X, y)
    return np.stack([np.bincount(d["y"], minlength=num_classes) for d in train])


def load_generated(path, num_classes):
    files = sorted(glob.glob(f"{path}/train/*.npz"), key=lambda p: int(p.split("/")[-1][:-4]))
    rows = []
    for f in files:
        y = np.load(f, allow_pickle=True)["data"].tolist()["y"]
        rows.append(np.bincount(y, minlength=num_classes))
    return np.stack(rows)


def report(name, counts):
    K, C = counts.shape
    holders = (counts > 0).sum(0)                     # Definition 1: client support per class
    n_under = math.ceil(C / 3)
    order = sorted(range(C), key=lambda c: (holders[c], counts[:, c].sum(), c))
    under = order[:n_under]
    classes_per_client = (counts > 0).sum(1)

    # expected number of classes with NO participating holder in a round
    # (10 of 20 clients sampled without replacement)
    m = int(K * JOIN_RATIO)
    p_none = np.array([math.comb(K - h, m) / math.comb(K, m) for h in holders])

    # holders that have only a handful of samples of the class
    held = counts[counts > 0]
    tiny = (held < LOW_SUPPORT).mean()

    print(f"\n=== {name}: {C} classes, {K} clients ===")
    print(f"  clients holding a class       min {holders.min()}, median {np.median(holders):.0f}, max {holders.max()}")
    print(f"  classes held by <=2 clients   {int((holders <= 2).sum())} / {C}")
    print(f"  classes held by <=3 clients   {int((holders <= 3).sum())} / {C}")
    print(f"  classes per client            mean {classes_per_client.mean():.1f} of {C}  "
          f"(head rows a client has NO data for: {100 * (1 - classes_per_client.mean() / C):.0f}%)")
    print(f"  holdings with <{LOW_SUPPORT} samples     {100 * tiny:.0f}% of (client, class) pairs that are non-empty")
    print(f"  under-represented set         {n_under} classes, held by {holders[under].min()}-{holders[under].max()} clients")
    print(f"  under-rep. train samples/cls  median {np.median(counts[:, under].sum(0)):.0f} "
          f"(test ~{np.median(counts[:, under].sum(0)) / 3:.0f})")
    print(f"  rows with NO holder in a round  expected {p_none.sum():.1f} classes per round "
          f"({100 * p_none.mean():.1f}% of rows)")


if __name__ == "__main__":
    alphas = [float(a) for a in sys.argv[1:]] or [0.1]
    if glob.glob("MNIST/train/*.npz"):
        report("MNIST (generated, alpha=0.1)", load_generated("MNIST", 10))
    for a in alphas:
        report(f"CIFAR-10 (alpha={a})", simulate(10, 6000, a))
        report(f"CIFAR-100 (alpha={a})", simulate(100, 600, a))
