"""
read_pflprfz_results.py

Prints a comparison table for the 5 aggregation arms, as mean +/- std over
seeds, using each run's last evaluated round.

    python read_pflprfz_results.py mnist
    python read_pflprfz_results.py cifar10 0.05
    python read_pflprfz_results.py cifar100 0.05

File naming (set by flcore/servers/serverbase.py):
    results/{dataset}_{algorithm}_{goal}_{seed}.h5
"""
import sys
import glob
import h5py
import numpy as np

MODE = sys.argv[1] if len(sys.argv) > 1 else "mnist"
ALPHA = sys.argv[2] if len(sys.argv) > 2 else ("0.05" if MODE == "cifar100" else "0.1")

if MODE == "mnist":
    DATASET = "MNIST"
elif MODE == "cifar10":
    DATASET = f"Cifar10_dir{ALPHA}"
elif MODE == "cifar100":
    DATASET = f"Cifar100_dir{ALPHA}"
else:
    print("Usage: python read_pflprfz_results.py [mnist|cifar10|cifar100] [alpha]")
    sys.exit(1)

ARMS = [
    (f"A_pflpr_{MODE}",  "A: PFLPR (paper rule)"),
    (f"B_count_{MODE}",  "B: sample-count average"),
    (f"C_crisp_{MODE}",  "C: crisp per-class"),
    (f"D_fuzzy_{MODE}",  "D: fuzzy per-class (proposed)"),
    (f"E_smooth_{MODE}", "E: smooth non-fuzzy control"),
]
KEYS = [
    ("rs_test_acc",             "Final acc"),
    ("rs_worst_class_recall",   "Worst-class recall"),
    ("rs_mean_recall_underrep", "Recall (under-rep.)"),
    ("rs_macro_f1",             "Macro-F1"),
    ("rs_worst_client_acc",     "Worst-client acc"),
]


def load(goal):
    files = sorted(glob.glob(f"results/{DATASET}_*_{goal}_*.h5"))
    vals = {k: [] for k, _ in KEYS}
    underrep, support, class_recall = None, None, []
    for fp in files:
        with h5py.File(fp, "r") as hf:
            for k, _ in KEYS:
                if k in hf and len(hf[k]):
                    vals[k].append(float(np.array(hf[k])[-1]))
            if underrep is None and "underrep_classes" in hf:
                underrep = np.array(hf["underrep_classes"]).tolist()
            if support is None and "client_support" in hf:
                support = np.array(hf["client_support"]).tolist()
            if "rs_class_recall" in hf:
                class_recall.append(np.array(hf["rs_class_recall"])[-1])  # last eval round
    return vals, len(files), underrep, support, class_recall


def cell(v):
    if not v:
        return "n/a"
    return f"{np.mean(v):.4f}" + (f" ± {np.std(v):.4f}" if len(v) > 1 else "")


print(f"\nDataset: {DATASET}   (last evaluated round of each run; mean ± std over seeds)\n")
w = 17
header = f"{'Arm':30s} | " + " | ".join(f"{lbl:>{w + 9}s}" for _, lbl in KEYS) + " | seeds"
print(header)
print("-" * len(header))
underrep_seen, support_seen, arm_class = None, None, {}
for goal, label in ARMS:
    vals, n, ur, sup, cr = load(goal)
    if n == 0:
        print(f"{label:30s} | (no results found for goal '{goal}')")
        continue
    underrep_seen = underrep_seen or ur
    support_seen = support_seen or sup
    if cr:
        arm_class[label] = np.nanmean(np.stack(cr), axis=0)   # mean over seeds, shape (C,)
    print(f"{label:30s} | " + " | ".join(f"{cell(vals[k]):>{w + 9}s}" for k, _ in KEYS) + f" | {n}")

print("\nWorst-class recall = lowest per-class recall over the pooled client test sets.")
if underrep_seen is not None:
    print(f"Under-represented classes (lowest CLIENT support, Definition 1): {underrep_seen}")


# ---------------------------------------------------------------------------
# Per-class analysis (needs runs made after per-class recall saving was added)
# ---------------------------------------------------------------------------
if not arm_class:
    print("\n(No per-class recall found in these result files: re-run to record it.)")
    sys.exit(0)

C = len(next(iter(arm_class.values())))
ur = set(underrep_seen or [])
rest = [c for c in range(C) if c not in ur]
ur_l = sorted(ur)

print("\n" + "=" * 100)
print("PER-CLASS RECALL (last evaluated round, mean over seeds)   class number with * = under-represented")
print("=" * 100)
if C <= 20:
    head = f"{'Arm':30s} | " + "".join(f"{(str(c) + ('*' if c in ur else '')):>6s}" for c in range(C))
    print(head)
    if support_seen is not None:
        print(f"{'clients holding the class':30s} | " + "".join(f"{support_seen[c]:>6d}" for c in range(C)))
    print("-" * len(head))
    for label, rec in arm_class.items():
        print(f"{label:30s} | " + "".join(f"{rec[c]:>6.2f}" for c in range(C)))
else:
    print(f"({C} classes: full table omitted; the {min(15, C)} classes held by the FEWEST clients:)")
    if support_seen is not None:
        rarest = sorted(range(C), key=lambda c: (support_seen[c], c))[:15]
        print(f"{'Arm':30s} | " + "".join(f"{(str(c) + ('*' if c in ur else '')):>6s}" for c in rarest))
        print(f"{'clients holding the class':30s} | " + "".join(f"{support_seen[c]:>6d}" for c in rarest))
        print("-" * (33 + 6 * len(rarest)))
        for label, rec in arm_class.items():
            print(f"{label:30s} | " + "".join(f"{rec[c]:>6.2f}" for c in rarest))

if support_seen is not None:
    # classes split into thirds by client support (bottom third = Definition 1)
    by_sup = sorted(range(C), key=lambda c: (support_seen[c], c))
    k = int(np.ceil(C / 3))
    groups = [("rarest third", by_sup[:k]), ("middle third", by_sup[k:2 * k]), ("commonest third", by_sup[2 * k:])]
    print("\nMean recall by client-support group (classes sorted by how many clients hold them)")
    print(f"  {'Arm':30s} | " + " | ".join(
        f"{g}, {min(support_seen[c] for c in cs)}-{max(support_seen[c] for c in cs)} clients".rjust(28)
        for g, cs in groups if cs))
    for label, rec in arm_class.items():
        print(f"  {label:30s} | " + " | ".join(f"{np.nanmean(rec[cs]):>28.4f}" for _, cs in groups if cs))

print("\nWhich class is the WORST for each arm, and is it an under-represented one?")
for label, rec in arm_class.items():
    w = int(np.nanargmin(rec))
    tag = "under-represented" if w in ur else "not under-represented"
    print(f"  {label:30s} worst class = {w:>3d} (recall {rec[w]:.3f}, {tag})")

base_label = "B: sample-count average"
if base_label in arm_class:
    base = arm_class[base_label]
    print(f"\nRecall GAIN vs '{base_label}', averaged over class groups")
    print(f"  {'Arm':30s} | {'under-rep. classes':>20s} | {'other classes':>15s} | {'difference':>11s}")
    for label, rec in arm_class.items():
        if label == base_label:
            continue
        g = rec - base
        g_ur, g_rest = np.nanmean(g[ur_l]), np.nanmean(g[rest]) if rest else float("nan")
        print(f"  {label:30s} | {g_ur:>+20.4f} | {g_rest:>+15.4f} | {g_ur - g_rest:>+11.4f}")
    print("  (difference > 0 means rare classes gained MORE than the others)")
