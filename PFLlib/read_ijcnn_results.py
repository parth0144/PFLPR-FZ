"""
read_ijcnn_results.py

Mean +/- std over runs of every method found for one dataset split, read
from the last evaluated round of each results/*.h5 file. Works for the
PFLPRFZ arms (A-G) and for the baselines run with --class_metrics.

    python read_ijcnn_results.py Cifar10_dir0.1                     # clean runs
    python read_ijcnn_results.py Cifar10_dir0.1 _noisy0.3x0.5       # label-noise runs
    python read_ijcnn_results.py Cifar100_dir0.05

File names (serverbase.py): results/{dataset}_{algorithm}_{goal}_{run}.h5
"""
import glob
import os
import re
import sys
from collections import defaultdict

import h5py
import numpy as np

DATA = sys.argv[1] if len(sys.argv) > 1 else "Cifar10_dir0.1"
SUFFIX = sys.argv[2] if len(sys.argv) > 2 else ""

COLUMNS = [
    ("rs_test_acc", "Acc"),
    ("rs_worst_class_recall", "WorstCls"),
    ("rs_mean_recall_underrep", "UnderRep"),
    ("rs_macro_f1", "MacroF1"),
    ("rs_worst_client_acc", "WorstCli"),
    ("rs_clean_acc", "CleanAcc"),
    ("rs_noisy_acc", "NoisyAcc"),
]

groups = defaultdict(list)
for path in glob.glob(f"results/{DATA}_*.h5"):
    name = os.path.basename(path)[len(DATA) + 1:-3]   # {algorithm}_{goal}_{run}
    m = re.match(r"(.+)_(\d+)$", name)
    if not m:
        continue
    method = m.group(1)
    if SUFFIX:
        if not method.endswith(SUFFIX):
            continue
        method = method[: -len(SUFFIX)]
    elif "_noisy" in method or "smoketest" in method:
        continue
    groups[method].append(path)

if not groups:
    print(f"No results for {DATA}{SUFFIX}")
    sys.exit(0)

shown = [(k, label) for k, label in COLUMNS
         if any(k in h5py.File(p, "r") for ps in groups.values() for p in ps)]
# With 100 classes some class is almost always at 0% recall, so the single
# worst class says little: also show the mean recall of the worst 10% of classes.
shown.insert(2, ("bottom10", "Bottom10%"))


def last_value(h, key):
    if key == "bottom10":
        if "rs_class_recall" not in h:
            return None
        r = np.array(h["rs_class_recall"][-1], dtype=float)
        r = np.sort(r[~np.isnan(r)])
        return float(r[: max(1, int(np.ceil(0.1 * len(r))))].mean())
    if key in h and len(h[key]):
        return float(h[key][-1])
    return None
print(f"\n{DATA}{SUFFIX}  (last evaluated round, %, mean +/- std over runs)\n")
print("Method".ljust(34) + "".join(label.rjust(15) for _, label in shown) + "   runs  rounds")
for method in sorted(groups):
    row = method.ljust(34)
    rounds = set()
    for key, _ in shown:
        vals = []
        for p in groups[method]:
            with h5py.File(p, "r") as h:
                v = last_value(h, key)
                if v is not None:
                    vals.append(100 * v)
                rounds.add(5 * (len(h["rs_test_acc"]) - 1))
        if vals:
            row += f"{np.mean(vals):9.2f} +/-{np.std(vals, ddof=1) if len(vals) > 1 else 0:4.2f}"
        else:
            row += "              -"
    row += f"   {len(groups[method]):4d}  {','.join(str(r) for r in sorted(rounds))}"
    print(row)
