# PFLPR-FZ: Class-Conditional (Crisp / Fuzzy) Head Aggregation for Personalized FL

This project is built on top of [PFLlib](https://github.com/TsingZ0/PFLlib)
(Zhang et al.), an open-source personalized federated learning library.
Most of the `PFLlib/` folder is the original library, unchanged.
**This README lists exactly which files are my own work.** Any file not
listed below is upstream PFLlib.

---

## 1. My code at a glance

| Status | File | What it does |
|---|---|---|
| **New** | `PFLlib/system/flcore/servers/serverpflprfz.py` | **PFLPRFZ (main contribution):** per-class, per-client aggregation of the shared head (`count`, `pflpr`, `crisp`, `fuzzy`, `smooth`, `crisp_log`, `fuzzy_v2`) + class-level metrics |
| **New** | `PFLlib/system/flcore/servers/serverpflpr.py` | PFLPR server: robust whole-head aggregation, `w_k = exp(-alpha * ||phi_k - phi_g||)` |
| **New** | `PFLlib/system/flcore/clients/clientpflpr.py` | PFLPR client: local feature extractor + prototype-alignment loss; counts per-class samples for class-wise aggregation |
| **New** | `PFLlib/system/flcore/servers/serverrepcw.py` | FedRepCW: FedRep + class-wise shrinkage of each personal head toward a class-wise global head |
| **New** | `PFLlib/system/flcore/servers/class_metrics.py` | Adds worst-class recall, macro-F1, rare-class recall, worst-client accuracy and clean/noisy-client accuracy to **any** PFLlib baseline |
| **Modified** | `PFLlib/system/main.py` | Registers PFLPR, PFLPRFZ, FedRepCW; new CLI flags; Apple `mps` device support |
| **Modified** | `PFLlib/system/flcore/clients/clientbase.py` | Optional label noise on a fixed subset of clients (robustness experiments) |
| **New** | `PFLlib/trainfree/extract.py` | Extracts frozen ViT-B/16 features for every client of a split |
| **New** | `PFLlib/trainfree/pilot.py` | Training-free federated classifiers (NCM / ridge) with robust per-class reliability weighting under label noise |
| **New** | `PFLlib/dataset/partition_stats.py` | Measures how rare classes are in a Dirichlet partition, without downloading images |
| **New** | `PFLlib/run_pflprfz_experiments.sh` | Main experiment: 5 aggregation arms (A–E) on MNIST, FMNIST, CIFAR-10, CIFAR-100 |
| **New** | `PFLlib/run_paperA.sh`, `PFLlib/run_paperA_job.sh` | Final runs for the paper (GPU + CPU queues) |
| **New** | `PFLlib/run_ijcnn_experiments.sh` | Label-noise experiments (arms A, C–G) and baselines (Local, LG-FedAvg, FedRep, FedROD, FedProto, FedGH, FedPAC) |
| **New** | `PFLlib/run_alpha_sweep.sh` | CIFAR-10 heterogeneity sweep (Dirichlet α = 0.05, 0.3, 0.5) |
| **New** | `PFLlib/run_cifar10_extensive.sh` | Long CIFAR-10 runs (300 rounds × 5 seeds) for all 5 arms |
| **New** | `PFLlib/read_pflprfz_results.py` | Mean ± std table of the 5 arms from `results/*.h5` |
| **New** | `PFLlib/read_ijcnn_results.py` | Mean ± std table of every method (arms + baselines) for one split |
| Backup | `PFLlib_backup_2026-12-04/` | Snapshot of my files before the 2026-12-04 class-count fix and FedRepCW |

---

## 2. Details

### 2.1 The method: `serverpflprfz.py`

PFLPR gives each client **one** weight for the **whole** classifier head. A client
that holds only a few classes still drifts on the rows of the classes it does not
hold. That inflates its overall distance and suppresses its influence on the rows
of the classes it *does* hold, even rare classes that few other clients have.

PFLPRFZ replaces the single scalar with a **per-client, per-class weight**.
`--agg_mode` picks the rule:

| Arm | `--agg_mode` | Rule |
|---|---|---|
| A | `pflpr` | PFLPR's original whole-head rule (reference) |
| B | `count` | Sample-count average of the whole head (FedAvg-style) |
| C | `crisp` | Per-class rows, weight = client's sample count of that class |
| D | `fuzzy` | Per-class rows, weight = Takagi–Sugeno fuzzy reliability (support × deviation) × count |
| E | `smooth` | Same two inputs as D, combined by a plain formula (non-fuzzy control) |
| F | `crisp_log` | Crisp control arm for the label-noise study |
| G | `fuzzy_v2` | Revised fuzzy rule base for the label-noise study |

`--nonholder_lambda` sets how much influence a client with zero samples of a
class keeps on that class's row. `--fuzzy_gamma` tunes the smooth arm.

### 2.2 Changes to existing PFLlib files

**`system/main.py`**
- Imports and builds `PFLPR`, `PFLPRFZ` and `FedRepCW` (model split into body + head with `BaseHeadSplit`).
- Calls `attach_class_metrics(server)` when `--class_metrics` is set.
- Adds `mps` to `--device` and skips `MemReporter` on `mps`.
- New flags:

| Flag | Meaning |
|---|---|
| `-am, --agg_mode` | Head aggregation rule for PFLPRFZ |
| `-nhl, --nonholder_lambda` | Weight kept by clients that do not hold a class |
| `-fg, --fuzzy_gamma` | Gamma for the smooth arm |
| `-cwt, --cw_tau`, `-cwb, --cw_mix_bias` | FedRepCW shrinkage strength / whether to borrow the bias |
| `-ncr, --noisy_client_ratio` | Share of clients with noisy labels |
| `-lnr, --label_noise_rate` | Share of a noisy client's training labels that are flipped |
| `-nsd, --noise_seed` | Seed that picks the noisy clients and the flipped labels |
| `-cm, --class_metrics` | Class-level metrics for any baseline |

**`system/flcore/clients/clientbase.py`**
- If `--label_noise_rate` and `--noisy_client_ratio` are both > 0, a fixed subset of clients
  (chosen by `--noise_seed`, the same in every arm) gets that share of its **training**
  labels flipped to another class. Test labels stay clean. Off by default, so other runs are unchanged.

### 2.3 Training-free pilot (`trainfree/`)

A separate study on frozen ViT-B/16 features where clients send only per-class
statistics. Compares FedNCM / Fed3R-style ridge baselines against a robust
per-class reliability weight (`*-R`) and a one-round label-cleaning variant (`*-RC`).

---

## 3. How to run

Generate a dataset split (not stored in the repo):

```bash
cd PFLlib/dataset
python generate_Cifar10.py noniid - dir
```

Run one experiment (settings used in the paper):

```bash
cd PFLlib/system
python main.py -data Cifar10_dir0.1 -ncl 10 -m CNN -algo PFLPRFZ -am fuzzy \
  -nc 20 -jr 0.5 -lbs 32 -lr 0.01 -lam 1.0 -al 1.0 -eg 5 -gr 100 -dev cuda
```

Any baseline with the same class-level metrics: replace `-algo PFLPRFZ -am fuzzy` with e.g. `-algo FedRep -cm`.

Full experiment grids and result tables (from `PFLlib/`):

```bash
bash run_pflprfz_experiments.sh
bash run_ijcnn_experiments.sh
python read_pflprfz_results.py cifar10 0.1
python read_ijcnn_results.py Cifar10_dir0.1
```

Training-free pilot:

```bash
cd PFLlib/trainfree
python extract.py Cifar100_dir0.05
python pilot.py Cifar100_dir0.05
```

---

## 4. Not in this repository (too large / regenerable)

| Path | Size | How to get it |
|---|---|---|
| `PFLlib/dataset/<Split>/` | ~3.8 GB | Run the matching `dataset/generate_*.py` |
| `PFLlib/trainfree/feats/` | ~350 MB | Run `trainfree/extract.py` |
| `PFLlib/results/*.h5` | ~6 MB | Produced by the run scripts |
| `PFLlib/system/models/` | ~12 MB | Checkpoints saved during training |
| `.venv/` | ~1 GB | Create from `PFLlib/env_cuda_latest.yaml` |

---

## 5. Credits

Base library: **PFLlib** by Jianqing Zhang et al., https://github.com/TsingZ0/PFLlib
(see `PFLlib/LICENSE`). Files marked *New* or *Modified* above are my own work.
