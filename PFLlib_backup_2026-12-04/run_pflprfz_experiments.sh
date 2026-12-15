#!/usr/bin/env bash
# =============================================================================
# run_pflprfz_experiments.sh
#
# Trains + evaluates 5 head-aggregation arms for the PFLPRFZ project:
#   A_pflpr  PFLPR's rule (whole head, w_k = exp(-alpha * ||phi_k - phi_g||))
#   B_count  sample-count average of the whole head
#   C_crisp  per-class rows, weight = client's sample count for that class
#   D_fuzzy  per-class rows, weight = Takagi-Sugeno reliability x count
#   E_smooth per-class rows, same two inputs as D but a plain formula
#
# In PFLlib, training and testing are not separate steps: every -eg rounds the
# server evaluates each client's personalized model (its own private feature
# extractor + the current global head) on that client's held-out test split
# (75/25 train/test split made once at dataset-generation time).
#
# Usage:
#   bash run_pflprfz_experiments.sh mnist                 # MNIST, alpha=0.1 (pre-generated)
#   bash run_pflprfz_experiments.sh cifar10 [alpha]       # CIFAR-10, default alpha=0.1
#   bash run_pflprfz_experiments.sh cifar100 [alpha]      # CIFAR-100, default alpha=0.05
#
# Optional overrides (environment variables), e.g.
#   ROUNDS=100 SEEDS=1 bash run_pflprfz_experiments.sh cifar10 0.05
#   ROUNDS=50 SEEDS=1 bash run_pflprfz_experiments.sh cifar100 0.1
#   MODEL=ResNet18 ROUNDS=300 bash run_pflprfz_experiments.sh cifar10
#     MODEL   CNN (default, small) | ResNet18 | ...  (case-sensitive, see main.py)
#     ROUNDS  communication rounds
#     SEEDS   number of independent runs per arm (seed index 0..SEEDS-1)
#     DEVICE  cpu | cuda | mps   (default: cpu for mnist, best available for cifar10)
# =============================================================================
set -e
cd "$(dirname "$0")"

if [ -x ".venv/bin/python" ]; then PY="$(pwd)/.venv/bin/python"; else PY="python"; fi
echo ">>> Using interpreter: ${PY}"

MODE="${1:-mnist}"
if [ "$MODE" == "cifar100" ]; then ALPHA="${2:-0.05}"; else ALPHA="${2:-0.1}"; fi

ARMS_SERVER=("PFLPRFZ" "PFLPRFZ" "PFLPRFZ" "PFLPRFZ" "PFLPRFZ")
ARMS_MODE=(  "pflpr"   "count"   "crisp"   "fuzzy"   "smooth")
ARMS_TAG=(   "A_pflpr" "B_count" "C_crisp" "D_fuzzy" "E_smooth")

best_device() {
    "${PY}" -c "import torch; print('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))"
}

if [ "$MODE" == "mnist" ]; then
    # MNIST, 10 classes, 20 clients, Dirichlet alpha=0.1 (already generated in
    # dataset/MNIST/, see dataset/MNIST/config.json). Small CNN, runs on CPU.
    DATA="MNIST"
    NCL=10
    MODEL="${MODEL:-CNN}"
    ROUNDS="${ROUNDS:-20}"
    SEEDS="${SEEDS:-3}"
    DEVICE="${DEVICE:-cpu}"
    if [ "$ALPHA" != "0.1" ]; then
        echo "NOTE: the bundled MNIST partition is fixed at alpha=0.1; ignoring alpha=${ALPHA}."
    fi

elif [ "$MODE" == "cifar10" ] || [ "$MODE" == "cifar100" ]; then
    # CIFAR-10 / CIFAR-100, 20 clients, Dirichlet alpha=ALPHA. Generated on
    # first use (torchvision downloads the images, ~170 MB / ~160 MB).
    # CIFAR-100 is the harder check for rare classes: 100 head rows, and at
    # alpha=0.05 some classes are held by only 2-3 clients
    # (see dataset/partition_stats.py).
    if [ "$MODE" == "cifar10" ]; then SRC="Cifar10"; NCL=10; else SRC="Cifar100"; NCL=100; fi
    DATA="${SRC}_dir${ALPHA}"
    MODEL="${MODEL:-CNN}"
    ROUNDS="${ROUNDS:-100}"
    SEEDS="${SEEDS:-3}"
    DEVICE="${DEVICE:-$(best_device)}"

    if [ ! -d "dataset/${DATA}" ]; then
        echo ">>> Generating ${DATA} (alpha=${ALPHA}, 20 clients) ..."
        cd dataset
        # alpha is a module-level constant in utils/dataset_utils.py, not a CLI
        # flag: set it for generation, then put the original line back
        ORIG_ALPHA_LINE="$(grep -m1 '^alpha = ' utils/dataset_utils.py)"
        "${PY}" -c "import re,pathlib; p=pathlib.Path('utils/dataset_utils.py'); p.write_text(re.sub(r'^alpha = .*', 'alpha = ${ALPHA} # for Dirichlet distribution. 100 for exdir', p.read_text(), count=1, flags=re.M))"
        "${PY}" "generate_${SRC}.py" noniid - dir
        ORIG_ALPHA_LINE="${ORIG_ALPHA_LINE}" "${PY}" -c "import os,re,pathlib; p=pathlib.Path('utils/dataset_utils.py'); p.write_text(re.sub(r'^alpha = .*', lambda m: os.environ['ORIG_ALPHA_LINE'], p.read_text(), count=1, flags=re.M))"
        mv "${SRC}" "${DATA}"
        cd ..
    fi
else
    echo "Usage: bash run_pflprfz_experiments.sh [mnist|cifar10|cifar100] [alpha]"
    exit 1
fi

echo ">>> Dataset : ${DATA}"
echo ">>> Model   : ${MODEL}"
echo ">>> Device  : ${DEVICE}"
echo ">>> Rounds  : ${ROUNDS}, seeds per arm: ${SEEDS}"
echo ""

cd system
for i in "${!ARMS_SERVER[@]}"; do
    TAG="${ARMS_TAG[$i]}"
    echo "==============================================================="
    echo ">>> Arm ${TAG}  (-algo ${ARMS_SERVER[$i]} -am ${ARMS_MODE[$i]})"
    echo "==============================================================="
    "${PY}" main.py \
        -data "${DATA}" \
        -m "${MODEL}" \
        -ncl "${NCL}" \
        -dev "${DEVICE}" \
        -algo "${ARMS_SERVER[$i]}" \
        -am "${ARMS_MODE[$i]}" \
        -gr "${ROUNDS}" \
        -nc 20 \
        -jr 0.5 \
        -lbs 32 \
        -lr 0.01 \
        -lam 1.0 \
        -al 1.0 \
        -t "${SEEDS}" \
        -eg 5 \
        -go "${TAG}_${MODE}"
done
cd ..

echo ""
echo ">>> All arms finished. Results:"
"${PY}" read_pflprfz_results.py "${MODE}" "${ALPHA}"
