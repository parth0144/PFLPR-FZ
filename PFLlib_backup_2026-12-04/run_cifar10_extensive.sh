#!/usr/bin/env bash
# =============================================================================
# run_cifar10_extensive.sh
#
# Long CIFAR-10 test of all 5 head-aggregation arms (A_pflpr ... E_smooth),
# with the SAME implementation and settings as the
# 100-round runs (CNN, 20 clients, 10 per round, Dirichlet alpha=0.1, lr 0.01,
# batch 32, lambda 1.0, evaluation every 5 rounds). Only the number of rounds
# and the number of runs change.
#
# Usage (from the PFLlib folder):
#   caffeinate -i bash run_cifar10_extensive.sh              # 300 rounds x 5 runs
#   ROUNDS=200 SEEDS=5 caffeinate -i bash run_cifar10_extensive.sh
#
# Old CIFAR-10 result files are moved to results/cifar10_100rounds/ first so
# they are not overwritten. The full log goes to logs/cifar10_extensive.log.
# =============================================================================
set -e
cd "$(dirname "$0")"

ROUNDS="${ROUNDS:-300}"
SEEDS="${SEEDS:-5}"
DEVICE="${DEVICE:-mps}"
ALPHA="0.1"
DATA="Cifar10_dir${ALPHA}"

if [ -x ".venv/bin/python" ]; then PY="$(pwd)/.venv/bin/python"; else PY="python"; fi

mkdir -p logs
LOG="logs/cifar10_extensive.log"
exec > >(tee -a "${LOG}") 2>&1

# 1. keep the earlier 100-round results safe
if ls results/${DATA}_*.h5 >/dev/null 2>&1; then
    mkdir -p results/cifar10_100rounds
    mv results/${DATA}_*.h5 results/cifar10_100rounds/
    echo ">>> Moved old CIFAR-10 results to results/cifar10_100rounds/"
fi

echo ">>> Start: $(date)   rounds=${ROUNDS}  runs=${SEEDS}  device=${DEVICE}"

# 2. the 5 arms (same script as before, only ROUNDS / SEEDS changed)
ROUNDS="${ROUNDS}" SEEDS="${SEEDS}" DEVICE="${DEVICE}" \
    bash run_pflprfz_experiments.sh cifar10 "${ALPHA}"

echo ">>> Finished: $(date)"
