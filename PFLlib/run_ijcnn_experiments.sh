#!/usr/bin/env bash
# =============================================================================
# run_ijcnn_experiments.sh  --  new experiments for the IJCNN 2027 version
#
#   PART=noise      Point 1: are the fuzzy rules worth it when some clients
#                   are unreliable?  CIFAR-10 (alpha 0.1), 30% of clients
#                   with noisy labels (50% and 80% of their labels flipped).
#                   Arms: A pflpr, C crisp, D fuzzy (v1), E smooth,
#                         F crisp_log (control), G fuzzy_v2 (declared v2).
#   PART=baselines  Point 2: Local, LG-FedAvg, FedRep, FedROD, FedProto,
#                   FedGH, FedPAC on MNIST, Fashion-MNIST, CIFAR-10 (0.1)
#                   and CIFAR-100 (0.05), same settings as arms A-E.
#   PART=alpha      Point 4: arms A-E on CIFAR-10 (alpha 0.05, 0.5) and
#                   CIFAR-100 (alpha 0.05, 0.1, 0.5).
#   PART=all        all three, in that order.
#
# Usage (from the PFLlib folder; caffeinate keeps the Mac awake):
#   PART=noise caffeinate -i bash run_ijcnn_experiments.sh
#   PART=all   caffeinate -i bash run_ijcnn_experiments.sh
#
# Rough time on the M4 (about 5 s per round on CIFAR with MPS, from the
# 300-round log): noise ~5-6 h, baselines ~11-14 h, alpha ~12-13 h.
# Every run writes its own results/*.h5 and nothing existing is overwritten
# (noisy runs get a "_noisy..." suffix, baselines a "baseline_" tag), except
# the single-run CIFAR-100 alpha 0.05 arms A-E, which are rerun with 3 runs.
# Log: logs/ijcnn_<PART>.log.  Tables: python read_ijcnn_results.py <split> [suffix]
# =============================================================================
set -e
cd "$(dirname "$0")"
PART="${PART:-all}"
ROUNDS="${ROUNDS:-100}"
if [ -x ".venv/bin/python" ]; then PY="$(pwd)/.venv/bin/python"; else PY="python"; fi
best_device() {
    "${PY}" -c "import torch; print('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))"
}
GPU="$(best_device)"

mkdir -p logs
exec > >(tee -a "logs/ijcnn_${PART}.log") 2>&1
echo ">>> Start PART=${PART}: $(date)"

run_noise() {
    for LNR in 0.5 0.8; do
        NCR=0.3 LNR="${LNR}" NSD=0 SEEDS=3 ROUNDS="${ROUNDS}" DEVICE="${GPU}" \
        ARMS="pflpr:A_pflpr crisp:C_crisp fuzzy:D_fuzzy smooth:E_smooth crisp_log:F_crisp_log fuzzy_v2:G_fuzzy_v2" \
            bash run_pflprfz_experiments.sh cifar10 0.1
    done
}

run_baselines() {
    # dataset | classes | runs | device   (runs as in the paper: 5 / 5 / 3, CIFAR-100: 3)
    for spec in "MNIST 10 5 cpu mnist" "FashionMNIST 10 5 cpu fashionmnist" \
                "Cifar10_dir0.1 10 3 ${GPU} cifar10" "Cifar100_dir0.05 100 3 ${GPU} cifar100"; do
        set -- ${spec}
        DATA=$1; NCL=$2; RUNS=$3; DEV=$4; TAG=$5
        for ALGO in Local LG-FedAvg FedRep FedROD FedProto FedGH FedPAC; do
            echo "=============== ${ALGO} on ${DATA} ==============="
            (cd system && "${PY}" main.py -data "${DATA}" -m CNN -ncl "${NCL}" -dev "${DEV}" \
                -algo "${ALGO}" -gr "${ROUNDS}" -nc 20 -jr 0.5 -lbs 32 -lr 0.01 -lam 1.0 \
                -t "${RUNS}" -eg 5 -cm -go "baseline_${TAG}")
        done
        "${PY}" read_ijcnn_results.py "${DATA}" || true
    done
}

run_alpha() {
    for A in 0.05 0.5; do
        SEEDS=3 ROUNDS="${ROUNDS}" DEVICE="${GPU}" bash run_pflprfz_experiments.sh cifar10 "${A}"
    done
    for A in 0.05 0.1 0.5; do
        SEEDS=3 ROUNDS="${ROUNDS}" DEVICE="${GPU}" bash run_pflprfz_experiments.sh cifar100 "${A}"
    done
}

case "${PART}" in
    noise)     run_noise ;;
    baselines) run_baselines ;;
    alpha)     run_alpha ;;
    all)       run_noise; run_baselines; run_alpha ;;
    *) echo "PART must be noise, baselines, alpha or all"; exit 1 ;;
esac
echo ">>> Finished PART=${PART}: $(date)"
