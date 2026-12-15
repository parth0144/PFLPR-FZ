#!/usr/bin/env bash
# Final runs for Paper A (2026-12-05). Every job uses the fixed class counts.
#   bash run_paperA.sh            -> archives old clean files, then runs everything
# Two queues run side by side: GPU (MPS, CIFAR) 2 jobs at a time, CPU (MNIST/FMNIST) 2 at a time.
set -e
cd "$(dirname "$0")"
PY="$(pwd)/.venv/bin/python"
mkdir -p logs/paperA results/archive_pre_countfix_2026-12-05

# 1) move the pre-fix CLEAN PFLPRFZ files aside, so nothing is overwritten or mixed
for f in results/MNIST_PFLPRFZ_*.h5 results/FashionMNIST_PFLPRFZ_*.h5 results/Cifar10_dir0.1_PFLPRFZ_*.h5; do
    [ -e "$f" ] || continue
    case "$f" in *noisy*) continue ;; esac
    mv "$f" results/archive_pre_countfix_2026-12-05/
done
# the single G run at 80% noise is redone with 3 seeds
mv results/Cifar10_dir0.1_PFLPRFZ_G_fuzzy_v2_cifar10_noisy0.3x0.8_0.h5 results/archive_pre_countfix_2026-12-05/ 2>/dev/null || true

COMMON="-m CNN -nc 20 -jr 0.5 -lbs 32 -lr 0.01 -lam 1.0 -al 1.0 -eg 5 -gr 100"
GPU_JOBS=$(mktemp); CPU_JOBS=$(mktemp)
arm() {   # data ncl dev seeds tag mode suffix noiseargs...
    local data=$1 ncl=$2 dev=$3 seeds=$4 tag=$5 mode=$6 sfx=$7; shift 7
    echo "-data $data -ncl $ncl -dev $dev -algo PFLPRFZ -am $mode -t $seeds $* -go ${tag}_${sfx}" ; }
base() {  # data ncl dev seeds algo tag noiseargs...
    local data=$1 ncl=$2 dev=$3 seeds=$4 algo=$5 tag=$6; shift 6
    echo "-data $data -ncl $ncl -dev $dev -algo $algo -t $seeds -cm $* -go $tag" ; }
N5="-ncr 0.3 -lnr 0.5 -nsd 0"; N8="-ncr 0.3 -lnr 0.8 -nsd 0"
{
  for am in "A_pflpr pflpr" "B_count count" "C_crisp crisp" "D_fuzzy fuzzy" "E_smooth smooth"; do
    set -- $am
    arm Cifar100_dir0.05 100 mps 3 $1 $2 cifar100
    arm Cifar10_dir0.1   10  mps 3 $1 $2 cifar10
  done
  for algo in Local LG-FedAvg FedRep; do
    base Cifar100_dir0.05 100 mps 3 $algo baseline_cifar100
    base Cifar10_dir0.1   10  mps 3 $algo baseline_cifar10
  done
  for algo in Local FedRep; do
    base Cifar10_dir0.1 10 mps 3 $algo baseline_cifar10_noisy0.3x0.5 $N5
    base Cifar10_dir0.1 10 mps 3 $algo baseline_cifar10_noisy0.3x0.8 $N8
  done
  arm Cifar10_dir0.1 10 mps 3 G_fuzzy_v2 fuzzy_v2 cifar10_noisy0.3x0.8 $N8
} > "$GPU_JOBS"
{
  for am in "A_pflpr pflpr" "B_count count" "C_crisp crisp" "D_fuzzy fuzzy" "E_smooth smooth"; do
    set -- $am
    arm MNIST        10 cpu 5 $1 $2 mnist
    arm FashionMNIST 10 cpu 5 $1 $2 fashionmnist
  done
  for algo in Local LG-FedAvg FedRep; do
    base MNIST        10 cpu 5 $algo baseline_mnist
    base FashionMNIST 10 cpu 5 $algo baseline_fashionmnist
  done
} > "$CPU_JOBS"
echo ">>> $(wc -l < "$GPU_JOBS") GPU jobs, $(wc -l < "$CPU_JOBS") CPU jobs. Start: $(date)"
[ "${DRY_RUN:-0}" == "1" ] && { cat "$GPU_JOBS" "$CPU_JOBS"; exit 0; }

runq() {  # jobfile parallel: each line = arguments for one main.py job
    xargs -P "$2" -L 1 bash "$(pwd)/run_paperA_job.sh" < "$1"
}
runq "$GPU_JOBS" 2 &
runq "$CPU_JOBS" 2 &
wait
echo ">>> Finished Paper A runs: $(date)"
