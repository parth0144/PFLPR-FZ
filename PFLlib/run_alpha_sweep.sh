#!/usr/bin/env bash
# Reviewer point 5: CIFAR-10 skew sweep (alpha_D = 0.05, 0.3, 0.5; 0.1 is already done).
# Same settings as run_paperA.sh. A, C, D are queued first, then B and E. 3 jobs at a time on MPS.
cd "$(dirname "$0")"
mkdir -p logs/paperA
JOBS=$(mktemp)
{
  for am in "A_pflpr pflpr" "C_crisp crisp" "D_fuzzy fuzzy" "B_count count" "E_smooth smooth"; do
    set -- $am
    for d in Cifar10_dir0.05 Cifar10_dir0.3 Cifar10_dir0.5; do
      echo "-data $d -ncl 10 -dev mps -algo PFLPRFZ -am $2 -t 3 -go $1_cifar10"
    done
  done
} > "$JOBS"
echo ">>> $(wc -l < "$JOBS") jobs (3 runs each). Start: $(date)"
xargs -P 3 -L 1 bash "$(pwd)/run_paperA_job.sh" < "$JOBS"
echo ">>> Finished alpha sweep: $(date)"
