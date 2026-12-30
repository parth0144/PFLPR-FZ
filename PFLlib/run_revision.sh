#!/usr/bin/env bash
# Revision studies (2026-12): PFLPR alpha, lambda = 0, sensitivity of the fuzzy
# design, mixed client architectures. Restartable: finished runs are skipped.
cd "$(dirname "$0")"; mkdir -p logs/revision
G=$(mktemp); P=$(mktemp)
C10="Cifar10_dir0.1"; g10="-ncl 10 -dev mps"; cpu="-ncl 10 -dev cpu"
modes() { case $1 in A) echo pflpr;; B) echo count;; C) echo crisp;; D) echo fuzzy;; esac; }
sens() { # run data devargs
  echo "$1 $2 sens_default $3 -am fuzzy"
  echo "$1 $2 sens_bp_3_15_60 $3 -am fuzzy -sbp 3 15 60"
  echo "$1 $2 sens_bp_10_50_200 $3 -am fuzzy -sbp 10 50 200"
  echo "$1 $2 sens_pct_5_95 $3 -am fuzzy -dpc 0.05 0.5 0.95"
  echo "$1 $2 sens_pct_25_75 $3 -am fuzzy -dpc 0.25 0.5 0.75"
  echo "$1 $2 sens_rules_p0.1 $3 -am fuzzy -rsh 0.1"
  echo "$1 $2 sens_rules_m0.1 $3 -am fuzzy -rsh -0.1"; }
for i in 0 1 2; do
  for a in 0.1 1 10; do echo "$i $C10 alpha_$a $g10 -am pflpr -al $a"; done >> $G
  for r in B C D; do echo "$i $C10 lam0_$r $g10 -lam 0 -am $(modes $r)"; done >> $G
done
for i in 0 1 2; do sens $i $C10 "$g10"; done >> $G
for i in 0 1 2; do for r in A B C D; do for l in 0 1; do
  echo "$i $C10 het_lam${l}_$r $g10 -het 1 -lam $l -am $(modes $r)"; done; done; done >> $G
for i in 0 1 2; do for r in B C D; do
  echo "$i Cifar100_dir0.05 lam0_$r -ncl 100 -dev mps -lam 0 -am $(modes $r)"; done; done >> $G
for i in 0 1 2; do sens $i MNIST "$cpu"; done >> $P
for i in 0 1 2 3 4; do for d in MNIST FashionMNIST; do for r in B C D; do
  echo "$i $d lam0_$r $cpu -lam 0 -am $(modes $r)"; done; done; done >> $P
echo "$(wc -l < $G) GPU runs, $(wc -l < $P) CPU runs. Start $(date)"
[ "${DRY_RUN:-0}" = 1 ] && { cat $G $P; exit 0; }
xargs -P 3 -L 1 bash "$PWD/run_revision_job.sh" < $G & xargs -P 2 -L 1 bash "$PWD/run_revision_job.sh" < $P & wait
echo "Finished $(date)"
