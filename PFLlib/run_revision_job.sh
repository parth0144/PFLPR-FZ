#!/usr/bin/env bash
# one run of the revision studies: <run index> <data> <tag> <main.py arguments...>
# skipped when its result file already exists, so the queue can be restarted
cd "$(dirname "$0")/system"; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3
i=$1 data=$2 tag=$3; shift 3
h5="../results/${data}_PFLPRFZ_${tag}_${i}.h5"; log="../logs/revision/${data}_${tag}_${i}.log"
[ -s "$h5" ] && exit 0
../.venv/bin/python main.py -m CNN -nc 20 -jr 0.5 -lbs 32 -lr 0.01 -eg 5 -gr ${ROUNDS:-100} -rsd 0 \
  -algo PFLPRFZ -data "$data" -go "$tag" -pv "$i" -t $((i+1)) "$@" > "$log" 2>&1
[ -s "$h5" ] && echo "done $data $tag $i $(date +%H:%M)" || echo "FAILED $data $tag $i"
exit 0
