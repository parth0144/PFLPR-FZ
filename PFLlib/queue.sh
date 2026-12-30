#!/usr/bin/env bash
# Control the revision runs:  bash queue.sh pause | resume | status
# pause   freezes the runs where they are (they stay in memory, using no CPU/GPU)
# resume  continues them; if they are gone (restart, app closed) it starts the
#         queue again, which skips every finished run
cd "$(dirname "$0")" || exit 1
jobs_() { pgrep -f "run_revision_job.sh"; }                    # xargs + job scripts
trains() { for p in $(jobs_); do pgrep -P "$p" -f "main.py"; done | sort -u; }
queue() { pgrep -f "^bash run_revision.sh"; }
frozen() { for p in $(trains); do ps -o stat= -p "$p"; done | grep -c T; }
finished() { bash -c 'DRY_RUN=1 bash run_revision.sh' | tail -n +2 | while read -r i d t _; do
  [ -s "results/${d}_PFLPRFZ_${t}_${i}.h5" ] && echo x; done | wc -l | tr -d ' '; }
case "$1" in
  pause)
    [ -z "$(jobs_)" ] && { echo "Nothing is running."; exit 0; }
    kill -STOP $(jobs_); kill -STOP $(trains) 2>/dev/null
    pkill -f "^caffeinate -i -s (bash run_revision.sh|-w)"      # let the Mac sleep
    sleep 1; echo "Paused: $(frozen) of $(trains | wc -l | tr -d ' ') runs frozen, $(finished)/123 finished." ;;
  resume)
    if [ -n "$(jobs_)" ]; then
      kill -CONT $(trains) 2>/dev/null; kill -CONT $(jobs_)
      pgrep -f "^caffeinate -i -s" >/dev/null ||
        nohup caffeinate -i -s -w "$(queue | head -1)" >/dev/null 2>&1 &
      sleep 1; echo "Resumed: $(trains | wc -l | tr -d ' ') runs going, $(finished)/123 finished."
    else
      nohup caffeinate -i -s bash run_revision.sh >> logs/revision/queue.log 2>&1 &
      sleep 3; echo "Queue started again: $(finished)/123 already finished and skipped."
    fi ;;
  status)
    n=$(trains | wc -l | tr -d ' '); f=$(frozen)
    if [ "$n" = 0 ]; then s="not running"; elif [ "$f" -gt 0 ]; then s="paused"; else s="running"; fi
    echo "$s: $(finished)/123 finished, $n in progress" ;;
  *) echo "usage: bash queue.sh pause | resume | status" ;;
esac
