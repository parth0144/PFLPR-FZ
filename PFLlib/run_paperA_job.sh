#!/usr/bin/env bash
# one Paper A job: arguments are passed straight to main.py (used by run_paperA.sh)
cd "$(dirname "$0")/system"
export PYTHONUNBUFFERED=1
args="$*"
name=$(echo "$args" | sed 's/.*-data \([^ ]*\).*-algo \([^ ]*\).*-go \([^ ]*\).*/\1_\2_\3/')
if ../.venv/bin/python main.py -m CNN -nc 20 -jr 0.5 -lbs 32 -lr 0.01 -lam 1.0 -al 1.0 -eg 5 -gr 100 "$@" > "../logs/paperA/${name}.log" 2>&1; then
    echo "done ${name} $(date +%H:%M)"
else
    echo "FAILED ${name} (see logs/paperA/${name}.log)"
fi
