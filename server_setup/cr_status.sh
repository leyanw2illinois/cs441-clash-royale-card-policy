#!/bin/bash
# Live view of the simulator jobs. Run in a JupyterLab terminal:  bash ~/cr_status.sh   (Ctrl+C to quit)
cd ~/katacr-reproduction/sim/tuning
while true; do
  clear
  echo "=== $(date -u '+%F %T UTC') | simulator/training python processes: $(pgrep -fc 'bin/python.*(ck_run_cfg|si_gen|si_train|bs_)') ==="
  echo; echo "--- progress (logs updated in the last 10 minutes) ---"
  find out ../../event_policy/out -name '*.log' -mmin -10 2>/dev/null | sort | while read f; do
    printf '%-40s %s\n' "$(basename "$f" .log)" "$(tail -c 600 "$f" | tr '\r' '\n' | grep -v '^$' | tail -n 1 | cut -c1-120)"
  done
  echo; echo "--- newest finished result table ---"
  s=$(ls -t out/*/summary_*.txt 2>/dev/null | head -1); echo "$s"
  grep -E '^-- vs|^[a-z]+_[a-z0-9_.]+ +[0-9]+ ' "$s" 2>/dev/null | cut -c1-64 | head -14
  echo; echo "(columns: name, games, win rate, draw, crowns for, crowns against, crown diff)"
  sleep 5
done
