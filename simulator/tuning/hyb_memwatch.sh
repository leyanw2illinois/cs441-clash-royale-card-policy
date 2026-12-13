#!/bin/bash
# hyb: log cgroup memory.current and the RSS (MB) of every hyb_run.py process every 30 s to out/hyb/logs/memwatch.txt.
# Above 28 GB it stops ONE of my hyb_run processes, lowest priority first (A2, xi_r1 games, B, X, F, A); the queue
# restarts it later (per-game resume).
cd ~/katacr-reproduction/sim/tuning
while true; do
  cur=$(cat /sys/fs/cgroup/memory.current)
  rss=$(ps -C python -o pid=,rss=,args= | grep 'hyb_run.py --name' | awk '{printf "%s:%d:%s ", $1, $2/1024, $6}')
  echo "$(date +%T) cur_mb $((cur / 1048576)) $rss" >> out/hyb/logs/memwatch.txt
  if [ "$cur" -gt 30064771072 ]; then
    for pat in 'name A2_' 'name [A-Z]*_mir_' 'name B_' 'name X_' 'name F_' 'name A_'; do
      p=$(pgrep -f "hyb_run.py --$pat" | head -1)
      if [ -n "$p" ]; then echo "$(date +%T) OVER 28GB: stopping $p ($pat)" >> out/hyb/logs/memwatch.txt; kill $p; break; fi
    done
  fi
  sleep 30
done
