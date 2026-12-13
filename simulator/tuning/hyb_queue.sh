#!/bin/bash
# hyb (2026-12-11 18:10): memory-aware queue. Jobs in priority order (A, F vs FL General first, then B, X, the xi_r1
# games, A2 last). Each process runs at most 32 new games (32 envs, one wave) and exits; a job is repeated until its
# hyb_done.json exists. A new process starts only if fewer than PAR of mine run and cgroup memory.current < 19 GB.
cd ~/katacr-reproduction/sim/tuning
PY=../../envs/evt/bin/python
PAR=$1
[ -z "$PAR" ] && PAR=3
export JAVA_TOOL_OPTIONS=-Xmx1g
export MALLOC_ARENA_MAX=2
Q=out/hyb/logs/queue.txt
: > $Q
for a in A F; do for c in 0 1 2; do lo=$((236000 + 64 * c)); echo "$a""_gen_c$c --agent $a --opp general --seat 0 --rule 16000 --lo $lo --hi $((lo + 63))" >> $Q; done; done
for c in 0 1 2; do lo=$((236000 + 64 * c)); echo "B_gen_c$c --agent B --opp general --seat 0 --rule 16000 --lo $lo --hi $((lo + 63))" >> $Q; done
for c in 1 2; do lo=$((236000 + 64 * c)); echo "X_gen_c$c --agent X --opp general --seat 0 --rule 16000 --lo $lo --hi $((lo + 63))" >> $Q; done
for a in X A F B; do for s in 0 1; do echo "$a""_mir_s$s --agent $a --opp xi_r1 --seat $s --rule 16000 --lo 299500 --hi 299599" >> $Q; done; done
for c in 0 1 2; do lo=$((236000 + 64 * c)); echo "A2_gen_c$c --agent A --opp general --seat 0 --rule 19000 --lo $lo --hi $((lo + 63))" >> $Q; done
for s in 0 1; do echo "A2_mir_s$s --agent A --opp xi_r1 --seat $s --rule 19000 --lo 299500 --hi 299599" >> $Q; done
if [ "$2" = conf ]; then
  mv $Q $Q.dev
  : > $Q
  for a in A X F; do for c in 0 1 2 3; do lo=$((8102200 + 50 * c)); echo "c_$a""_gen_c$c --agent $a --opp general --seat 0 --rule 16000 --lo $lo --hi $((lo + 49))" >> $Q; done; done
  cat $Q.dev >> $Q
fi
while true; do
  left=0
  while read -r name args; do
    [ -f out/hyb/runs/$name/hyb_done.json ] && continue
    left=1
    pgrep -f "hyb_run.py --name $name " > /dev/null && continue
    n=$(pgrep -f '^../../envs/evt/bin/python -u hyb_run.py --name' | wc -l)
    cur=$(cat /sys/fs/cgroup/memory.current)
    if [ "$n" -lt "$PAR" ] && [ "$cur" -lt 20401094656 ]; then
      echo "$(date +%T) start $name (mine $n, cur_mb $((cur / 1048576)))" >> out/hyb/logs/queue_log.txt
      setsid nohup nice -n 10 timeout 2h $PY -u hyb_run.py --name $name $args --envs 32 --max_new 32 >> out/hyb/logs/$name.log 2>&1 < /dev/null &
      sleep 30
    fi
  done < $Q
  [ "$left" = 0 ] && break
  sleep 30
done
echo "$(date +%T) QUEUE_DONE $2" >> out/hyb/logs/queue_log.txt
