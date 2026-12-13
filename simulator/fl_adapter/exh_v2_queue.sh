#!/bin/bash
# Coordinator, 2026-12-09: formal Everlight exhibition (seeds 7000000+g, 60 games), queued to start after the flt batch ends.
cd $HOME/katacr-reproduction/sim/fl_adapter
L=$HOME/katacr-reproduction/sim/tuning/out/flt/full/flt_go.log
echo "waiting for ALL_DONE_FLT $(date -u)" > exh_v2_queue.log
while ! grep -q ALL_DONE_FLT $L; do sleep 60; done
echo "start $(date -u)" >> exh_v2_queue.log
bash run_exh_v2.sh >> exh_v2_queue.log 2>&1
for i in $(seq 1 240); do
  n=$(cat out/exh_everlight_v2/p*/games.jsonl 2>/dev/null | wc -l)
  if [ "$n" -ge 60 ]; then break; fi
  sleep 60
done
echo "games $n $(date -u)" >> exh_v2_queue.log
bash merge_exh_v2.sh >> exh_v2_queue.log 2>&1
echo "EXH_V2_DONE $(date -u)" >> exh_v2_queue.log
