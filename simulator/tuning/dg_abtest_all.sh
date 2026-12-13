#!/bin/bash
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
for k in 1 2 3 4 5 6 9; do for m in engaged ready; do
  nice -n 19 $PY dg_abtest.py $k 60 $((472000 + 400 * k)) $m 2>&1 | tail -n 1
done; done
echo ALL_DONE_DGAB
