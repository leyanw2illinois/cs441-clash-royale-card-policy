#!/bin/bash
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
until grep -q ALL_DONE_DGS out/dg/shift/dg_shift.log 2>/dev/null; do sleep 15; done
for k in 1 2 3 4 5 6 9; do for m in engaged ready; do
  nice -n 19 $PY dg_abtest.py $k 60 $((472000 + 400 * k)) $m --spend 2>&1 | tail -n 1
done; done
nice -n 19 $PY dg_absum.py $(ls out/dg/abtest/*_spend.json) > out/dg/abtest_spend_summary.txt 2>&1
echo ALL_DONE_DGAB_SPEND
