#!/bin/bash
# dg_ intervention runs (Hog mirror vs pre_v3, seeds 470000-470199 as dg_trend): pre_v3 with hog one row back; bsd_r3 with hog moved to the bridge row
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
O=out/dg/shift; mkdir -p $O/logs
while pgrep -f "smoke_back" > /dev/null; do sleep 10; done
X="--lock 1.0 --opp_info perfect --threads 2 --opp vs --card1 pre_v3 --deck0 0 --deck1 0 --games 100 --envs 100 --outdir $O"
for s in 0 1; do
  W=""; [ $s = 1 ] && W="--swap"
  nice -n 19 $PY -u dg_shift_run.py --dy 1 --name back_pre_v3.s$s --card pre_v3 $W --seed0 $((470000 + 100 * s)) $X > $O/logs/back_pre_v3.s$s.log 2>&1 &
  nice -n 19 $PY -u dg_shift_run.py --yset 17 --name fwd_bsd_r3.s$s --card bsd_r3 $W --seed0 $((470000 + 100 * s)) $X > $O/logs/fwd_bsd_r3.s$s.log 2>&1 &
done
wait
echo ALL_DONE_DGS
