#!/bin/bash
# dg_ diagnostic: Hog 2.6 mirror vs pre_v3 for earlier bsd rounds (seeds 470000-470199, paired across checkpoints)
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
O=out/dg/trend; mkdir -p $O/logs
X="--lock 1.0 --opp_info perfect --threads 2"
for CK in $*; do
  for s in 0 1; do
    W=""; [ $s = 1 ] && W="--swap"
    nice -n 19 $PY -u bsd_run.py --name hog_$CK.s$s --opp vs --card $CK --card1 pre_v3 --deck0 0 --deck1 0 $W --games 100 --seed0 $((470000 + 100 * s)) --envs 100 --outdir $O $X > $O/logs/hog_$CK.s$s.log 2>&1 &
  done
done
wait
echo ALL_DONE_DGT $*
