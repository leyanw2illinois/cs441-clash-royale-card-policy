#!/bin/bash
# 2026-12-09 dev exhibition: pre_v3 (L10p: tau 0.08, lock 1.0, opp_info perfect) vs Everlight, Hog 2.6 plain mirror,
# argmax, diag on, seeds 460000+g, g in [0, N).  3 processes (games split in thirds), each resumable, ALL_DONE in
# out/ev/NAME/pK.log.  usage: run_dev_ev.sh NAME N      (NAME e.g. dev40)
cd $HOME/katacr-reproduction/sim/fl_adapter
CK=$HOME/katacr-reproduction/third_party/fl_everlight/v15-general-il100-kl5e-2-v80.pt
N=${2:-40}
export FL_DIAG=1 FL_SAMPLE=0
mkdir -p out/ev/$1
for k in 0 1 2; do
  a=$((k * N / 3)); b=$(((k + 1) * N / 3))
  setsid nohup ./run_exh_ev.sh $CK out/ev/$1/p$k $a $b 460000 out/ev/$1/p$k.log > /dev/null 2>&1 < /dev/null &
done
