#!/bin/bash
# 2026-12-08: the two 60-game exhibitions again (same seeds 7000000+g, our seat g%2, argmax, Hog 2.6 plain mirror)
# with adapter v1 (FL_FIX=mult,pend,events,cards,phase; ghost left out: its deploying units carry no hp), FL_DIAG on; 4 processes per checkpoint, each in out/exh_*_v1/pK, merged by
# merge_exh_v1.sh.  Each process logs ALL_DONE in out/exh_*_v1/pK.log.  usage: run_exh_v1.sh [general|spec2 ...]
cd $HOME/katacr-reproduction/sim/fl_adapter
FL=$HOME/katacr-reproduction/third_party/FirstLight_CR/checkpoints
export FL_FIX=mult,pend,events,cards,phase FL_DIAG=1 FL_SAMPLE=0
[ $# -eq 0 ] && set -- general spec2
for n in "$@"; do
  case $n in general) c=General/checkpoint-step-00000460.pt ;; spec2) c=2_6hog_expert/hog26-specialist2.pt ;; esac
  mkdir -p out/exh_${n}_v1
  for k in 0 1 2 3; do
    setsid nohup ./run_exh.sh $FL/$c out/exh_${n}_v1/p$k $((k * 15)) $((k * 15 + 15)) 7000000 out/exh_${n}_v1/p$k.log > /dev/null 2>&1 < /dev/null &
  done
done
