#!/bin/bash
# 2026-12-09: exhibition v2 = run_exh_v1.sh for the FirstLight yes-delay model Everlight (adapter fl_seat_ev, see
# NOTES section 8): same seeds 7000000+g, our seat g%2, argmax, Hog 2.6 plain mirror, level 11, 60 games, FL_DIAG on,
# FL_FIX=mult,events,cards,phase (no pend: Everlight sees the in-flight state natively), jitter 0..3 ticks as in its
# PPO training.  4 processes x 15 games in out/exh_everlight_v2/pK, each logs ALL_DONE in pK.log and is resumable
# (rerun this script after a server restart: finished games are skipped).  Merge: merge_exh_v2.sh.
cd $HOME/katacr-reproduction/sim/fl_adapter
CK=$HOME/katacr-reproduction/third_party/fl_everlight/v15-general-il100-kl5e-2-v80.pt
export FL_DIAG=1 FL_SAMPLE=0
mkdir -p out/exh_everlight_v2
for k in 0 1 2 3; do
  setsid nohup ./run_exh_ev.sh $CK out/exh_everlight_v2/p$k $((k * 15)) $((k * 15 + 15)) 7000000 out/exh_everlight_v2/p$k.log > /dev/null 2>&1 < /dev/null &
done
