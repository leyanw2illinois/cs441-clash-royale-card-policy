#!/bin/bash
# 2026-12-09 usage: run_exh_ev.sh CKPT OUT G0 G1 SEED0 LOG   Everlight (FirstLight yes-delay) twin of run_exh.sh:
# yes-delay code tree (env_ev.sh), FL_BRANCH=everlight, nice 19, 1 torch thread, ALL_DONE in LOG; resumable (skips
# games already in OUT/games.jsonl).
source $HOME/katacr-reproduction/sim/fl_adapter/env_ev.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FL_BRANCH=everlight
export FL_FIX=${FL_FIX:-mult,events,cards,phase}
cd $HOME/katacr-reproduction/sim/fl_adapter
exec nice -n 19 $PY -u fl_exhibition.py "$1" "$2" "$3" "$4" "$5" >> "$6" 2>&1 < /dev/null
