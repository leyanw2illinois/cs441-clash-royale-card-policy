#!/bin/bash
# 2026-12-09: v1 path unchanged?  One game (seed 460000, General, v1 fixes, diag on) with the pre-switch file
# (fl_exhibition_v1.py) and with the patched fl_exhibition.py, FL_BRANCH unset.  Compare games.jsonl minus wall_s.
source $HOME/katacr-reproduction/sim/fl_adapter/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FL_FIX=mult,pend,events,cards,phase FL_DIAG=1 FL_SAMPLE=0
unset FL_BRANCH
cd $HOME/katacr-reproduction/sim/fl_adapter
C=$FL_ROOT/checkpoints/General/checkpoint-step-00000460.pt
nice -n 19 $PY -u fl_exhibition_v1.py $C out/ev/v1check_old 0 1 460000 > out/ev/v1check_old.log 2>&1 &
nice -n 19 $PY -u fl_exhibition.py $C out/ev/v1check_new 0 1 460000 > out/ev/v1check_new.log 2>&1 &
wait
echo V1CHECK_DONE
