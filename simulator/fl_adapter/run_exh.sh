#!/bin/bash
# usage: run_exh.sh CKPT OUT G0 G1 SEED0 LOG   (nice 19, 1 torch thread, done marker ALL_DONE in LOG)
source $HOME/katacr-reproduction/sim/fl_adapter/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $HOME/katacr-reproduction/sim/fl_adapter
exec nice -n 19 $PY -u fl_exhibition.py "$1" "$2" "$3" "$4" "$5" > "$6" 2>&1 < /dev/null
