#!/bin/bash
# usage: run_bg.sh CKPT OUT N SEED LOG  (detached FL-vs-trainer run, done marker ALL_DONE in LOG)
source $HOME/katacr-reproduction/sim/fl_adapter/env.sh
cd $HOME/katacr-reproduction/sim/fl_adapter
exec $PY -u fl_vs_trainer.py "$1" "$2" "$3" "$4" > "$5" 2>&1 < /dev/null
