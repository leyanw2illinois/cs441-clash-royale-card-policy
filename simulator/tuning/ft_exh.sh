#!/bin/bash
# ft (2026-12-10): one exhibition chunk with ft_exhibition.py, set up exactly like run_exh_v1.sh (general / spec2:
# env.sh, FL_FIX=mult,pend,events,cards,phase, FL_DIAG=1, FL_SAMPLE=0) or run_exh_ev.sh (everlight: env_ev.sh,
# FL_BRANCH=everlight, FL_FIX=mult,events,cards,phase), 1 torch thread, nice 19.
# usage: ft_exh.sh general|spec2|everlight CARD TAU OUT G0 G1 SEED0 LOG      done marker: OUT/ft_done (games.jsonl has G1-G0 games)
K=$1; export FT_CARD=$2 FT_TAU=$3; OUT=$4; G0=$5; G1=$6; S0=$7; LOG=$8
T=$HOME/katacr-reproduction/sim/tuning; OUT=$(realpath -m $OUT); LOG=$(realpath -m $LOG)
FLC=$HOME/katacr-reproduction/third_party/FirstLight_CR/checkpoints
if [ $K = everlight ]; then
  source $HOME/katacr-reproduction/sim/fl_adapter/env_ev.sh
  export FL_BRANCH=everlight FL_FIX=mult,events,cards,phase
  C=$HOME/katacr-reproduction/third_party/fl_everlight/v15-general-il100-kl5e-2-v80.pt
else
  source $HOME/katacr-reproduction/sim/fl_adapter/env.sh
  export FL_FIX=mult,pend,events,cards,phase FL_DIAG=1 FL_SAMPLE=0
  [ $K = general ] && C=$FLC/General/checkpoint-step-00000460.pt
  [ $K = spec2 ] && C=$FLC/2_6hog_expert/hog26-specialist2.pt
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -f $OUT/ft_done ] && exit 0
rm -rf $OUT; mkdir -p $OUT
cd $HOME/katacr-reproduction/sim/fl_adapter
nice -n 19 $PY -u $T/ft_exhibition.py $C $OUT $G0 $G1 $S0 > $LOG 2>&1 < /dev/null
N=$(wc -l < $OUT/games.jsonl)
[ "$N" = $((G1 - G0)) ] && date -u > $OUT/ft_done
