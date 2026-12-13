#!/bin/bash
# dg (2026-12-10) Step 0: shadow validation (seat of the real FL) + closed-loop disagreement of two candidate
# round-1 students vs FL General, dev seeds 465000-465099 (Hog 2.6 mirror, greedy, FL v1 adapter).  Resumable.
#   setsid nohup bash dg_step0.sh >> out/dg/step0.log 2>&1 < /dev/null &
cd $HOME/katacr-reproduction/sim/tuning
PY=$HOME/katacr-reproduction/envs/evt/bin/python
EP=$HOME/katacr-reproduction/event_policy/out
O=out/dg/step0; mkdir -p $O out/dg/logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
FLA="--fl general --fl_adapter fl_seat2:FLSeat2 --fl_fix mult,pend,events,cards,phase --deck0 0 --mode greedy --seed_lo 465000 --seed_hi 469999"
echo "DG_STEP0_START $(date -u)"
run() {  # name seats timing tau card seed0 games
  DG_SEATS=$2 DG_TIMING=$3 DG_TAU=$4 nice -n 5 $PY dg_exec.py flt_run.py --name $1 --card $EP/$5.pt $FLA --games $7 --seed0 $6 --envs $7 --outdir $O > out/dg/logs/s0_$1.log 2>&1
}
run val_c0 1 "" "" xi_r1 465200 24 &
run xi_c0 0 "" "" xi_r1 465000 34 &
run xi_c1 0 "" "" xi_r1 465034 33 &
run xi_c2 0 "" "" xi_r1 465067 33 &
run fg_c0 0 flc_t_s05 0.12 fli_ge 465000 50 &
run fg_c1 0 flc_t_s05 0.12 fli_ge 465050 50 &
wait
$PY dg_analyze.py "$O/val_c*__fl" --name validation_seat1 --json $O/val.json
$PY dg_analyze.py "$O/xi_c*__fl" --name xi_r1_orig_t055 --json $O/xi.json
$PY dg_analyze.py "$O/fg_c*__fl" --name fli_ge_flc_t_s05_t012 --json $O/fg.json
$PY flc_summary.py --combo "xi_r1 orig=$O/xi_c*__fl" --combo "fli_ge flc_t_s05 0.12=$O/fg_c*__fl" --pair "fli_ge flc_t_s05 0.12:xi_r1 orig"
echo "DG_STEP0_DONE $(date -u)"
