#!/bin/bash
# xt (2026-12-09): paired game test of the fine-tuned timing model.  NEW file; the xi chain is not touched.
#   arms (card xi_r1 in all):  A = original timing, tau 0.055 | B = xt_1 timing, tau 0.055 |
#                              C = original timing, tau raised / lowered so its above-tau share matches B (control)
#   per arm: 10-deck mirror vs pre_v3 (original timing), 20 seeds per deck x both seats = 40 games per deck (400),
#            96 games vs FL General (flt gate setup).  Same seeds in every arm (paired).
#   seeds: block 390000-399999 (mirror 390000-390199, FL 391000-391095, smoke 399000-399599).
# Waits for ALL_DONE_FLI (out/fli/full/fli_go.log), at most 3 game processes.  Resumable: every run skips when its
# xt_done.json exists; tau_C is frozen in out/xt/tau_c.txt.  Last log line ALL_DONE_XT (also after FAILED).
# Resume / start:  cd ~/katacr-reproduction/sim/tuning; nohup bash xt_go.sh >> out/xt/xt_go.log 2>&1 &
cd ~/katacr-reproduction/sim/tuning || exit 1
PY=$HOME/katacr-reproduction/envs/evt/bin/python
CARD=$HOME/katacr-reproduction/event_policy/out/xi_r1.pt
XT=$HOME/katacr-reproduction/event_policy/out/xt_1.pt
G=out/xt/games; S=out/xt/smoke; L=out/xt/logs
PAR=3
mkdir -p $G $S $L
fail() { echo "FAILED $*  $(date -u)"; echo ALL_DONE_XT $(date -u); exit 1; }
[ -f $CARD ] || fail "no $CARD"
[ -f $XT ] || fail "no $XT"
echo "XT_START $(date -u) card $CARD timing $XT"
while ! grep -q ALL_DONE_FLI out/fli/full/fli_go.log 2>/dev/null && [ ! -e out/fli/full/ALL_DONE_FLI ]; do sleep 60; done
echo "FLI_DONE_SEEN $(date -u)"

# job line: ARM KIND TIMING TAU SWAP GAMES SEED0 OUTDIR
job() {
  local arm=$1 kind=$2 tim=$3 tau=$4 swap=$5 n=$6 s0=$7 od=$8 sw="" rn=fl
  [ "$kind" = mirror ] && rn=m.s$swap
  [ "$swap" = 1 ] && sw=--swap
  echo "[ -f $od/$arm/$rn/xt_done.json ] || nice $PY -u xt_run.py --arm $arm --kind $kind --card $CARD --timing $tim --tau $tau $sw --games $n --seed0 $s0 --outdir $od > $L/$(basename $od).$arm.$rn.log 2>&1"
}
runjobs() {
  xargs -P $PAR -I CMD bash -c CMD < $1
  for d in $(cat $1 | sed -n 's/^\[ -f \([^ ]*\)\/xt_done.json .*/\1/p'); do [ -f $d/xt_done.json ] || fail "run $d"; done
}

# smoke: 1 seed per deck both seats, 2 FL games, arms A and B
: > $L/jobs_smoke.txt
for arm in A B; do
  tim=orig; [ $arm = B ] && tim=$XT
  job $arm mirror $tim 0.055 0 10 399000 $S >> $L/jobs_smoke.txt
  job $arm mirror $tim 0.055 1 10 399000 $S >> $L/jobs_smoke.txt
  job $arm fl $tim 0.055 0 2 399500 $S >> $L/jobs_smoke.txt
done
runjobs $L/jobs_smoke.txt
$PY xt_report.py $S A B || fail "smoke report"
echo "SMOKE_DONE $(date -u)"

: > $L/jobs_ab.txt
for arm in A B; do
  tim=orig; [ $arm = B ] && tim=$XT
  job $arm fl $tim 0.055 0 96 391000 $G >> $L/jobs_ab.txt
  job $arm mirror $tim 0.055 0 200 390000 $G >> $L/jobs_ab.txt
  job $arm mirror $tim 0.055 1 200 390000 $G >> $L/jobs_ab.txt
done
runjobs $L/jobs_ab.txt
echo "AB_DONE $(date -u)"
$PY xt_report.py $G A B || fail "report A B"

if [ ! -s out/xt/tau_c.txt ]; then
  $PY xt_tauc.py $G A B > out/xt/tau_c.tmp || fail "tau_c"
  mv out/xt/tau_c.tmp out/xt/tau_c.txt
fi
TC=$(head -1 out/xt/tau_c.txt)
echo "ARM C threshold $TC $(date -u)"
: > $L/jobs_c.txt
job C fl orig $TC 0 96 391000 $G >> $L/jobs_c.txt
job C mirror orig $TC 0 200 390000 $G >> $L/jobs_c.txt
job C mirror orig $TC 1 200 390000 $G >> $L/jobs_c.txt
runjobs $L/jobs_c.txt
echo "C_DONE $(date -u)"
$PY xt_report.py $G A B,C || fail "report"
echo ALL_DONE_XT $(date -u)
