#!/bin/bash
# rs2 (2026-12-09): search at play time on top of xi_r1.  NEW file.  At most 4 processes (xargs -P 4).
#   seeds: block 293000-294999 (mirror 293000-293049 both seats; FL 293100-293163; smoke 294000-294199)
#   M1 xi_r1+search vs xi_r1 | M2 xi_r1+search vs pre_v3 (mirror, Hog 2.6, search seat 0 and 1, 50 seeds each)
#   M1off / M2off the same pairs without search | F1 xi_r1 vs FL General (64) | F2 + search, rollout opp xi_r1 |
#   F3 + search, rollout opp fli_ge (FL arms in 2 chunks of 32).  Fair information, K 6, H 10, tau 0.055.
# Resumable (runs skip when rs_done.json exists).  Last log line ALL_DONE_RS2 (also after FAILED).
# Start / resume:  cd ~/katacr-reproduction/sim/tuning; nohup bash rs2_go.sh >> out/rs2/rs2_go.log 2>&1 &
cd ~/katacr-reproduction/sim/tuning || exit 1
PY=$HOME/katacr-reproduction/envs/evt/bin/python
EP=$HOME/katacr-reproduction/event_policy/out
XI=$EP/xi_r1.pt; GE=$EP/fli_ge.pt
O=out/rs2; S=$O/smoke; L=$O/logs
mkdir -p $O $S $L
fail() { echo "FAILED $*  $(date -u)"; echo ALL_DONE_RS2 $(date -u); exit 1; }
[ -f $XI ] && [ -f $GE ] || fail "missing checkpoints"
echo "RS2_START $(date -u)"
job() {   # job OUTDIR NAME ARGS...
  local od=$1 n=$2; shift 2
  echo "[ -f $od/$n/rs_done.json ] || nice $PY -u rs2_run.py --name $n --outdir $od --card $XI $* > $L/$(basename $od).$n.log 2>&1"
}
run() {
  xargs -P 4 -I CMD bash -c CMD < $1
  for n in $(sed -n 's/^\[ -f \([^ ]*\)\/rs_done.json .*/\1/p' $1); do [ -f $n/rs_done.json ] || fail "run $n"; done
}
: > $L/jobs_smoke.txt
job $S F3.c0 --opp fl --mode fair --roll_opp $GE --games 2 --seed0 294000 >> $L/jobs_smoke.txt
job $S M2.s1 --opp mirror --mode fair --card1 pre_v3 --seat 1 --games 2 --seed0 294100 >> $L/jobs_smoke.txt
run $L/jobs_smoke.txt
$PY rs2_report.py $S || fail "smoke report"
echo "SMOKE_DONE $(date -u)"
: > $L/jobs.txt
for c in 0 1; do
  job $O F2.c$c --opp fl --mode fair --games 32 --seed0 $((293100 + 32 * c)) >> $L/jobs.txt
  job $O F3.c$c --opp fl --mode fair --roll_opp $GE --games 32 --seed0 $((293100 + 32 * c)) >> $L/jobs.txt
done
for s in 0 1; do
  job $O M1.s$s --opp mirror --mode fair --card1 $XI --seat $s --games 50 --seed0 293000 >> $L/jobs.txt
  job $O M2.s$s --opp mirror --mode fair --card1 pre_v3 --seat $s --games 50 --seed0 293000 >> $L/jobs.txt
done
job $O F1.c0 --opp fl --mode off --games 64 --seed0 293100 >> $L/jobs.txt
for s in 0 1; do
  job $O M1off.s$s --opp mirror --mode off --card1 $XI --seat $s --games 50 --seed0 293000 >> $L/jobs.txt
  job $O M2off.s$s --opp mirror --mode off --card1 pre_v3 --seat $s --games 50 --seed0 293000 >> $L/jobs.txt
done
run $L/jobs.txt
$PY rs2_report.py $O || fail "report"
echo ALL_DONE_RS2 $(date -u)
