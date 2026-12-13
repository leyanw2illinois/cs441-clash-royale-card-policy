#!/bin/bash
# xi (2026-12-09): expert iteration with crforge rollout search.  Round R: generate with privileged search (K 6, H 10,
# at every would-be play) from the current accepted student CUR (xi_gen.py: mirror self-play on the 10 bsd decks, both
# seats searched; + CUR seat 0 vs batched FirstLight General, seat 0 searched) -> distil the searched (card, cell) into the
# card / placement model (xi_train.py: init CUR, all rounds' rows so far, half of every batch human replays; WAIT rows not
# used, timing model fixed) -> gate WITHOUT search (flt_gate.py --reference: 10-deck mirror vs pre_v3 + FL General on the
# flt gate seeds; plus the candidate vs CUR, Hog mirror both seats) -> xi_decide.py: ACCEPT iff the mirror improves on CUR
# beyond noise (paired, > 1.96 SE) and FL G is not worse beyond noise (paired dG >= -1.96 SE); else the next round
# generates again from CUR.
#   bash xi_go.sh [smoke|full]          RESUME after a restart: run exactly the same command again
# Parameters (environment variables, read on the FIRST start and frozen in OUT/config.env): RMAX, NMJ (mirror jobs),
#   MSPEC (deck spec of one mirror job "id:games,..."), NMG (its games), NFJ (FL jobs), NFG (games per FL job), K, H, TAU,
#   STEPS (0 = auto), PAR, FLG / FLCH (FL gate games / chunk), GG (mirror gate games per deck and seat), VPG (vs-prev games).
# Seeds.  full: generation and gates 140000-199999 ONLY (asserted here and in xi_gen.py), except the FL gate, which reuses
#   flt's gate seeds 236000-236191 on purpose (paired with pre_v3's reference = flt's bs_p0 gate).
#   round R: block B = 140000 + 8000 (R-1): mirror job j seeds B + 200 j .., FL job j seeds B + 1000 + 100 j .. (R <= 6)
#   gate: mirror deck k 190000 + 200 k .. +GG-1 (both seats) -> 190000-191899; vs-prev 192000 .. +VPG-1.
#   smoke: 290000-299999: block 295000, mirror gate 297000 + 200 k, FL gate 298000, vs-prev 299000.
# Checkpoints: full event_policy/out/xi_r<R>.pt, smoke OUT/ckpt/xi_smoke_r<R>.pt.
# Markers: gen dir done with xi_done.json (else deleted and rerun); training skipped when the checkpoint exists;
#   gate when gate.json, vs-prev runs when bsd_run.json, decision when decision.json; rounds OUT/state/r<R>.done; accepted
#   student OUT/state/acc.  Last log line ALL_DONE_XI (also after a FAILED line).  Log: OUT/xi_go.log.
cd ~/katacr-reproduction/sim/tuning || exit 1
PY=~/katacr-reproduction/envs/evt/bin/python
EP=~/katacr-reproduction/event_policy/out
MODE=${1:-full}
fail() { echo "FAILED $*  $(date -u)"; echo ALL_DONE_XI $(date -u); exit 1; }
O=out/xi/$MODE
mkdir -p $O/state $O/gen $O/gate $O/logs
if [ -f $O/config.env ]; then
  source $O/config.env; echo "XI_RESUME mode $MODE $(date -u)"
else
  if [ "$MODE" = smoke ]; then
    D_RMAX=1; D_NMJ=1; D_MSPEC="0:1,1:1,2:1,3:1,4:1,5:1,6:1,7:1,8:1,9:1"; D_NMG=10; D_NFJ=1; D_NFG=2; D_STEPS=20; D_PAR=3
    D_FLG=4; D_FLCH=4; D_GG=2; D_DECKS=0,1; D_VPG=2
    D_LO=290000; D_HI=299999; D_GEN0=295000; D_BLK=2000; D_MB=297000; D_FLG0=298000; D_VP0=299000; D_GHI=299999; D_PFX=xi_smoke
  elif [ "$MODE" = full ]; then
    D_RMAX=5; D_NMJ=2; D_MSPEC="0:18,1:6,2:6,3:6,4:6,5:6,6:6,7:6,8:6,9:6"; D_NMG=72; D_NFJ=3; D_NFG=24; D_STEPS=0; D_PAR=5
    D_FLG=192; D_FLCH=64; D_GG=100; D_DECKS=0,1,2,3,4,5,6,7,8,9; D_VPG=100
    D_LO=140000; D_HI=199999; D_GEN0=140000; D_BLK=8000; D_MB=190000; D_FLG0=236000; D_VP0=192000; D_GHI=236191; D_PFX=xi
  else
    echo "usage: bash xi_go.sh smoke|full"; exit 1
  fi
  cat > $O/config.env <<EOF
RMAX=${RMAX:-$D_RMAX}
NMJ=${NMJ:-$D_NMJ}
MSPEC=${MSPEC:-$D_MSPEC}
NMG=${NMG:-$D_NMG}
NFJ=${NFJ:-$D_NFJ}
NFG=${NFG:-$D_NFG}
K=${K:-6}
H=${H:-10}
TAU=${TAU:-0.055}
STEPS=${STEPS:-$D_STEPS}
PAR=${PAR:-$D_PAR}
FLG=${FLG:-$D_FLG}
FLCH=${FLCH:-$D_FLCH}
GG=${GG:-$D_GG}
DECKS=$D_DECKS
VPG=${VPG:-$D_VPG}
LO=$D_LO
HI=$D_HI
GEN0=$D_GEN0
BLK=$D_BLK
MB=$D_MB
FLG0=$D_FLG0
VP0=$D_VP0
GHI=$D_GHI
PFX=$D_PFX
EOF
  source $O/config.env; echo "XI_START mode $MODE $(date -u)"
fi
cat $O/config.env | paste -sd' '
[ "$MODE" = full ] && { [ $LO = 140000 ] && [ $HI = 199999 ] || fail full mode seeds must be 140000-199999; }
[ $((GEN0 + BLK * RMAX - 1)) -lt $MB ] || fail generation blocks overlap the gate seeds
MAXD=$(echo $DECKS | tr , "\n" | sort -n | tail -n 1)
[ $((MB + 200 * MAXD + GG - 1)) -lt $VP0 ] && [ $((VP0 + VPG - 1)) -le $HI ] || fail gate seeds outside the range
[ $FLG0 -ge 500000 ] && fail reserved seeds
[ -f $EP/pre_v3.pt ] || fail missing pre_v3
L=$O/logs
CKD=$EP; [ "$MODE" = smoke ] && CKD=$PWD/$O/ckpt
mkdir -p $CKD
cardp() { if [ "$1" = pre_v3 ]; then echo pre_v3; else echo $CKD/$1.pt; fi; }   # checkpoint argument (smoke: own dir)

# pre_v3 reference gate: full = flt's bs_p0 gate (same FL seeds and setup; read only, linked); smoke = run it
if [ ! -e $O/gate/pre_v3 ]; then
  if [ "$MODE" = full ]; then
    [ -f out/flt/full/gate/bs_p0/gate.json ] || fail missing flt reference gate bs_p0
    ln -s "$(readlink -f out/flt/full/gate/bs_p0)" $O/gate/pre_v3
  fi
fi
gate() {   # gate CAND: flt_gate.py --reference (FL + 10-deck mirror vs pre_v3), all without search
  local C=$1
  if [ ! -f $O/gate/$C/gate.json ]; then
    $PY -u flt_gate.py --cand $(cardp $C) --dir $O/gate/$C --seed_lo $LO --seed_hi $GHI --fl general --fl_seed0 $FLG0 --fl_games $FLG \
      --chunk $FLCH --mirror_base $MB --mirror_games $GG --decks $DECKS --par $PAR --reference >> $L/gate_$C.log 2>&1 \
      || { tail -n 3 $L/gate_$C.log; return 1; }
  fi
  grep "^GATE" $L/gate_$C.log | tail -n 2 | cut -c1-250
}
vsprev() {  # vsprev CAND PREV: Hog 2.6 mirror, CAND in seat 0 and (swap) seat 1
  local C=$1 P=$2 s SW d
  for s in 0 1; do
    SW=""; [ $s = 1 ] && SW=--swap
    d=$O/gate/$C/vsprev/vp.s$s"__vs"
    [ -f $d/bsd_run.json ] || { rm -rf $d; $PY -u bsd_run.py --name vp.s$s --opp vs --card $(cardp $C) --card1 $(cardp $P) --deck0 0 --deck1 0 \
      --games $VPG --seed0 $VP0 --envs $VPG $SW --outdir $O/gate/$C/vsprev > $L/vp_$C.s$s.log 2>&1; } &
  done
  wait
  for s in 0 1; do [ -f $O/gate/$C/vsprev/vp.s$s"__vs"/bsd_run.json ] || return 1; done
}
if [ "$MODE" = smoke ]; then gate pre_v3 || fail reference gate pre_v3; fi
[ -f $O/gate/pre_v3/gate.json ] || fail no pre_v3 reference gate
echo REF_GATE pre_v3 $(python3 -c "import json; d=json.load(open('$O/gate/pre_v3/gate.json')); print('FL G', d['fl_mean_G'], 'score', d['fl_score'], 'n', d['fl_games'])")

if [ -f $O/state/acc ]; then read CUR < $O/state/acc; else CUR=pre_v3; echo $CUR > $O/state/acc; fi
echo "chain: current $CUR $(date -u)"
CANDS=""
for R in $(seq 1 $RMAX); do
  NAME=$PFX"_r"$R
  CANDS=$CANDS,$NAME
  if [ -f $O/state/r$R.done ]; then echo "ROUND r$R already done: $(cat $O/state/r$R.done)"; continue; fi
  B=$((GEN0 + BLK * (R - 1))); G=$O/gen/r$R; mkdir -p $G
  END=$((B + 1000 + 100 * (NFJ - 1) + NFG - 1))
  [ $((B + 200 * (NMJ - 1) + NMG - 1)) -lt $((B + 1000)) ] && [ $NFG -le 100 ] && [ $END -lt $((B + BLK)) ] || fail round r$R seed block overflow
  [ $B -ge $LO ] && [ $END -le $HI ] || fail round r$R seeds outside $LO-$HI
  echo ROUND r$R $NAME gen_from $CUR seeds $B-$END planned: mirror $NMJ x $NMG games "($MSPEC)" both seats searched, FL $NFJ x $NFG games, K $K H $H tau $TAU $(date -u)
  J=$G/jobs.txt; : > $J
  for j in $(seq 0 $((NMJ - 1))); do
    echo "[ -f $G/m$j/xi_done.json ] || { rm -rf $G/m$j; nice -n 5 $PY -u xi_gen.py --name m$j --kind mirror --card $(cardp $CUR) --decks $MSPEC --games $NMG --seed0 $((B + 200 * j)) --seed_lo $LO --seed_hi $HI --K $K --H $H --tau $TAU --outdir $G > $L/g_r$R.m$j.log 2>&1; }" >> $J
  done
  for j in $(seq 0 $((NFJ - 1))); do
    echo "[ -f $G/f$j/xi_done.json ] || { rm -rf $G/f$j; nice -n 5 $PY -u xi_gen.py --name f$j --kind fl --card $(cardp $CUR) --games $NFG --seed0 $((B + 1000 + 100 * j)) --seed_lo $LO --seed_hi $HI --K $K --H $H --tau $TAU --outdir $G > $L/g_r$R.f$j.log 2>&1; }" >> $J
  done
  xargs -P $PAR -I CMD bash -c CMD < $J
  for j in $(seq 0 $((NMJ - 1))); do [ -f $G/m$j/xi_done.json ] || fail generation r$R m$j "($(tail -n 2 $L/g_r$R.m$j.log | cut -c1-200))"; done
  for j in $(seq 0 $((NFJ - 1))); do [ -f $G/f$j/xi_done.json ] || fail generation r$R f$j "($(tail -n 2 $L/g_r$R.f$j.log | cut -c1-200))"; done
  for f in $G/*/xi_done.json; do echo "  gen $(basename $(dirname $f)): $(python3 -c "import json; d=json.load(open('$f')); print('rows', d['rows'], 'wall_s', d['wall_s'], 's/search', d['s_per_search'], d['router'])")"; done
  echo GEN_DONE r$R $(date -u)
  if [ ! -f $CKD/$NAME.pt ]; then
    $PY -u xi_train.py --data $(ls $O/gen/r*/*/labels.npz | paste -sd,) --init $(cardp $CUR) --out $NAME --steps $STEPS \
      --report_dir $O --ckpt_dir $CKD > $L/train_$NAME.log 2>&1
  fi
  grep "^XI data" $L/train_$NAME.log | cut -c1-300
  tail -n 2 $L/train_$NAME.log | cut -c1-400
  [ -f $CKD/$NAME.pt ] || fail training r$R $NAME
  echo TRAIN_DONE r$R $NAME $(date -u)
  gate $NAME || fail gate r$R $NAME
  vsprev $NAME $CUR || fail vs-prev r$R $NAME
  if [ ! -f $O/gate/$NAME/decision.json ]; then
    $PY xi_decide.py --gate $O/gate --cand $NAME --acc $CUR > $L/decide_$NAME.log 2>&1 || fail decide r$R $NAME
  fi
  grep "^XI_GATE" $L/decide_$NAME.log | cut -c1-300
  DL=$(grep "^XI_DECISION" $L/decide_$NAME.log | tail -n 1); DEC=$(echo "$DL" | cut -d' ' -f2); WHY=$(echo "$DL" | cut -d' ' -f3-)
  if [ "$DEC" = ACCEPT ]; then
    echo "ACCEPT r$R $NAME: $WHY"; CUR=$NAME
  elif [ "$DEC" = REJECT ]; then
    echo "REJECT r$R $NAME: $WHY; next round generates again from $CUR"
  else
    fail gate r$R no decision
  fi
  echo $CUR > $O/state/acc
  echo "$DEC $NAME $(date -u)" > $O/state/r$R.done
  echo ROUND_END r$R accepted_now $CUR $(date -u)
done
$PY xi_decide.py --gate $O/gate --summary ${CANDS#,} | tee $O/summary.md
echo XI_FINAL accepted $CUR $(date -u)
echo ALL_DONE_XI $(date -u)
