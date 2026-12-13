#!/bin/bash
# flt (2026-12-09): training rounds with FirstLight as an extra opponent group, modelled on bsd2_go.sh.
#   bash flt_go.sh [smoke|full]          (RESUME after a restart: run exactly the same command again)
# Each round R: generate (fl group = learner vs batched FirstLight, flt_run.py; plus bsd2's groups via bsd_run.py:
# trainer t0,t1, pool p0-p2, self-play sa/sb vs the last two accepted checkpoints) -> flt_train.py (bsd2 recipe + fl group,
# lost-game rule on non-fl rows only; arm opp+imit adds FL-seat imitation rows) -> flt_gate.py (both must hold: mean
# return vs FL >= last accepted, paired seeds; 10-deck mirror mean vs pre_v3 >= 0.50) -> accept / reject.
# Parameters (environment variables, read on the FIRST start and frozen in OUT/config.env; a resume reloads that file):
#   START (pre_v3 | bsd_r1 | any BS checkpoint name; pre_v3 means bs_p0 = pre_v3 with zero board injection), PREV2 (2nd
#   self-play opponent), FL (general | spec2 | path), FL_ADAPTER (module:Class), FL_FIX, ARM (opp | opp+imit), IMIT_W,
#   NFL (fl games per round), NT / NP / NS (games per trainer / pool / self job), RMAX, PAR (parallel jobs),
#   FLG (fl gate games), GG (mirror gate games per deck and seat), STEPS (train steps).
# Seeds.  full: 200000-239999 ONLY (asserted here and in flt_run.py / flt_gate.py via --seed_lo/--seed_hi):
#   round R (1..6): block B = 200000 + 6000 (R-1): fl chunks B .. B+NFL-1 (NFL <= 2000), t0/t1 B+2000+NT*i, p<i>
#   B+2000+2NT+NP*i, sa/sb after them; the block must end below B+6000 (asserted) -> 200000-235999
#   gate (same seeds for every candidate): fl 236000 .. +FLG-1 (FLG <= 2000); mirror deck k 238000+200k .. +GG-1 (both
#   seats, bsd2_gate.py) -> 238000-239999.
#   smoke: 465000-469999 (dev range): block 466000 + 500 (R-1) (fl at +0, others from +166), fl gate 468000, mirror 468500 + 200k (decks 0,1).
# Resumability: every generation job writes its own run dir; a dir counts as done only with its last file (flt_done.json
# for fl, bs_decisions.npz for bsd_run), otherwise it is deleted and rerun.  Training is skipped when
# event_policy/out/<name>.pt exists (torch.save is the last step); a gate when its gate.json exists; finished rounds
# leave OUT/state/r<R>.done and the accepted chain in OUT/state/acc (CUR PREV1 PREV2).  Last log line ALL_DONE_FLT
# (also after a FAILED line).  Log: OUT/flt_go.log (the launch command redirects there).
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
EP=~/katacr-reproduction/event_policy/out
MODE=$1; [ -z "$MODE" ] && MODE=full
fail() { echo "FAILED $*  $(date -u)"; echo ALL_DONE_FLT; exit 1; }
O=out/flt/$MODE
mkdir -p $O/state $O/gen $O/gate $O/logs
if [ -f $O/config.env ]; then
  source $O/config.env; echo "FLT_RESUME mode $MODE $(date -u)"
else
  if [ "$MODE" = smoke ]; then
    D_NFL=8; D_NT=8; D_NP=8; D_NS=8; D_RMAX=1; D_FLG=8; D_GG=4; D_DECKS=0,1; D_STEPS=100; D_MINROWS=50; D_PAR=6
    D_LO=465000; D_HI=469999; D_GEN0=466000; D_BLK=500; D_FLG0=468000; D_MB=468500; D_FLCH=8; D_PFX=flt_smoke
  else
    D_NFL=1200; D_NT=500; D_NP=300; D_NS=500; D_RMAX=6; D_FLG=192; D_GG=100; D_DECKS=0,1,2,3,4,5,6,7,8,9; D_STEPS=3000
    D_MINROWS=2000; D_PAR=8; D_LO=200000; D_HI=239999; D_GEN0=200000; D_BLK=6000; D_FLG0=236000; D_MB=238000; D_FLCH=64
    D_PFX=flt
  fi
  cat > $O/config.env <<EOF
START=${START:-pre_v3}
PREV2=${PREV2:-}
FL=${FL:-general}
FL_ADAPTER=${FL_ADAPTER:-fl_seat2:FLSeat2}
FL_FIX=${FL_FIX:-mult,pend,events,cards,phase}
ARM=${ARM:-opp}
IMIT_W=${IMIT_W:-1.0}
NFL=${NFL:-$D_NFL}
NT=${NT:-$D_NT}
NP=${NP:-$D_NP}
NS=${NS:-$D_NS}
RMAX=${RMAX:-$D_RMAX}
FLG=${FLG:-$D_FLG}
GG=${GG:-$D_GG}
DECKS=$D_DECKS
STEPS=${STEPS:-$D_STEPS}
MINROWS=$D_MINROWS
PAR=${PAR:-$D_PAR}
LO=$D_LO
HI=$D_HI
GEN0=$D_GEN0
BLK=$D_BLK
FLG0=$D_FLG0
MB=$D_MB
FLCH=$D_FLCH
PFX=$D_PFX
EOF
  source $O/config.env; echo "FLT_START mode $MODE $(date -u)"
fi
cat $O/config.env | paste -sd' '
X="--lock 1.0 --opp_info perfect --threads 2"
FLX="--fl $FL --fl_adapter $FL_ADAPTER --fl_fix $FL_FIX --seed_lo $LO --seed_hi $HI"
[ "$ARM" = opp ] || [ "$ARM" = opp+imit ] || fail unknown ARM $ARM
[ "$MODE" = full ] && { [ $LO = 200000 ] && [ $HI = 239999 ] || fail full mode seeds must be 200000-239999; }
LASTR=$((GEN0 + BLK * RMAX - 1)); [ $LASTR -lt $FLG0 ] || fail generation blocks overlap the gate seeds
[ $((FLG0 + FLG - 1)) -lt $MB ] || fail fl gate seeds overlap the mirror gate
[ $NFL -le $((BLK / 3)) ] || fail NFL too large for the block
for c in bs_p0 pre_v3; do [ -f $EP/$c.pt ] || fail missing checkpoint $c; done
# start checkpoint: pre_v3 is trained as bs_p0 (BS warm start of pre_v3, injection maps zero -> identical outputs)
S0=$START; [ "$START" = pre_v3 ] && S0=bs_p0
[ -f $EP/$S0.pt ] || fail missing start checkpoint $S0
if [ -z "$PREV2" ]; then PREV2=bs_p0; [ "$S0" = bs_p0 ] && PREV2=bsd_r1; fi
if [ -f $O/state/acc ]; then read CUR PREV1 PREV2 < $O/state/acc; else CUR=$S0; PREV1=$S0; echo "$CUR $PREV1 $PREV2" > $O/state/acc; fi
echo "chain: current $CUR self-play vs $PREV1,$PREV2 | arm $ARM | FL $FL $FL_ADAPTER $FL_FIX"
L=$O/logs

gate() {   # gate CAND [--reference | --ref FILE]
  local C=$1; shift
  [ -f $O/gate/$C/gate.json ] && return 0
  $PY -u flt_gate.py --cand $C --dir $O/gate/$C --seed_lo $LO --seed_hi $HI --fl $FL --fl_adapter $FL_ADAPTER --fl_fix $FL_FIX \
    --fl_seed0 $FLG0 --fl_games $FLG --chunk $FLCH --mirror_base $MB --mirror_games $GG --decks $DECKS --par $PAR "$@" \
    >> $L/gate_$C.log 2>&1 || { tail -n 3 $L/gate_$C.log; return 1; }
}
gate $S0 --reference || fail reference gate $S0
grep "^GATE" $L/gate_$S0.log
echo REF_GATE_DONE $(date -u)

for R in $(seq 1 $RMAX); do
  NAME=$PFX"_r"$R
  if [ -f $O/state/r$R.done ]; then echo "ROUND r$R already done: $(cat $O/state/r$R.done)"; continue; fi
  B=$((GEN0 + BLK * (R - 1))); G=$O/gen/r$R; mkdir -p $G
  TB=$((B + BLK / 3)); PB_=$((TB + 2 * NT)); SB=$((PB_ + 3 * NP)); END=$((SB + 2 * NS - 1))
  [ $END -lt $((B + BLK)) ] || fail round r$R seed block overflow
  [ $B -ge $LO ] && [ $END -le $HI ] || fail round r$R seeds outside $LO-$HI
  echo ROUND r$R $NAME gen_from $CUR self_vs $PREV1,$PREV2 seeds $B-$END planned games: fl $NFL "(chunks of $FLCH)" trainer 2x$NT pool 3x$NP self 2x$NS $(date -u)
  J=$G/jobs.txt; : > $J
  IMIT=""; [ "$ARM" = opp+imit ] && IMIT="--imit"
  for c0 in $(seq 0 $FLCH $((NFL - 1))); do
    n=$((NFL - c0)); [ $n -gt $FLCH ] && n=$FLCH; nm=fl$(printf %03d $((c0 / FLCH))); dd=$G/$nm"__fl"
    echo "[ -f $dd/flt_done.json ] || { rm -rf $dd; $PY -u flt_run.py --name $nm --card $CUR $FLX --mode sample --games $n --seed0 $((B + c0)) --envs $n $IMIT --outdir $G > $L/g_r$R.$nm.log 2>&1; }" >> $J
  done
  S="--card $CUR --mode sample --deck0 D --outdir $G $X"
  bj() { echo "[ -f $G/$1/bs_decisions.npz ] || { rm -rf $G/$1; $PY -u bsd_run.py $2 $S > $L/g_r$R.$1.log 2>&1; }" >> $J; }
  for i in 0 1; do bj t$i"__trainer" "--name t$i --opp trainer --games $NT --seed0 $((TB + NT * i)) --envs 128"; done
  for i in 0 1 2; do bj p$i"__pool" "--name p$i --opp pool --games $NP --seed0 $((PB_ + NP * i)) --envs 200"; done
  bj sa__self "--name sa --opp self --card1 $PREV1 --deck1 D --games $NS --seed0 $SB --envs 128"
  bj sb__self "--name sb --opp self --card1 $PREV2 --deck1 D --games $NS --seed0 $((SB + NS)) --envs 128"
  (grep bsd_run $J; grep flt_run $J) > $J.ord          # the long bsd_run jobs first, then the fl chunks
  xargs -P $PAR -I CMD bash -c CMD < $J.ord
  NFLD=$(ls $G/fl*__fl/flt_done.json 2>/dev/null | wc -l); NFLE=$(( (NFL + FLCH - 1) / FLCH ))
  [ $NFLD = $NFLE ] || fail generation r$R fl chunks $NFLD of $NFLE
  for r in t0__trainer t1__trainer p0__pool p1__pool p2__pool sa__self sb__self; do
    [ -f $G/$r/bs_decisions.npz ] || fail generation r$R $r
  done
  echo GEN_DONE r$R $(date -u)
  RUNS=$(ls -d $G/*__* | paste -sd,)
  IR=""; [ "$ARM" = opp+imit ] && IR="--imit_runs $(ls -d $G/fl*__fl | paste -sd,) --imit_w $IMIT_W"
  if [ ! -f $EP/$NAME.pt ]; then
    $PY -u flt_train.py --runs $RUNS --init $CUR --out $NAME --steps $STEPS --min_rows $MINROWS $IR > $L/train_$NAME.log 2>&1
  fi
  grep "^ZL\|^FLT" $L/train_$NAME.log | cut -c1-220
  tail -n 2 $L/train_$NAME.log | cut -c1-300
  [ -f $EP/$NAME.pt ] || fail training r$R $NAME
  echo TRAIN_DONE r$R $NAME $(date -u)
  gate $NAME --ref $O/gate/$CUR/gate.json || fail gate r$R $NAME
  grep "^GATE" $L/gate_$NAME.log | grep -v GATE_DECISION
  DL=$(grep "^GATE_DECISION" $L/gate_$NAME.log | tail -n 1); DEC=$(echo "$DL" | cut -d' ' -f2); WHY=$(echo "$DL" | cut -d' ' -f3-)
  if [ "$DEC" = ACCEPT ]; then
    echo "ACCEPT r$R $NAME: $WHY"; PREV2=$PREV1; PREV1=$NAME; CUR=$NAME
  elif [ "$DEC" = REJECT ]; then
    echo "REJECT r$R $NAME: $WHY; next round generates again from $CUR"
  else
    fail gate r$R no decision
  fi
  echo "$CUR $PREV1 $PREV2" > $O/state/acc
  echo "$DEC $NAME $(date -u)" > $O/state/r$R.done
  echo ROUND_END r$R accepted_now $CUR $(date -u)
done
echo FLT_FINAL accepted $CUR $(date -u)
echo ALL_DONE_FLT $(date -u)
