#!/bin/bash
# fli (2026-12-09): learn from FirstLight's own moves.  Teacher plays -> rows in the human-replay training format ->
# fine-tune pre_v3's card / placement model with a human-replay leash (fli_train.py) -> candidates fli_* evaluated vs FL
# General (flt gate seeds), vs Everlight, and the 10-deck mirror vs pre_v3 (fli_eval.py) -> one table (fli_summary.py).
# Last log line ALL_DONE_FLI (also after FAILED).
#   bash fli_go.sh [smoke|full]          resume = the same command (config frozen in OUT/config.env; finished stages skipped)
# Teacher data (teacher 0 = General, 1 = Everlight):
#   Everlight: Everlight-vs-Everlight games in crforge, both seats recorded (fli_run.py --mode flfl, batched; decks EV_DECKS),
#     rows by fli_prep.py (exact card cycle from crforge's hand / next card at tick 0, true elixir minus reserved).
#   General: FL General's seat against our learner (FL General against ITSELF is degenerate in our adapter: in the dev games
#     both seats wait at full elixir, ~6 plays/min and ~128 elixir leaked per game), rows by fli_prep_flt.py (= data.py's
#     human rule): Hog 2.6 from flt's own generation runs (FLT_RUNS, read only) + new flt_run.py games on GV_DECKS (FL General
#     and the learner pre_v3 both on deck k, learner in sample mode as in flt's generation).
# Parameters (environment variables, read on the FIRST start and frozen in OUT/config.env):
#   EV_DECKS, NGE0 (Everlight games on deck 0), NGED (on each other EV deck), GV_DECKS, NGV (General games per GV deck),
#   CHUNK (games per job), FLT_RUNS (glob), STEPS (fine-tune steps), HSHARE (human-replay share of a batch), PAR (processes),
#   CANDS (name:teacher, teacher -1 = both), FLG (FL-General eval games), EVG (Everlight eval games), GG (mirror games/deck)
# Stages and markers: gen   OUT/gen/ev_d<k>_c<i>__fli/fli_done.json, OUT/gen/gv_d<k>_c<i>__fl/flt_done.json (unfinished dirs
#                           are deleted and rerun)
#                     prep  OUT/data/everlight.npz, general.npz (+ .stats.json; written as .tmp, then moved)
#                     train event_policy/out/<cand>.pt (fli_train.py refuses to overwrite; torch.save is its last step)
#                     eval  OUT/eval/<cand>/eval.json (fli_eval.py; its sub-runs have their own done markers)
# Seeds.  full: 240000-279999 ONLY (asserted here and in every tool), except the FL-General evaluation, which reuses flt's
#   gate seeds 236000-236191 on purpose (paired with flt's reference gate bs_p0).  gen General deck k: 240000 + 1000 k ..
#   (<= 1000 games); Everlight deck 0: 250000 .. (<= 2000 games), deck k > 0: 251000 + 1000 k .. (<= 1000) -> 240000-260999
#   (Everlight plays no card on decks 2 and 3 in our adapter, so the default is deck 0 only); Everlight eval 276000 .. +EVG-1; mirror
#   deck k 278000 + 200 k .. +GG-1 (both seats) -> 278000-279899.
#   smoke: 465000-469999 only: gen 467200 + 300 t + 30 k; Everlight eval 467900..; mirror 469000 + 200 k; FL-General eval
#   469500.. (smoke does not touch the flt gate seeds).
MODE=${1:-smoke}
cd ~/katacr-reproduction/sim/tuning || exit 1
O=out/fli/$MODE; L=$O/logs; mkdir -p $L $O/gen $O/data $O/eval
EP=$HOME/katacr-reproduction/event_policy/out
PY=$HOME/katacr-reproduction/envs/evt/bin/python
fail() { echo "FAILED $*  $(date -u)"; echo ALL_DONE_FLI $(date -u); exit 1; }
if [ -f $O/config.env ]; then
  source $O/config.env; echo "FLI_RESUME mode $MODE $(date -u)"
else
  if [ $MODE = smoke ]; then
    D_EV_DECKS=0; D_NGE0=4; D_NGED=2; D_GV_DECKS=2; D_NGV=2; D_CHUNK=4; D_STEPS=60; D_HSHARE=0.5; D_PAR=3
    D_FLT_RUNS="out/flt/full/gen/r1/fl00[01]__fl"
    D_CANDS=fli_smoke_g:0,fli_smoke_e:1,fli_smoke_ge:-1; D_FLG=4; D_EVG=4; D_GG=2; D_MDECKS=0,1
    D_LO=465000; D_HI=469999; D_GEN0=467200; D_TSTEP=300; D_DSTEP=30; D_EV0=467900; D_MB=469000; D_FL0=469500; D_FLLO=469500; D_FLHI=469599
  elif [ $MODE = full ]; then
    D_EV_DECKS=0; D_NGE0=1500; D_NGED=300; D_GV_DECKS=2,3,4,6,7,9; D_NGV=150; D_CHUNK=50; D_STEPS=3000; D_HSHARE=0.5; D_PAR=6
    D_FLT_RUNS="out/flt/full/gen/r*/fl*__fl"
    D_CANDS=fli_g:0,fli_e:1,fli_ge:-1; D_FLG=192; D_EVG=64; D_GG=100; D_MDECKS=0,1,2,3,4,5,6,7,8,9
    D_LO=240000; D_HI=279999; D_GEN0=240000; D_TSTEP=10000; D_DSTEP=1000; D_EV0=276000; D_MB=278000; D_FL0=236000; D_FLLO=236000; D_FLHI=236191
  else
    echo "usage: bash fli_go.sh smoke|full"; exit 1
  fi
  cat > $O/config.env <<EOF
MODE=$MODE
EV_DECKS=${EV_DECKS:-$D_EV_DECKS}
NGE0=${NGE0:-$D_NGE0}
NGED=${NGED:-$D_NGED}
GV_DECKS=${GV_DECKS-$D_GV_DECKS}
NGV=${NGV:-$D_NGV}
CHUNK=${CHUNK:-$D_CHUNK}
FLT_RUNS="${FLT_RUNS:-$D_FLT_RUNS}"
STEPS=${STEPS:-$D_STEPS}
HSHARE=${HSHARE:-$D_HSHARE}
PAR=${PAR:-$D_PAR}
CANDS=${CANDS:-$D_CANDS}
FLG=${FLG:-$D_FLG}
EVG=${EVG:-$D_EVG}
GG=${GG:-$D_GG}
MDECKS=${MDECKS:-$D_MDECKS}
LO=$D_LO
HI=$D_HI
GEN0=$D_GEN0
TSTEP=$D_TSTEP
DSTEP=$D_DSTEP
EV0=$D_EV0
MB=$D_MB
FL0=$D_FL0
FLLO=$D_FLLO
FLHI=$D_FLHI
EOF
  source $O/config.env; echo "FLI_START mode $MODE $(date -u)"
fi
cat $O/config.env | paste -sd' '
[ "$MODE" = full ] && { [ $LO = 240000 ] && [ $HI = 279999 ] || fail full mode seeds must be 240000-279999; }
NGMAX=$DSTEP; [ $MODE = full ] && NGMAX=$((2 * DSTEP))
[ $NGE0 -le $NGMAX ] && [ $NGED -le $DSTEP ] && [ $NGV -le $DSTEP ] || fail games per deck exceed the seed block
for c in pre_v3; do [ -f $EP/$c.pt ] || fail missing checkpoint $c; done

# ---------------------------------------------------------------- gen
J=$O/gen/jobs.txt; : > $J; NJ=0; NE=0; NV=0
addjob() {   # addjob <kind ev|gv> <deck> <games> <first seed>
  local k=$2 NG=$3 B=$4 c0 n nm dd
  [ $B -ge $LO ] && [ $((B + NG - 1)) -le $HI ] || fail gen seeds $B-$((B + NG - 1)) outside $LO-$HI
  for c0 in $(seq 0 $CHUNK $((NG - 1))); do
    n=$((NG - c0)); [ $n -gt $CHUNK ] && n=$CHUNK
    nm=$1"_d"$k"_c"$((c0 / CHUNK))
    if [ $1 = ev ]; then
      dd=$O/gen/$nm"__fli"
      echo "[ -f $dd/fli_done.json ] || { rm -rf $dd; $PY -u fli_run.py --name $nm --mode flfl --teacher everlight --deck $k --games $n --seed0 $((B + c0)) --seed_lo $LO --seed_hi $HI --envs $n --threads 1 --outdir $O/gen > $L/gen_$nm.log 2>&1; }" >> $J
      NE=$((NE + n))
    else
      dd=$O/gen/$nm"__fl"
      echo "[ -f $dd/flt_done.json ] || { rm -rf $dd; $PY -u flt_run.py --name $nm --card pre_v3 --fl general --fl_adapter fl_seat2:FLSeat2 --fl_fix mult,pend,events,cards,phase --deck0 $k --fl_deck $k --mode sample --games $n --seed0 $((B + c0)) --seed_lo $LO --seed_hi $HI --envs $n --threads 1 --outdir $O/gen > $L/gen_$nm.log 2>&1; }" >> $J
      NV=$((NV + n))
    fi
    NJ=$((NJ + 1))
  done
}
for k in $(echo $EV_DECKS | tr , ' '); do
  NG=$NGED; [ $k = 0 ] && NG=$NGE0
  B=$((GEN0 + TSTEP + DSTEP * k)); [ $k != 0 ] && [ $MODE = full ] && B=$((GEN0 + TSTEP + DSTEP * (k + 1)))
  addjob ev $k $NG $B
done
for k in $(echo $GV_DECKS | tr , ' '); do
  [ $k = 0 ] && fail "GV_DECKS must not contain 0 (Hog 2.6 General rows come from flt)"
  addjob gv $k $NGV $((GEN0 + DSTEP * k))
done
echo GEN planned: $NE Everlight-vs-Everlight games "(decks $EV_DECKS)" + $NV FL-General-vs-pre_v3 games "(decks $GV_DECKS)" in $NJ jobs of up to $CHUNK, $PAR in parallel $(date -u)
(grep "fli_run.py" $J; grep "flt_run.py" $J) > $J.ord
xargs -P $PAR -I CMD bash -c CMD < $J.ord
ND=$(( $(ls $O/gen/ev_*__fli/fli_done.json 2>/dev/null | wc -l) + $(ls $O/gen/gv_*__fl/flt_done.json 2>/dev/null | wc -l) ))
[ $ND = $NJ ] || fail generation: $ND of $NJ jobs done
echo GEN_DONE $(date -u)

# ---------------------------------------------------------------- prep
prep() {   # prep <data name> <script> <comma list of run dirs>
  if [ ! -f $O/data/$1.npz ]; then
    $PY -u $2 --runs $3 --out $O/data/$1.tmp.npz > $L/prep_$1.log 2>&1 || fail prep $1
    mv $O/data/$1.tmp.stats.json $O/data/$1.stats.json && mv $O/data/$1.tmp.npz $O/data/$1.npz
  fi
  grep FLI_PREP $L/prep_$1.log | cut -c1-700
}
prep everlight fli_prep.py $(ls -d $O/gen/ev_*__fli | paste -sd,)
FR_DIRS=$( (ls -d $FLT_RUNS 2>/dev/null; ls -d $O/gen/gv_*__fl 2>/dev/null) | paste -sd,)
[ -n "$FR_DIRS" ] || fail no General runs
prep general fli_prep_flt.py $FR_DIRS
echo PREP_DONE $(date -u)

# ---------------------------------------------------------------- train
DATA=$O/data/general.npz,$O/data/everlight.npz
for cs in $(echo $CANDS | tr , ' '); do
  C=${cs%%:*}; TT=${cs##*:}
  if [ ! -f $EP/$C.pt ]; then
    $PY -u fli_train.py --data $DATA --out $C --teacher $TT --steps $STEPS --human_share $HSHARE \
      --eval_every $(( STEPS / 6 > 0 ? STEPS / 6 : 1 )) > $L/train_$C.log 2>&1
  fi
  grep "^FLI data" $L/train_$C.log | cut -c1-300
  tail -n 2 $L/train_$C.log | cut -c1-400
  [ -f $EP/$C.pt ] || fail training $C
  echo TRAIN_DONE $C $(date -u)
done

# ---------------------------------------------------------------- eval
EVX="--seed_lo $LO --seed_hi $HI --ev_seed0 $EV0 --ev_games $EVG --mirror_base $MB --mirror_games $GG --decks $MDECKS \
  --fl_seed0 $FL0 --fl_games $FLG --fl_lo $FLLO --fl_hi $FLHI --par $PAR"
[ $MODE = smoke ] && EVX="$EVX --fl_chunk 4 --ev_chunk 4"
ALLC=pre_v3
for cs in $(echo $CANDS | tr , ' '); do ALLC=$ALLC,${cs%%:*}; done
for C in $(echo $ALLC | tr , ' '); do
  SK=""; [ $C = pre_v3 ] && SK="--skip mirror"
  if [ ! -f $O/eval/$C/eval.json ]; then
    echo EVAL_START $C $(date -u)
    $PY -u fli_eval.py --cand $C --dir $O/eval/$C $EVX $SK > $L/eval_$C.log 2>&1 || fail eval $C
  fi
  grep "^EVAL " $L/eval_$C.log
done
echo EVAL_DONE $(date -u)

# ---------------------------------------------------------------- summary
FR=""; [ $MODE = full ] && FR="--fl_ref out/flt/full/gate/bs_p0/gate.json"
$PY fli_summary.py --evals $O/eval --cands $ALLC $FR | tee $O/summary.md
for T in general everlight; do
  echo "mapping $T: $(python3 -c "import json; s=json.load(open('$O/data/$T.stats.json')); print({k: s.get(k, 0) for k in ('games', 'plays', 'fl_plays', 'rows', 'mapped_share_of_executed_plays', 'mapped_share_after_first4', 'drop_cycle_mismatch', 'drop_after_mismatch', 'drop_next_unknown', 'plays_with_pending_slot', 'check_crforge_hand_disagree', 'check_next_disagree', 'rows_first4_own_plays', 'rows_with_unk_card', 'fl_requests', 'crforge_refused', 'adapter_late_drop', 'fl_errors', 'runs_skipped_unfinished')})")"
done
echo FLI_FINAL $(date -u)
echo ALL_DONE_FLI $(date -u)
