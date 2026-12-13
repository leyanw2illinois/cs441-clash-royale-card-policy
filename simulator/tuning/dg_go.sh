#!/bin/bash
# dg (2026-12-10): DAgger against FirstLight General, rounds 1..3, ONE resumable queue (re-run the same command).
#   setsid nohup bash dg_go.sh >> out/dg/dg_go.log 2>&1 < /dev/null &
# Round N: GEN  student N-1 (round 1: out/dg/r1_student.env) plays FL General, shadow FL on our seat (dg_exec DG_SEATS=0),
#               600 games, our deck Hog 2.6 (6/12) or 2,3,4,6,7,9 (1/12 each), FL Hog 2.6, seeds 25N000-25N599 (r1 252000)
#          PREP dg_prep.py -> out/dg/data/rN_{card,time}.npz (shadow labels on our states)
#          TRAIN card from pre_v3 (fli_train via dg_train.py), timing from t_pre_bin_kin_init (flc_train_t via dg_train.py)
#               on FL own-play rows (fli general+everlight / flc t_*) + ALL shadow rows r1..rN; shadow = 50 % of the
#               non-human part, human share 0.25 -> event_policy/out/dg_rN_card.pt, dg_rN_time.pt
#          DEV  tau in {0.035,0.055,0.08,0.12,0.18}, 40 games each, seeds 466200-466239 -> highest dev mean G
#          GATE FL gate 192 games (236000-236191) + 10-deck mirror vs pre_v3 100/deck (base 190000): paired with xi_r1's gate;
#               shadow eval 100 games seeds 465000-465099 (= Step 0b seeds) -> closed-loop disagreement
#          the gate of round N runs in the background while round N+1 generates.
cd $HOME/katacr-reproduction/sim/tuning
PY=$HOME/katacr-reproduction/envs/evt/bin/python
EP=$HOME/katacr-reproduction/event_policy/out
O=out/dg; L=$O/logs; mkdir -p $O/data $L
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
NR=${DG_ROUNDS:-3}
FLA="--fl general --fl_adapter fl_seat2:FLSeat2 --fl_fix mult,pend,events,cards,phase --mode greedy --threads 1"
cpus() { local e=$(pgrep -fc "ft_exhibition.py"); local p=$(( ${1:-12} - e )); [ $p -lt 3 ] && p=3; echo $p; }
echo "DG_GO_START $(date -u)"

gate_round() {  # N CARD TIME TAU PAR   (gate + shadow eval + summary)
  local N=$1 C=$2 T=$3 TAU=$4 P=$5 G=$O/r$1/gate
  mkdir -p $G
  if [ ! -f $G/mirror/gate.json ] || [ $(ls $G/fl/*__fl/flt_done.json 2>/dev/null | wc -l) != 4 ]; then
    DG_TIMING=$T DG_TAU=$TAU $PY -u dg_exec.py flt_gate.py --cand $EP/$C.pt --dir $G --seed_lo 190000 --seed_hi 239999 \
      --mirror_base 190000 --fl general --fl_seed0 236000 --fl_games 192 --chunk 48 --mirror_games 100 \
      --decks 0,1,2,3,4,5,6,7,8,9 --par $P --reference >> $L/gate_r$N.log 2>&1
  fi
  local J=$O/r$N/shadow_jobs.txt; : > $J
  for c in 0 1; do
    local dd=$O/r$N/shadow/se_c$c"__fl"
    echo "[ -f $dd/flt_done.json ] || { rm -rf $dd; DG_SEATS=0 DG_TIMING=$T DG_TAU=$TAU $PY -u dg_exec.py flt_run.py --name se_c$c --card $EP/$C.pt $FLA --deck0 0 --games 50 --seed0 $((465000 + 50 * c)) --seed_lo 465000 --seed_hi 469999 --envs 50 --outdir $O/r$N/shadow > $L/se_r$N"_c$c.log" 2>&1; }" >> $J
  done
  xargs -d '\n' -P 2 -I CMD bash -c CMD < $J
  $PY dg_analyze.py "$O/r$N/shadow/se_c*__fl" --name dg_r$N --json $O/r$N/shadow.json > $O/r$N/shadow.txt 2>&1
  local CB=""; local PR=""
  for k in $(seq 1 $N); do
    [ -f $O/r$k/gate/mirror/gate.json ] || continue
    CB="$CB --combo dg_r$k=$O/r$k/gate/fl/gfl*__fl@$O/r$k/gate/mirror"; PR="$PR --pair dg_r$k:xi_r1"
  done
  $PY flc_summary.py --combo "xi_r1=out/xi/full/gate/xi_r1/fl/gfl*__fl@out/xi/full/gate/xi_r1/mirror" $CB $PR > $O/r$N/summary.txt 2>&1
  $PY flc_diff.py "xi_r1=out/xi/full/gate/xi_r1/fl/gfl*__fl" "dg_r$N=$O/r$N/gate/fl/gfl*__fl" --fl_from "$O/r$N/gate/fl/gfl*__fl" >> $O/r$N/summary.txt 2>&1
  echo "DG_GATE_DONE r$N $(date -u)"
  grep "^PAIR dg_r$N" $O/r$N/summary.txt | cut -c1-200
  grep "^| all" $O/r$N/shadow.txt
}

GPID=""
for N in $(seq 1 $NR); do
  if [ $N = 1 ]; then
    [ -f $O/r1_student.env ] || { echo "missing $O/r1_student.env"; exit 1; }
    source $O/r1_student.env     # SCARD STIME STAU
  else
    SCARD=dg_r$((N-1))_card; STIME=dg_r$((N-1))_time; STAU=$(python3 -c "import json; print(json.load(open('$O/r$((N-1))/pick.json'))['tau'])")
  fi
  echo "DG_ROUND $N student card $SCARD timing ${STIME:-original} tau ${STAU:-original} $(date -u)"
  # ---- GEN
  R=$O/r$N/gen; mkdir -p $R; J=$O/r$N/gen_jobs.txt; : > $J
  S0=$((252000 + 1000 * (N - 1)))
  for c in $(seq 0 11); do
    dd=$R/g_c$c"__fl"
    echo "[ -f $dd/flt_done.json ] || { rm -rf $dd; DG_SEATS=0 DG_TIMING=$STIME DG_TAU=$STAU nice -n 5 $PY -u dg_exec.py flt_run.py --name g_c$c --card $EP/$SCARD.pt $FLA --deck0 0,0,0,0,0,0,2,3,4,6,7,9 --games 50 --seed0 $((S0 + 50 * c)) --seed_lo 252000 --seed_hi 269999 --envs 50 --outdir $R > $L/gen_r$N"_c$c.log" 2>&1; }" >> $J
  done
  P=$(cpus 12); [ -n "$GPID" ] && P=$(( P - 6 )); [ $P -lt 3 ] && P=3
  echo "DG_GEN r$N par $P $(date -u)"
  xargs -d '\n' -P $P -I CMD bash -c CMD < $J
  n=$(ls $R/*/flt_done.json 2>/dev/null | wc -l); echo "DG_GEN_DONE r$N chunks $n/12 $(date -u)"
  [ $n = 12 ] || { echo "DG_FAILED gen r$N"; exit 1; }
  # ---- PREP
  if [ ! -f $O/data/r$N"_time.npz" ]; then
    $PY dg_prep.py --runs "$R/g_c*__fl" --card_out $O/data/r$N"_card.npz" --time_out $O/data/r$N"_time.npz" --round $N > $L/prep_r$N.log 2>&1 \
      || { echo "DG_FAILED prep r$N"; exit 1; }
  fi
  tail -n 1 $L/prep_r$N.log | cut -c1-400
  # ---- TRAIN (card and timing in parallel on the GPU)
  CD=out/fli/full/data/general.npz,out/fli/full/data/everlight.npz
  TD=out/flc/data/t_gr1.npz,out/flc/data/t_gr2.npz,out/flc/data/t_gr3.npz,out/flc/data/t_gv.npz,out/flc/data/t_ev.npz
  for k in $(seq 1 $N); do CD=$CD,$O/data/r$k"_card.npz"; TD=$TD,$O/data/r$k"_time.npz"; done
  T1=""; T2=""
  if [ ! -f $EP/dg_r$N"_card.pt" ]; then $PY -u dg_train.py card --data $CD --out dg_r$N"_card" --human_share 0.25 --steps 3000 > $L/train_card_r$N.log 2>&1 & T1=$!; fi
  if [ ! -f $EP/dg_r$N"_time.pt" ]; then $PY -u dg_train.py time --fl $TD --out dg_r$N"_time" --share 0.75 --steps 3000 > $L/train_time_r$N.log 2>&1 & T2=$!; fi
  [ -n "$T1" ] && wait $T1; [ -n "$T2" ] && wait $T2
  [ -f $EP/dg_r$N"_card.pt" ] && [ -f $EP/dg_r$N"_time.pt" ] || { echo "DG_FAILED train r$N"; exit 1; }
  echo "DG_TRAIN_DONE r$N $(date -u)"
  grep "^{.step.: 3000" $L/train_card_r$N.log | cut -c1-600
  grep "^{.step.: 3000" $L/train_time_r$N.log | cut -c1-600
  # ---- DEV tau
  D=$O/r$N/dev; mkdir -p $D; J=$O/r$N/dev_jobs.txt; : > $J
  for tau in 0.035 0.055 0.08 0.12 0.18; do
    nm=tau$(echo $tau | tr . p); dd=$D/$nm"__fl"
    echo "[ -f $dd/flt_done.json ] || { rm -rf $dd; DG_TIMING=dg_r$N""_time DG_TAU=$tau $PY -u dg_exec.py flt_run.py --name $nm --card $EP/dg_r$N""_card.pt $FLA --deck0 0 --games 40 --seed0 466200 --seed_lo 465000 --seed_hi 469999 --envs 40 --outdir $D > $L/dev_r$N""_$nm.log 2>&1; }" >> $J
  done
  P=$(cpus 12); [ -n "$GPID" ] && P=$(( P - 6 )); [ $P -lt 3 ] && P=3; [ $P -gt 5 ] && P=5
  xargs -d '\n' -P $P -I CMD bash -c CMD < $J
  $PY dg_pick.py $D $O/r$N/pick.json > $O/r$N/dev.txt 2>&1; cat $O/r$N/dev.txt
  TAU=$(python3 -c "import json; print(json.load(open('$O/r$N/pick.json'))['tau'])") || { echo "DG_FAILED dev r$N"; exit 1; }
  echo "DG_DEV_DONE r$N tau $TAU $(date -u)"
  # ---- GATE (background, overlaps with the next round's generation)
  [ -n "$GPID" ] && wait $GPID
  if [ $N -lt $NR ]; then
    gate_round $N dg_r$N"_card" dg_r$N"_time" $TAU 5 > $L/gate_round_r$N.out 2>&1 &
    GPID=$!
  else
    gate_round $N dg_r$N"_card" dg_r$N"_time" $TAU $(cpus 12) > $L/gate_round_r$N.out 2>&1
    GPID=""
  fi
done
[ -n "$GPID" ] && wait $GPID
for N in $(seq 1 $NR); do echo "=== r$N"; cat $L/gate_round_r$N.out 2>/dev/null | tail -n 4; done
echo "ALL_DONE_DG $(date -u)"
