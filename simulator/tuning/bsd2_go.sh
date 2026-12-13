#!/bin/bash
# bsd2 (2026-12-08): filtered self-imitation from bsd_r1 with the lost-game rule (bsd2_train.py) and a per-round gate
# (bsd2_gate.py).  bash bsd2_go.sh [full|smoke].  Full: log out/bsd2/bsd2_go.log; last line ALL_DONE_BSD2 (also on failure,
# after a FAILED line).  Generation exactly as bsd_go.sh (same jobs, counts, opponents, lock 1.0, perfect opponent info,
# abilities off); self-play against the last two ACCEPTED checkpoints (start: bsd_r1 and its parent bs_p0).
# Rounds R = 2..7 (6 at most, accepted or rejected); checkpoint bsd2_r<R>; a rejected round's checkpoint is not used and the
# next round generates again from the last accepted checkpoint on its own new seeds.
# Seeds (300000-399999 and 480000-489999 were both used by earlier scripts: ab_go.sh / si 300000-307999, dg_abtest.py
# 470000-489999 + games at 483000-483999; the games.jsonl scan and grep found 310000-399999 unused, so bsd2 uses 320000-399999):
#   generation round R: B = 320000 + 10000 (R-2); t0 B..+1199, t1 B+1200..+2399, p<i> B+2500+800i..+799 (i 0..2),
#                       sa B+5000..+6199, sb B+6500..+7699   (bsd_go.sh offsets)  -> 320000-377699 over R 2..7
#   gate (every candidate incl. bsd_r1): deck k seeds 380000+200k .. +99, seat 0 and seat 1 on the same seeds -> 380000-381899
#   smoke: generation B = 385000 (40 games per job), gate 395000+200k (10 games, decks 0,1)
#   final evaluation as bsd_go.sh: va 52000+200k (200+200 per deck), bs_run trainer 50000+500i, pool 60000+200i
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
MODE=$1; [ -z "$MODE" ] && MODE=full
fail() { echo "FAILED $*  $(date)"; echo ALL_DONE_BSD2; exit 1; }
if [ "$MODE" = smoke ]; then
  O=out/bsd2/smoke; NT=40; NP=40; NS=40; ET=40; EPL=40; STEPS=200; MINROWS=300; GDECKS=0,1; GG=10; GBASE=395000
  GENBASE=385000; RMAX=2; VAG=10; VADECKS="0 1"; BT=10; BP=10; BTE=10; BPE=10; VAE=10
else
  O=out/bsd2; NT=1200; NP=800; NS=1200; ET=128; EPL=200; STEPS=3000; MINROWS=2000; GDECKS=0,1,2,3,4,5,6,7,8,9; GG=100
  GBASE=380000; GENBASE=320000; RMAX=7; VAG=200; VADECKS="0 1 2 3 4 5 6 7 8 9"; BT=500; BP=200; BTE=128; BPE=200; VAE=100
fi
PAR=6
L=$O/logs; mkdir -p $O/gen $O/gate $O/eval $L
X="--lock 1.0 --opp_info perfect --threads 2"
echo BSD2_START mode $MODE $(date)
for c in bsd_r1 bs_p0 pre_v3; do [ -f ~/katacr-reproduction/event_policy/out/$c.pt ] || fail missing checkpoint $c; done
CUR=bsd_r1; PREV1=bsd_r1; PREV2=bs_p0

# ---- reference gate: bsd_r1
if [ ! -f $O/gate/bsd_r1/gate.json ]; then
  $PY -u bsd2_gate.py --cand bsd_r1 --dir $O/gate/bsd_r1 --decks $GDECKS --games $GG --seed_base $GBASE --par $PAR --reference \
    > $L/gate_bsd_r1.log 2>&1 || { tail -3 $L/gate_bsd_r1.log; fail reference gate bsd_r1; }
fi
grep "^GATE" $L/gate_bsd_r1.log
echo REF_GATE_DONE $(date)

for R in $(seq 2 $RMAX); do
  NAME=bsd2_r$R; [ "$MODE" = smoke ] && NAME=bsd2_smoke
  B=$((GENBASE + 10000 * (R - 2))); G=$O/gen/r$R
  echo ROUND r$R $NAME gen_from $CUR self_vs $PREV1,$PREV2 gen_seeds $B-$((B + 7699)) $(date)
  S="--card $CUR --mode sample --deck0 D --outdir $G $X"
  for i in 0 1; do $PY -u bsd_run.py --name t$i --opp trainer --games $NT --seed0 $((B + 1200 * i)) --envs $ET $S > $L/g_r$R.t$i.log 2>&1 & done
  for i in 0 1 2; do $PY -u bsd_run.py --name p$i --opp pool --games $NP --seed0 $((B + 2500 + 800 * i)) --envs $EPL $S > $L/g_r$R.p$i.log 2>&1 & done
  $PY -u bsd_run.py --name sa --opp self --card1 $PREV1 --deck1 D --games $NS --seed0 $((B + 5000)) --envs $ET $S > $L/g_r$R.sa.log 2>&1 &
  $PY -u bsd_run.py --name sb --opp self --card1 $PREV2 --deck1 D --games $NS --seed0 $((B + 6500)) --envs $ET $S > $L/g_r$R.sb.log 2>&1 &
  wait
  for r in t0__trainer t1__trainer p0__pool p1__pool p2__pool sa__self sb__self; do
    [ -f $G/$r/meta.json ] && [ -f $G/$r/bs_decisions.npz ] || fail generation r$R $r
  done
  echo GEN_DONE r$R $(date)
  RUNS=$(ls -d $G/*__* | paste -sd,)
  $PY -u bsd2_train.py --runs $RUNS --init $CUR --out $NAME --steps $STEPS --min_rows $MINROWS > $L/train_$NAME.log 2>&1
  grep "^ZL" $L/train_$NAME.log | cut -c1-220
  tail -2 $L/train_$NAME.log | cut -c1-300
  grep -q "^saved" $L/train_$NAME.log || fail training r$R $NAME
  echo TRAIN_DONE r$R $NAME $(date)
  $PY -u bsd2_gate.py --cand $NAME --dir $O/gate/$NAME --decks $GDECKS --games $GG --seed_base $GBASE --par $PAR \
    --ref $O/gate/$CUR/gate.json --base $O/gate/bsd_r1/gate.json > $L/gate_$NAME.log 2>&1 || { tail -3 $L/gate_$NAME.log; fail gate r$R $NAME; }
  grep "^GATE" $L/gate_$NAME.log | grep -v GATE_DECISION
  DL=$(grep "^GATE_DECISION" $L/gate_$NAME.log); DEC=$(echo "$DL" | cut -d' ' -f2); WHY=$(echo "$DL" | cut -d' ' -f3-)
  if [ "$DEC" = ACCEPT ]; then
    echo "ACCEPT r$R $NAME: $WHY"; PREV2=$PREV1; PREV1=$NAME; CUR=$NAME
  elif [ "$DEC" = REJECT ]; then
    echo "REJECT r$R $NAME: $WHY; next round generates again from $CUR"
  else
    fail gate r$R no decision
  fi
  echo ROUND_END r$R accepted_now $CUR $(date)
done

# ---- final evaluation of the last accepted checkpoint (no deck-vs-deck matrix)
FIN=$CUR; E=$O/eval
echo FINAL_EVAL $FIN $(date)
J=$E/jobs.txt; : > $J
for k in $VADECKS; do
  for s in 0 1; do
    W=""; [ $s = 1 ] && W="--swap"
    echo "$PY -u bsd_run.py --name va_d$k.s$s --opp vs --card $FIN --card1 pre_v3 --deck0 $k --deck1 $k $W --games $VAG --seed0 $((52000 + 200 * k)) --envs $VAE --outdir $E $X > $L/va_d$k.s$s.log 2>&1" >> $J
  done
done
for i in 0 1; do echo "$PY -u bs_run.py --name e_$FIN.p$i --opp trainer --card $FIN --tau 0.055 --games $BT --seed0 $((50000 + 500 * i)) --envs $BTE --outdir $E $X > $L/e_$FIN.t$i.log 2>&1" >> $J; done
for i in 0 1 2 3 4; do echo "$PY -u bs_run.py --name e_$FIN.p$i --opp pool --card $FIN --tau 0.055 --games $BP --seed0 $((60000 + 200 * i)) --envs $BPE --outdir $E $X > $L/e_$FIN.p$i.log 2>&1" >> $J; done
xargs -P $PAR -I CMD bash -c CMD < $J
NVA=$(ls -d $E/va_d*__vs 2>/dev/null | wc -l); NE=$(ls -d $E/e_$FIN.p*__* 2>/dev/null | wc -l)
echo EVAL_RUNS_DONE va_runs $NVA bs_runs $NE $(date)
$PY bsd_report.py --dir $E --learner $FIN || echo "WARN bsd_report failed (continuing)"
# reference arms for bs_analyze (symlinks to the existing out/bs/eval runs; nothing is copied or changed there)
for d in out/bs/eval/e_si_r20.p*__* out/bs/eval/e_pre_v3t08.p*__* out/bs/eval/e_bsd_r3.p*__*; do
  [ -e $E/$(basename $d) ] || ln -s $PWD/$d $E/$(basename $d)
done
ARMS=e_pre_v3t08,e_$FIN; [ "$FIN" != bsd_r3 ] && ARMS=e_pre_v3t08,e_bsd_r3,e_$FIN
$PY bs_analyze.py --dir $E --ref e_si_r20 --arms $ARMS || echo "WARN bs_analyze failed (continuing)"
[ "$NVA" = $((2 * $(echo $VADECKS | wc -w))) ] && [ "$NE" = 7 ] || fail final evaluation incomplete va $NVA bs $NE
echo BSD2_FINAL $FIN $(date)
echo ALL_DONE_BSD2 $(date)
