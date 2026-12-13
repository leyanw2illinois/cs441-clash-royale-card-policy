#!/bin/bash
# ab_ pipeline (2026-12-07): hero abilities learned by the card policy.  NOT started automatically.
# Start:  cd ~/katacr-reproduction/sim/tuning && nohup bash ab_go.sh > out/ab/ab_go.log 2>&1 &
# Waits for ALL_DONE_BSD in out/bsd/bsd_go.log.  Marker: ALL_DONE_AB (also on failure, after a *_FAILED line).
# Checkpoints: event_policy/out/ab_w0 (warm start), ab_r0 (human pre-trained), ab_r0b (rate-calibrated), ab_r1..ab_r3.
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
WD=~/katacr-reproduction/event_policy/out
O=out/ab; L=$O/logs; G0=$O/gen; E=$O/eval; C=$O/cal
mkdir -p $L $G0 $E $C
fail() { echo "$1"; echo ALL_DONE_AB $(date); exit 1; }
until grep -q ALL_DONE_BSD out/bsd/bsd_go.log 2>/dev/null; do sleep 60; done
echo BSD_SEEN $(date)
grep -q TRAIN_FAILED out/bsd/bsd_go.log && echo "WARNING: BSD reported TRAIN_FAILED; using the newest board-state checkpoint that exists"
INIT=$(ls -t $WD/bsd_r*.pt $WD/bs_r*.pt $WD/bs_p*.pt 2>/dev/null | head -1)      # newest board-state checkpoint
LOCK=$(grep -o 'LOCK_CHOSEN [0-9.]*' out/bs/bs_go.log | tail -1 | cut -d' ' -f2); LOCK=$([ -n "$LOCK" ] && echo $LOCK || echo 1.0)
X="--lock $LOCK --opp_info perfect --threads 2"
echo INIT $INIT LOCK $LOCK

# 1. warm start (CPU) + 2. human pre-training (GPU, frozen BS part) + export of human ability rows for ab_train
[ -f $WD/ab_w0.pt ] || $PY ab_init.py --init $INIT --out $WD/ab_w0.pt --device cpu > $L/init.log 2>&1 || fail INIT_FAILED
[ -f $WD/ab_r0.pt ] || $PY -u ab_pretrain.py --init $WD/ab_w0.pt --out $WD/ab_r0.pt --steps 20000 --export $O/abl_human_sub.npz \
  > $L/pretrain.log 2>&1
grep -q saved $L/pretrain.log || [ -f $WD/ab_r0.pt ] || fail PRETRAIN_FAILED
tail -3 $L/pretrain.log | cut -c1-400
echo PRETRAIN_DONE $(date)

# 3. rate calibration: ability-logit offset whose fires per hero deployment is closest to the human rate
#    (ab_r0 abilities ON vs ab_r0 OFF, hero decks, 200 games per offset, seeds 300000-300999)
BI="-2,-1,0,1"; RUNS=""
i=0
for b in -2 -1 0 1; do
  $PY -u ab_run.py --name c$i --opp vs --card $WD/ab_r0.pt --card1 $WD/ab_r0.pt --abl on --abl1 off --abl_bias $b \
    --deck0 H --deck1 H --games 200 --seed0 300000 --envs 100 --outdir $C $X > $L/cal_$i.log 2>&1 &
  RUNS="$RUNS,$C/c$i""__vs"; i=$((i + 1))
done
wait
[ -f $WD/ab_r0b.pt ] || $PY ab_calib.py --ck $WD/ab_r0.pt --runs ${RUNS#,} --biases=$BI --out $WD/ab_r0b.pt > $L/calib.log 2>&1 \
  || fail CALIB_FAILED
grep CALIB $L/calib.log | cut -c1-600

# 4. three rounds of filtered self-imitation, the 10 BSD decks, abilities ON for every ab_ model seat
CUR=ab_r0b; PREV1=ab_r0b; PREV2=$(basename $INIT .pt)
for R in 1 2 3; do
  B=$((110000 + 10000 * (R - 1))); G=$G0/r$R
  S="--card $WD/$CUR.pt --abl on --mode sample --deck0 D --outdir $G $X"
  for i in 0 1; do $PY -u ab_run.py --name t$i --opp trainer --games 1200 --seed0 $((B + 1200 * i)) --envs 128 $S > $L/g_r$R.t$i.log 2>&1 & done
  for i in 0 1 2; do $PY -u ab_run.py --name p$i --opp pool --games 800 --seed0 $((B + 2500 + 800 * i)) --envs 200 $S > $L/g_r$R.p$i.log 2>&1 & done
  A1=off; case $PREV1 in ab_*) A1=on;; esac
  A2=off; case $PREV2 in ab_*) A2=on;; esac
  $PY -u ab_run.py --name sa --opp self --card1 $WD/$PREV1.pt --abl1 $A1 --deck1 D --games 1200 --seed0 $((B + 5000)) --envs 128 $S > $L/g_r$R.sa.log 2>&1 &
  $PY -u ab_run.py --name sb --opp self --card1 $WD/$PREV2.pt --abl1 $A2 --deck1 D --games 1200 --seed0 $((B + 6500)) --envs 128 $S > $L/g_r$R.sb.log 2>&1 &
  wait
  echo GEN_DONE r$R $(date)
  if [ $R = 1 ]; then      # warm-start check on real GPU-run rows (4,096)
    $PY ab_init.py --init $INIT --out $WD/ab_w0.pt --check_only --check $G/t0__trainer,$G/sa__self --device cuda > $L/warm_check.log 2>&1
    tail -1 $L/warm_check.log | cut -c1-600
  fi
  RUNS=$(ls -d $G/*__* | paste -sd,)
  $PY -u ab_train.py --runs $RUNS --init $WD/$CUR.pt --out $WD/ab_r$R.pt --steps 3000 > $L/train_ab_r$R.log 2>&1
  tail -2 $L/train_ab_r$R.log | cut -c1-400
  grep -q saved $L/train_ab_r$R.log || fail TRAIN_FAILED_r$R
  echo TRAIN_DONE r$R $(date)
  PREV2=$PREV1; PREV1=ab_r$R; CUR=ab_r$R
done

# 5. evaluation, old seeds only: per hero deck, ON vs the same checkpoint OFF, same deck, both seat orders, 250 seeds
#    per deck (decks 1-4: 51000 + 250 (k-1); decks 5-9: 58500 + 250 (k-5)), for ab_r0b (human prior) and ab_r3.
J=$E/jobs.txt; : > $J
HD=$($PY -c "import ab_run; print(' '.join(str(k) for k in ab_run.HERO_IDS))")
echo HERO_DECKS $HD
for CK in ab_r0b ab_r3; do
  for k in $HD; do
    q=$((k - 1)); if [ $q -lt 4 ]; then S0=$((51000 + 250 * q)); else S0=$((58500 + 250 * (q - 4))); fi
    for s in 0 1; do
      W=""; [ $s = 1 ] && W="--swap"
      echo "$PY -u ab_run.py --name m_${CK}_d$k.s$s --opp vs --card $WD/$CK.pt --card1 $WD/$CK.pt --abl on --abl1 off --deck0 $k --deck1 $k $W --games 250 --seed0 $S0 --envs 125 --outdir $E $X > $L/m_${CK}_d$k.s$s.log 2>&1" >> $J
    done
  done
done
xargs -P 8 -I CMD bash -c CMD < $J
echo EVAL_RUNS_DONE $(date)
$PY ab_report.py --dir $E --cks ab_r0b,ab_r3 > $L/report.log 2>&1
cat $E/ab_report.txt
{ echo; echo "## Results (ab_go.sh, $(date))"; echo; echo '```'; cat $E/ab_report.txt; echo '```';
  echo "Calibration: $(grep -o '"chosen_bias": [-0-9.]*' $O/ab_r0b_calib.json)  (out/ab/ab_r0b_calib.json); pre-training: out/ab/ab_r0_pretrain.json;"
  echo "warm-start check (GPU rows): out/ab/ab_w0_warmstart_check.json; training: out/ab/ab_r{1,2,3}_train.json"; } >> RESULTS_AB.md
echo ALL_DONE_AB $(date)
