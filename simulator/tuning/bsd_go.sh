#!/bin/bash
# agent E 2026-12-07: multi-deck self-play stage, queued after ALL_DONE_BS.  Log out/bsd/bsd_go.log, marker ALL_DONE_BSD.
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
until grep -q ALL_DONE_BS out/bs/bs_go.log 2>/dev/null; do sleep 60; done
echo BS_SEEN $(date)
LOCK=$(grep -o 'LOCK_CHOSEN [0-9.]*' out/bs/bs_go.log | tail -1 | cut -d' ' -f2); LOCK=$([ -n "$LOCK" ] && echo $LOCK || echo 1.0)
# ---- pre-step (added 2026-12-07 after NOVISION): pre_v3 reference under the bs setting + bs_p0 warm start
EV=out/bs/eval; BL=out/bs/logs
for i in 0 1; do [ -f $EV/e_pre_v3t08.p$i""__trainer/meta.json ] || $PY -u bs_run.py --name e_pre_v3t08.p$i --opp trainer --card pre_v3 --tau 0.08 --games 500 --seed0 $((50000 + 500 * i)) --envs 128 --outdir $EV --lock $LOCK --opp_info perfect --threads 2 > $BL/e_pre_v3t08.t$i.log 2>&1 & done
for i in 0 1 2 3 4; do [ -f $EV/e_pre_v3t08.p$i""__pool/meta.json ] || $PY -u bs_run.py --name e_pre_v3t08.p$i --opp pool --card pre_v3 --tau 0.08 --games 200 --seed0 $((60000 + 200 * i)) --envs 200 --outdir $EV --lock $LOCK --opp_info perfect --threads 2 > $BL/e_pre_v3t08.p$i.log 2>&1 & done
wait
[ -f ~/katacr-reproduction/event_policy/out/bs_p0.pt ] || $PY bs_init.py --base pre_v3 --out bs_p0 --check out/bs/gen/r1/t0__trainer > $BL/warmstart_check_bs_p0.log 2>&1
tail -c 600 $BL/warmstart_check_bs_p0.log
BSARMS=$(ls -d $EV/e_bs_r*.p0__trainer 2>/dev/null | sed 's#.*/e_\(bs_r[0-9]*\)\.p0__trainer#e_\1#' | sort -u | paste -sd,)
$PY bs_analyze.py --dir $EV --ref e_si_r20 --arms e_pre_v3t08,$BSARMS
$PY bs_analyze.py --dir $EV --ref e_pre_v3t08 --arms e_si_r20,$BSARMS
# start rule: candidate = best of {bs rounds, bs_r0} by the sum rule vs si_r20 (bs_r0 = si_r20 exactly, eval e_si_r20);
# keep it only if its paired (trainer + pool) crown-diff sum vs pre_v3@0.08 has a 95 % upper bound >= 0 (interval not
# entirely below 0; normal combination of the two bootstrap intervals), else start from bs_p0.
START=$($PY - "$BSARMS" <<'EOF'
import json, math, sys
arms = [a for a in sys.argv[1].split(",") if a]
fs = lambda ref: "out/bs/eval/paired_" + "_".join([ref, "e_pre_v3t08"] + arms if ref == "e_si_r20" else [ref, "e_si_r20"] + arms)[:120] + ".json"
A = json.load(open(fs("e_si_r20")))
B = json.load(open(fs("e_pre_v3t08")))
cand, best = "e_si_r20", 0.0
for arm in arms:
  t, p = A["trainer"][arm]["crown_diff"], A["pool"][arm]["crown_diff"]
  s = t[0] + p[0]
  if s > best and (t[1] > 0 or p[1] > 0) and t[2] > 0 and p[2] > 0:
    cand, best = arm, s
t, p = B["trainer"][cand]["crown_diff"], B["pool"][cand]["crown_diff"]
se = math.sqrt(((t[2] - t[1]) / 3.92) ** 2 + ((p[2] - p[1]) / 3.92) ** 2)
s = t[0] + p[0]
lo, hi = s - 1.96 * se, s + 1.96 * se
start = ("bs_r0" if cand == "e_si_r20" else cand[2:]) if hi >= 0 else "bs_p0"
msg = (f"- BSD start decision: candidate {cand} (sum of paired crown diffs vs si_r20 {best:+.3f}); vs pre_v3@0.08: trainer "
       f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}], pool {p[0]:+.3f} [{p[1]:+.3f}, {p[2]:+.3f}], sum {s:+.3f} [{lo:+.3f}, {hi:+.3f}] "
       f"-> start = {start}  (rule: keep the candidate only if the upper bound >= 0, else bs_p0)\n")
open("RESULTS_BS.md", "a").write(msg)
sys.stderr.write(msg)
print(start)
EOF
)
echo START $START LOCK $LOCK
K=$(echo $START | sed 's/bs_r//'); if [ "$K" -ge 1 ] 2>/dev/null; then PREV2=bs_r$((K - 1)); [ $K = 1 ] && PREV2=si_r22; else PREV2=si_r22; fi
if [ $START = bs_p0 ]; then PREV2=$(ls ~/katacr-reproduction/event_policy/out/bs_r[1-9].pt 2>/dev/null | sort | tail -1 | xargs -r basename | sed 's/.pt$//'); [ -n "$PREV2" ] || PREV2=si_r22; fi
PREV1=$START; CUR=$START
G0=out/bsd/gen; E=out/bsd/eval; L=out/bsd/logs; mkdir -p $G0 $E $L
X="--lock $LOCK --opp_info perfect --threads 2"
for R in 1 2 3; do
  B=$((71000 + 9500 * (R - 1))); G=$G0/r$R
  S="--card $CUR --mode sample --deck0 D --outdir $G $X"
  for i in 0 1; do $PY -u bsd_run.py --name t$i --opp trainer --games 1200 --seed0 $((B + 1200 * i)) --envs 128 $S > $L/g_r$R.t$i.log 2>&1 & done
  for i in 0 1 2; do $PY -u bsd_run.py --name p$i --opp pool --games 800 --seed0 $((B + 2500 + 800 * i)) --envs 200 $S > $L/g_r$R.p$i.log 2>&1 & done
  $PY -u bsd_run.py --name sa --opp self --card1 $PREV1 --deck1 D --games 1200 --seed0 $((B + 5000)) --envs 128 $S > $L/g_r$R.sa.log 2>&1 &
  $PY -u bsd_run.py --name sb --opp self --card1 $PREV2 --deck1 D --games 1200 --seed0 $((B + 6500)) --envs 128 $S > $L/g_r$R.sb.log 2>&1 &
  wait
  echo GEN_DONE r$R $(date)
  RUNS=$(ls -d $G/*__* | paste -sd,)
  $PY -u bsd_train.py --runs $RUNS --init $CUR --out bsd_r$R --steps 3000 > $L/train_bsd_r$R.log 2>&1
  tail -2 $L/train_bsd_r$R.log | cut -c1-300
  grep -q saved $L/train_bsd_r$R.log || { echo TRAIN_FAILED r$R; echo ALL_DONE_BSD; exit 1; }
  echo TRAIN_DONE r$R $(date)
  PREV2=$PREV1; PREV1=bsd_r$R; CUR=bsd_r$R
done
FIN=$CUR
J=$E/jobs.txt; : > $J
ND=$($PY -c "import json; print(len(json.load(open('out/bsd/bsd_decks.json'))['decks']))")
DK=$(seq -s ' ' 0 $((ND - 1)))
echo DECKS $ND
for k in $DK; do
  for s in 0 1; do
    W=""; [ $s = 1 ] && W="--swap"
    echo "$PY -u bsd_run.py --name va_d$k.s$s --opp vs --card $FIN --card1 pre_v3 --deck0 $k --deck1 $k $W --games 200 --seed0 $((52000 + 200 * k)) --envs 100 --outdir $E $X > $L/va_d$k.s$s.log 2>&1" >> $J
  done
done
pi=0
for i in $DK; do for j in $DK; do
  if [ $i -lt $j ]; then
    for s in 0 1; do
      W=""; [ $s = 1 ] && W="--swap"
      echo "$PY -u bsd_run.py --name mx_$i\_$j.s$s --opp vs --card $FIN --card1 $FIN --deck0 $i --deck1 $j $W --games 100 --seed0 $((54000 + 100 * pi)) --envs 100 --outdir $E $X > $L/mx_$i\_$j.s$s.log 2>&1" >> $J
    done
    pi=$((pi + 1))
  fi
done; done
sed -i 's/\\_/_/g' $J
EV=out/bs/eval
for i in 0 1; do echo "$PY -u bs_run.py --name e_$FIN.p$i --opp trainer --card $FIN --tau 0.055 --games 500 --seed0 $((50000 + 500 * i)) --envs 128 --outdir $EV $X > $L/e_$FIN.t$i.log 2>&1" >> $J; done
for i in 0 1 2 3 4; do echo "$PY -u bs_run.py --name e_$FIN.p$i --opp pool --card $FIN --tau 0.055 --games 200 --seed0 $((60000 + 200 * i)) --envs 200 --outdir $EV $X > $L/e_$FIN.p$i.log 2>&1" >> $J; done
xargs -P 8 -I CMD bash -c CMD < $J
echo EVAL_RUNS_DONE $(date)
$PY bsd_report.py --dir $E --learner $FIN
ARMS=e_$FIN; [ "$START" != bs_r0 ] && ARMS=e_$START,e_$FIN
$PY bs_analyze.py --dir $EV --ref e_si_r20 --arms $ARMS
echo ALL_DONE_BSD $(date)
