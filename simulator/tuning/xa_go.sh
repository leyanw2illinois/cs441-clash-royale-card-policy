#!/bin/bash
# xa (2026-12-09): better distillation of the xi search.  NEW file; nothing of xi / fli / flt is edited.
#   train (all from pre_v3, aggregated r1+r2+r3 play rows, half of each batch human rows):
#     xa_A1 hard 8 epochs | xa_A3 hard 24 epochs | xa_B1 soft T 0.2, 8 epochs | xa_B3 soft T 0.2, 24 epochs
#   screen each (flt_gate --reference: 40 games / deck x both seats mirror vs pre_v3 on the gate seeds 190000 + 200k + j,
#     96 FL General games on 236000-236095), paired vs xi_r1's own gate games (xa_report.py)
#   xa_C = the best of A/B (XA_PICK) + FirstLight (fli everlight) rows as an extra quarter of each batch; screen it
#   winner of all five (XA_PICK) -> full gate (100 / deck + 192 FL, the xi gate) -> copy to event_policy/out/xa_best.pt
# Parallelism from out/xa/par.txt: "SCREENS_AT_ONCE PROCS_PER_GATE" (default "1 4"), read at each stage.
# Resumable (every stage skips when its output exists).  Last log line ALL_DONE_XA (also after FAILED).
# Start / resume:  cd ~/katacr-reproduction/sim/tuning; nohup bash xa_go.sh >> out/xa/xa_go.log 2>&1 &
cd ~/katacr-reproduction/sim/tuning || exit 1
PY=$HOME/katacr-reproduction/envs/evt/bin/python
O=out/xa; L=$O/logs; CK=$O/ckpt; A=$O/args
EV=out/fli/full/data/everlight.npz
REF=out/xi/full/gate/xi_r1
BEST=$HOME/katacr-reproduction/event_policy/out/xa_best.pt
mkdir -p $L $CK $A $O/screen $O/gate
fail() { echo "FAILED $*  $(date -u)"; echo ALL_DONE_XA $(date -u); exit 1; }
par() { if [ -s $O/par.txt ]; then head -1 $O/par.txt; else echo "1 4"; fi; }
echo "XA_START $(date -u)"
[ -f $REF/gate.json ] || fail "no xi_r1 gate"

train() {   # train NAME ARGS...
  local n=$1; shift
  echo "$*" > $A/$n.txt
  if [ ! -f $CK/$n.pt ]; then
    nice $PY -u xa_train.py --out $n "$@" > $L/train_$n.log 2>&1 || fail "train $n ($(tail -n 2 $L/train_$n.log | cut -c1-200))"
  fi
  echo "TRAINED $n: $(grep '^XA train' $L/train_$n.log | cut -c1-160) | $(tail -n 2 $L/train_$n.log | head -1 | cut -c1-330)"
}
screens() {   # screens NAME...
  read SP PP < <(par)
  : > $L/jobs_screen.txt
  for n in "$@"; do
    echo "[ -f $O/screen/$n/gate.json ] || nice $PY -u flt_gate.py --cand $CK/$n.pt --dir $O/screen/$n --seed_lo 140000 --seed_hi 236191 --fl general --fl_seed0 236000 --fl_games 96 --chunk 48 --mirror_base 190000 --mirror_games 40 --decks 0,1,2,3,4,5,6,7,8,9 --par $PP --reference > $L/screen_$n.log 2>&1" >> $L/jobs_screen.txt
  done
  echo "SCREENS $* ($SP at once, $PP processes each) $(date -u)"
  xargs -P $SP -I CMD bash -c CMD < $L/jobs_screen.txt
  for n in "$@"; do [ -f $O/screen/$n/gate.json ] || fail "screen $n ($(tail -n 2 $L/screen_$n.log | cut -c1-200))"; done
}
runs() { local s="" n; for n in "$@"; do s=$s,$n=$O/screen/$n; done; echo $s | sed "s/^,//"; }

train xa_A1 --target hard --epochs 8
train xa_A3 --target hard --epochs 24
train xa_B1 --target soft --T 0.2 --epochs 8
train xa_B3 --target soft --T 0.2 --epochs 24
screens xa_A1 xa_A3 xa_B1 xa_B3
$PY xa_report.py --ref $REF --runs $(runs xa_A1 xa_A3 xa_B1 xa_B3) --pick xa_A1,xa_A3,xa_B1,xa_B3 --json $O/screen_ab.json > $L/report_ab.txt 2>&1 || fail "report ab"
cat $L/report_ab.txt
PAB=$(grep '^XA_PICK' $L/report_ab.txt | cut -d' ' -f2)
[ -n "$PAB" ] || fail "no A/B pick"
echo "BEST_AB $PAB $(date -u)"
train xa_C $(cat $A/$PAB.txt) --fl $EV --fl_share 0.25
screens xa_C
$PY xa_report.py --ref $REF --runs $(runs xa_A1 xa_A3 xa_B1 xa_B3 xa_C) --pick xa_A1,xa_A3,xa_B1,xa_B3,xa_C --json $O/screen_all.json > $L/report_all.txt 2>&1 || fail "report all"
cat $L/report_all.txt
W=$(grep '^XA_PICK' $L/report_all.txt | cut -d' ' -f2)
[ -n "$W" ] || fail "no winner"
echo "WINNER $W $(date -u)"
read SP PP < <(par)
if [ ! -f $O/gate/$W/gate.json ]; then
  nice $PY -u flt_gate.py --cand $CK/$W.pt --dir $O/gate/$W --seed_lo 140000 --seed_hi 236191 --fl general --fl_seed0 236000 \
    --fl_games 192 --chunk 64 --mirror_base 190000 --mirror_games 100 --decks 0,1,2,3,4,5,6,7,8,9 --par $((SP * PP)) --reference \
    > $L/gate_$W.log 2>&1 || fail "full gate $W ($(tail -n 2 $L/gate_$W.log | cut -c1-200))"
fi
$PY xa_report.py --ref $REF --runs $W"_full"=$O/gate/$W --json $O/gate_winner.json > $L/report_gate.txt 2>&1 || fail "report gate"
cat $L/report_gate.txt
if [ ! -e $BEST ]; then cp $CK/$W.pt $BEST && echo "COPIED $W -> $BEST"; else echo "xa_best.pt exists, not overwritten: $(ls -la $BEST)"; fi
echo "$W" > $O/winner.txt
echo ALL_DONE_XA $(date -u)
