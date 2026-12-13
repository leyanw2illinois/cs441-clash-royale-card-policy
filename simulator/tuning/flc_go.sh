#!/bin/bash
# flc (2026-12-10) Part 2 A/B: FirstLight clone INCLUDING timing.  One resumable queue, at most 6 processes.
#  A  timing rows from fli's FL games (flc_prep_t.py = tdata.py's human timing format): General = FL General's seat in
#     flt r1-r3 generation + fli gv runs (about 4200 games), Everlight = both seats of fli's Everlight-vs-Everlight games
#     (1200); fine-tune t_pre_bin_kin_init (flc_train_t.py) with FL share 0.5 (flc_t_s05) and 1.0 (flc_t_s10).
#  B  dev pick (flc_dev_pick.py, BEFORE any gate game): card xi_r1 vs FL General, 48 games, seeds 466000-466047, timing
#     s05 / s10 x tau {0.055 0.08 0.12 0.18 0.25} (+ original timing @0.055 as a dev reference); max dev mean G wins.
#     gate (flc_exec.py flt_gate.py --reference; learner timing / tau from pick.json, mirror opponent pre_v3 unchanged):
#     xi_r1 and fli_ge on the FL gate seeds 236000-236191 and on the SAME mirror seeds as their existing gates
#     (xi_r1: base 190000, fli_ge: base 278000; 100 seeds per deck, both seats = 200 games per deck), paired with
#     the existing original-timing gate games.  Table: flc_summary.py -> out/flc/summary_ab.txt.  Last line ALL_DONE_FLC_AB.
#   cd ~/katacr-reproduction/sim/tuning; setsid nohup bash flc_go.sh >> out/flc/flc_go.log 2>&1 < /dev/null &
cd ~/katacr-reproduction/sim/tuning || exit 1
O=out/flc; L=$O/logs; mkdir -p $L $O/data $O/dev $O/gate
PY=$HOME/katacr-reproduction/envs/evt/bin/python
EP=$HOME/katacr-reproduction/event_policy/out
PAR=6
echo FLC_START $(date -u)
# ---- A: prep
J=$O/prep_jobs.txt; : > $J
for s in "gr1:--general 'out/flt/full/gen/r1/fl*__fl'" "gr2:--general 'out/flt/full/gen/r2/fl*__fl'" "gr3:--general 'out/flt/full/gen/r3/fl*__fl'" \
         "gv:--general 'out/fli/full/gen/gv_*__fl'" "ev:--everlight 'out/fli/full/gen/ev_*__fli'"; do
  n=${s%%:*}; arg=${s#*:}
  echo "[ -f $O/data/t_$n.npz ] || { $PY -u flc_prep_t.py $arg --out $O/data/t_$n.tmp.npz > $L/prep_$n.log 2>&1 && mv $O/data/t_$n.tmp.stats.json $O/data/t_$n.stats.json && mv $O/data/t_$n.tmp.npz $O/data/t_$n.npz; }" >> $J
done
xargs -d '\n' -P $PAR -I CMD bash -c CMD < $J
for n in gr1 gr2 gr3 gv ev; do [ -f $O/data/t_$n.npz ] || { echo "FAILED prep $n"; echo ALL_DONE_FLC_AB $(date -u); exit 1; }; echo "prep $n $(cat $O/data/t_$n.stats.json | tr -d ' \n')"; done
DATA=$(ls $O/data/t_*.npz | grep -v tmp | paste -sd,)
# ---- A: train (two in parallel on the GPU)
for s in s05:0.5 s10:1.0; do
  n=flc_t_${s%%:*}
  [ -f $EP/$n.pt ] || $PY -u flc_train_t.py --fl $DATA --out $n --share ${s#*:} --steps 3000 > $L/train_$n.log 2>&1 &
done
wait
for n in flc_t_s05 flc_t_s10; do
  [ -f $EP/$n.pt ] || { echo "FAILED train $n"; echo ALL_DONE_FLC_AB $(date -u); exit 1; }
  grep "^FLC_T data" $L/train_$n.log | cut -c1-250; grep '^{"step": 0,' $L/train_$n.log; tail -n 2 $L/train_$n.log | head -n 1
done
echo FLC_A_DONE $(date -u)
# ---- B: dev pick
J=$O/dev_jobs.txt; : > $J
dj() {  # dj NAME TIMING TAU
  local dd=$O/dev/$1"__fl"
  echo "[ -f $dd/flt_done.json ] || { rm -rf $dd; FLC_TIMING=$2 FLC_TAU=$3 $PY -u flc_exec.py flt_run.py --name $1 --card xi_r1 --fl general --fl_adapter fl_seat2:FLSeat2 --fl_fix mult,pend,events,cards,phase --deck0 0 --mode greedy --games 48 --seed0 466000 --seed_lo 465000 --seed_hi 469999 --envs 48 --threads 1 --outdir $O/dev > $L/dev_$1.log 2>&1; }" >> $J
}
dj orig_tau0p055 "" ""
for t in s05 s10; do for tau in 0.055 0.08 0.12 0.18 0.25; do dj flc_t_$t"_tau"$(echo $tau | tr . p) flc_t_$t $tau; done; done
xargs -d '\n' -P $PAR -I CMD bash -c CMD < $J
$PY flc_dev_pick.py $O/dev | tee $O/dev_table.txt
TIM=$(python3 -c "import json; print(json.load(open('$O/pick.json'))['timing'])")
TAU=$(python3 -c "import json; print(json.load(open('$O/pick.json'))['tau'])")
echo FLC_DEV_DONE timing $TIM tau $TAU $(date -u)
# ---- B: gate
for c in xi_r1 fli_ge; do
  G=$O/gate/$c"_flct"
  [ $c = xi_r1 ] && X="--seed_lo 190000 --seed_hi 239999 --mirror_base 190000"
  [ $c = fli_ge ] && X="--seed_lo 236000 --seed_hi 279999 --mirror_base 278000"
  if [ ! -f $G/mirror/gate.json ] || [ $(ls $G/fl/*__fl/flt_done.json 2>/dev/null | wc -l) != 4 ]; then
    FLC_TIMING=$TIM FLC_TAU=$TAU $PY -u flc_exec.py flt_gate.py --cand $EP/$c.pt --dir $G $X --fl general --fl_seed0 236000 \
      --fl_games 192 --chunk 48 --mirror_games 100 --decks 0,1,2,3,4,5,6,7,8,9 --par $PAR --reference >> $L/gate_$c.log 2>&1
  fi
  grep "^GATE" $L/gate_$c.log | tail -n 2 | cut -c1-250
done
echo FLC_GATE_DONE $(date -u)
$PY flc_summary.py \
  --combo "xi_r1 + original timing @0.055=out/xi/full/gate/xi_r1/fl/gfl*__fl@out/xi/full/gate/xi_r1/mirror" \
  --combo "xi_r1 + $TIM @$TAU=$O/gate/xi_r1_flct/fl/gfl*__fl@$O/gate/xi_r1_flct/mirror" \
  --combo "fli_ge + original timing @0.055=out/fli/full/eval/fli_ge/fl/gfl*__fl@out/fli/full/eval/fli_ge/mirror" \
  --combo "fli_ge + $TIM @$TAU=$O/gate/fli_ge_flct/fl/gfl*__fl@$O/gate/fli_ge_flct/mirror" \
  --combo "pre_v3 (flt reference gate)=out/flt/full/gate/bs_p0/fl/gfl*__fl" \
  --pair "xi_r1 + $TIM @$TAU:xi_r1 + original timing @0.055" --pair "fli_ge + $TIM @$TAU:fli_ge + original timing @0.055" \
  > $O/summary_ab.txt 2>&1
cat $O/summary_ab.txt
echo ALL_DONE_FLC_AB $(date -u)
