#!/bin/bash
# agent B round 2. Marker ALL_DONE_B2 after fl2_win + fl2_c32 + summaries; fl2_b32 runs afterwards (marker B32_DONE).
cd ~/katacr-reproduction/event_policy
PY=../envs/evt/bin/python
L=../logs
echo "start $(date)"
$PY fl2_prep.py --out cache/fl2_hf.npz --procs 5 > $L/fl2_prep.log 2>&1; tail -n 2 $L/fl2_prep.log
$PY fl2_won_hf.py > $L/fl2_won_hf.log 2>&1; tail -n 2 $L/fl2_won_hf.log
run() { n=$1; shift; echo "run $n $(date)"; $PY fl2_train.py --name $n --amp --val hf.npz,fl2_hf.npz "$@" > $L/$n.log 2>&1; tail -n 2 $L/$n.log | cut -c1-300; }
run fl2_win --train hf.npz,fl2_hf.npz --won-only --steps 16000
run fl2_c32 --train hf.npz,fl2_hf.npz --d 384 --layers 6 --steps 32000 --eval-every 2000
$PY fl_summ.py fl_b16,fl_c,fl2_win,fl2_c32 > $L/fl2_summ.log 2>&1
$PY compare.py fl2_win_zeroshot fl_b16_zeroshot fl2_c32_zeroshot fl_b16_zeroshot fl2_c32_zeroshot fl_c_zeroshot > $L/fl2_compare.log 2>&1
$PY fl2_split.py pre_v3_zeroshot,fl_b16_zeroshot,fl2_win_zeroshot,fl2_c32_zeroshot x fl2_win_zeroshot:fl_b16_zeroshot > $L/fl2_split.log 2>&1
$PY fl2_ho.py pre_v3,fl_a,fl_b16,fl_c,fl2_win,fl2_c32 > $L/fl2_ho.log 2>&1
echo "core end $(date)"
echo ALL_DONE_B2
run fl2_b32 --train hf.npz,fl2_hf.npz --steps 32000 --eval-every 2000
$PY fl_summ.py fl2_b32 >> $L/fl2_summ.log 2>&1
$PY compare.py fl2_c32_zeroshot fl2_b32_zeroshot fl2_b32_zeroshot fl_b16_zeroshot >> $L/fl2_compare.log 2>&1
echo "end $(date)"
echo B32_DONE
