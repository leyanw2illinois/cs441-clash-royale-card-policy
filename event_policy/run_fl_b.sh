#!/bin/bash
# agent B: FirstLight cache + pretraining runs + paired comparisons vs pre_v3. Marker: ALL_DONE_B
cd ~/katacr-reproduction/event_policy
PY=../envs/evt/bin/python
L=../logs
echo "start $(date)"
$PY fl_prep.py --out cache/fl_hf.npz --procs 5 > $L/fl_prep.log 2>&1; tail -n 2 $L/fl_prep.log
run() { n=$1; shift; echo "run $n $(date)"; $PY fl_train.py --name $n --amp "$@" > $L/$n.log 2>&1; tail -n 2 $L/$n.log | cut -c1-300; }
run fl_a   --train fl_hf.npz
run fl_b   --train hf.npz,fl_hf.npz
run fl_b16 --train hf.npz,fl_hf.npz --steps 16000
run fl_d   --train hf.npz,fl_hf.npz --keep-var
run fl_c   --train hf.npz,fl_hf.npz --d 384 --layers 6
for n in fl_a fl_b fl_b16 fl_d fl_c; do
  [ -f out/"$n"_zeroshot.npz ] && $PY compare.py "$n"_zeroshot pre_v3_zeroshot
done > $L/fl_compare.log 2>&1
$PY compare.py fl_b16_zeroshot fl_b_zeroshot fl_d_zeroshot fl_b_zeroshot fl_c_zeroshot fl_b_zeroshot fl_b_zeroshot fl_a_zeroshot >> $L/fl_compare.log 2>&1
echo "end $(date)"
echo ALL_DONE_B
