#!/bin/bash
# step 4: detector-noise robustness - caches, robust card + timing models, evaluation under clean / detector / none
cd $HOME/katacr-reproduction/event_policy
PY=$HOME/katacr-reproduction/envs/evt/bin/python
L=$HOME/katacr-reproduction/logs
if [ ! -f cache/hf_t_n.npz ]; then
  $PY -u noisy.py prep --own "data/raw/*.json" --hf $HOME/katacr-reproduction/data/hf_cochon/battles.jsonl.gz --out cache > $L/n_prep.log 2>&1
fi
$PY -u eval_noise.py --card out/pre_v3.pt --timing out/t_pre_bin_kin_init.pt --name frozen > $L/n_eval_frozen.log 2>&1
$PY -u train_big.py pretrain --name pre_v3n --steps 8000 --hog-share 0.1 --amp --noisy-mix 0.5 --eval-every 2000 > $L/n_pre_v3n.log 2>&1
$PY -u train_t.py pretrain --name t_pre_n --steps 12000 --hog-share 0.15 --amp --binary --kin --init out/pre_v3n.pt --noisy-mix 0.5 --eval-every 1000 > $L/n_t_pre_n.log 2>&1
$PY -u eval_noise.py --card out/pre_v3n.pt --timing out/t_pre_n.pt --name robust > $L/n_eval_robust.log 2>&1
for c in clean det none; do
  $PY -u compare.py noise_robust_${c}_card noise_frozen_${c}_card >> $L/n_cmp.log 2>&1
  $PY -u compare_t.py --boot 200 noise_robust_${c}_time noise_frozen_${c}_time >> $L/n_cmp.log 2>&1
done
echo DONE > $L/n_stage.done
