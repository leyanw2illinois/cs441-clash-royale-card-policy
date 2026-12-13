#!/bin/bash
# timing v2, stage 1: caches, classical baselines, own-only CV ablations (small transformer, old protocol)
cd $HOME/katacr-reproduction/event_policy
PY=$HOME/katacr-reproduction/envs/evt/bin/python
L=$HOME/katacr-reproduction/logs
if [ ! -f cache/hf_t.npz ]; then
  $PY -u tdata.py --own "data/raw/*.json" --hf $HOME/katacr-reproduction/data/hf_cochon/battles.jsonl.gz --out cache --keep-other 0.12 --procs 14 > $L/t_prep.log 2>&1
fi
$PY -u train_t.py base > $L/t_base.log 2>&1
S="--d 128 --layers 3 --heads 4 --drop 0.15 --lr 1e-3 --batch 256 --epochs 6"
$PY -u train_t.py cv --name t_cv_bin $S --binary > $L/t_cv_bin.log 2>&1
$PY -u train_t.py cv --name t_cv_bin_kin $S --binary --kin > $L/t_cv_bin_kin.log 2>&1
$PY -u train_t.py cv --name t_cv_surv $S > $L/t_cv_surv.log 2>&1
$PY -u train_t.py cv --name t_cv_surv_kin $S --kin > $L/t_cv_surv_kin.log 2>&1
echo STAGE1DONE > $L/t_stage1.done
