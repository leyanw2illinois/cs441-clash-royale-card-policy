#!/bin/bash
cd $HOME/katacr-reproduction/event_policy
PY=$HOME/katacr-reproduction/envs/evt/bin/python
L=$HOME/katacr-reproduction/logs
S="--steps 12000 --hog-share 0.15 --amp --eval-every 1000"
$PY -u train_t.py pretrain --name t_pre_cum_kin $S --kin --cum > $L/t_pre_cum_kin.log 2>&1
$PY -u train_t.py cv --name t_ft_bin_kin --init-t out/t_pre_bin_kin.pt --train-decks all --epochs 2 --lr 1e-4 --batch 1024 --amp > $L/t_ft_bin_kin.log 2>&1
echo DONE > $L/t_stage4b.done
