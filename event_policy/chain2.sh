#!/bin/bash
PY=../envs/evt/bin/python
until [ -f out/pre_v2_zeroshot.json ]; do sleep 20; done
$PY train_big.py finetune --name ft_v2 --init out/pre_v2.pt --epochs 8 --lr 2e-4 --batch 256 > ../logs/ft_v2.log 2>&1
$PY train_big.py finetune --name ft_v2_mix --init out/pre_v2.pt --epochs 8 --lr 2e-4 --batch 256 --hf-hog-mix 0.25 > ../logs/ft_v2_mix.log 2>&1
$PY train_big.py finetune --name ft_v2_byplayer --init out/pre_v2.pt --epochs 8 --lr 2e-4 --batch 256 --by player > ../logs/ft_v2_byplayer.log 2>&1
$PY compare.py pre_v2_zeroshot main_cv ft_v2 main_cv ft_v2_mix main_cv ft_v2 pre_v2_zeroshot ft_v2_mix ft_v2 > ../logs/compare_v2.log 2>&1
echo CHAINDONE >> ../logs/compare_v2.log
