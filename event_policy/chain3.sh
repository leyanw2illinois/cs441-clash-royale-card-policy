#!/bin/bash
PY=../envs/evt/bin/python
until grep -q CHAINDONE ../logs/compare_v2.log 2>/dev/null; do sleep 15; done
$PY train_big.py pretrain --name pre_v3 --steps 8000 --eval-every 1000 --hog-share 0.1 --amp > ../logs/pre_v3.log 2>&1
$PY train_big.py finetune --name ft_v3 --init out/pre_v3.pt --epochs 8 --lr 2e-4 --batch 256 > ../logs/ft_v3.log 2>&1
$PY compare.py pre_v3_zeroshot pre_v2_zeroshot ft_v3 ft_v2 ft_v3 main_cv > ../logs/compare_v3.log 2>&1
echo CHAINDONE >> ../logs/compare_v3.log
