#!/bin/bash
../envs/evt/bin/python train_big.py pretrain --name bench_amp --steps 300 --eval-every 100 --amp > ../logs/bench_amp.log 2>&1
../envs/evt/bin/python train_big.py pretrain --name bench_fp32 --steps 300 --eval-every 100 > ../logs/bench_fp32.log 2>&1
echo BENCHDONE >> ../logs/bench_fp32.log
