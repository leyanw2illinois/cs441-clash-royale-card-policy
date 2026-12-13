#!/bin/bash
# usage: run_chain.sh "<arms>" [threads]   -- runs the trainer arms one after another (400 games, seeds 1000..1399)
cd ~/katacr-reproduction/sim/tuning
for arm in $1; do
  ~/katacr-reproduction/envs/evt/bin/python -u run_arm.py --arm $arm --games 400 --seed0 1000 --threads ${2:-5} > out/run_$arm.log 2>&1
done
echo CHAIN_DONE $1 >> out/chains.log
