#!/bin/bash
# coordinator 2026-12-06: self-imitation rounds 7-10 (same recipe), fresh generation seeds.
cd ~/katacr-reproduction/sim/tuning
bash si_round.sh r7 si_r6 si_r7 1010000 1210000 > out/si/si_round_r7.log 2>&1
bash si_round.sh r8 si_r7 si_r8 1030000 1230000 > out/si/si_round_r8.log 2>&1
bash si_round.sh r9 si_r8 si_r9 1050000 1250000 > out/si/si_round_r9.log 2>&1
bash si_round.sh r10 si_r9 si_r10 1070000 1270000 > out/si/si_round_r10.log 2>&1
echo CHAIN_R7_10_DONE $(date -u) > out/si/chain_r7_10.done
