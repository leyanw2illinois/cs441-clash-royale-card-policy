#!/bin/bash
# coordinator 2026-12-06: two more self-imitation rounds after r2 (same recipe), fresh generation seeds.
cd ~/katacr-reproduction/sim/tuning
bash si_round.sh r3 si_r2 si_r3 130000 230000 > out/si/si_round_r3.log 2>&1
bash si_round.sh r4 si_r3 si_r4 150000 250000 > out/si/si_round_r4.log 2>&1
echo CHAIN_R34_DONE $(date -u) > out/si/chain_r34.done
