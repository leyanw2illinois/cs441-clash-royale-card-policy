#!/bin/bash
# coordinator 2026-12-06: self-imitation rounds 5 and 6 (same recipe), fresh generation seeds.
cd ~/katacr-reproduction/sim/tuning
bash si_round.sh r5 si_r4 si_r5 170000 270000 > out/si/si_round_r5.log 2>&1
bash si_round.sh r6 si_r5 si_r6 190000 290000 > out/si/si_round_r6.log 2>&1
echo CHAIN_R56_DONE $(date -u) > out/si/chain_r56.done
