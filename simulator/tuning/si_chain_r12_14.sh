#!/bin/bash
# coordinator 2026-12-07 04:20 UTC: rounds 12-14 restarted (the first attempt died at 00:34 UTC when the Jupyter server was restarted; r12 had produced nothing).
cd ~/katacr-reproduction/sim/tuning
rm -rf out/si/gen_r12
bash si_round.sh r12 si_r11 si_r12 1130000 1330000 > out/si/si_round_r12.log 2>&1
bash si_round.sh r13 si_r12 si_r13 1150000 1350000 > out/si/si_round_r13.log 2>&1
bash si_round.sh r14 si_r13 si_r14 1170000 1370000 > out/si/si_round_r14.log 2>&1
echo CHAIN_R12_14_DONE $(date -u) > out/si/chain_r12_14.done
