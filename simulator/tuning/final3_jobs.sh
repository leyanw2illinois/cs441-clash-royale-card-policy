#!/bin/bash
# coordinator 2026-12-07 06:50 UTC: third fresh-seed test after rounds 11-14, then rounds 15-18.
# PRE-REGISTERED before any of these games ran:
#   candidate = si_r14 at tau 0.055 (rule: best trainer+pool crown-diff sum on the OLD seeds among r12/r13/r14:
#               r12 0.831+0.330, r13 0.927+0.348, r14 0.978+0.337)
#   reference = pre_v3 at tau 0.08; primary = paired crown difference per opponent, 95% bootstrap interval
#   also planned: si_r14@0.055 minus si_r10@0.055 (does continuing past round 10 help?)
#   opponents = trainer v3 (seed0 3000000), pool TUNE split (seed0 3100000); seeds never used before.
#   The held-out deck split is NOT used here (it was used once in out/final).
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
O=out/final3
mkdir -p $O/logs
J=$O/jobs.txt; : > $J
for opp in pool trainer; do
  if [ $opp = trainer ]; then S=3000000; E=128; else S=3100000; E=250; fi
  for a in pre_v3:080 si_r10:055 si_r14:055 si_r14:080; do
    ck=${a%%:*}; t=${a##*:}
    echo "$PY -u ck_run_cfg.py --card $ck --name y_$ck.t$t --opp $opp --seed0 $S --envs $E --tau 0.$t --shield none --lock 4.0 --r_troop 0.6 --games 1000 --split tune --trainer v3 --threads 2 --outdir $O > $O/logs/y_$ck.t$t.$opp.log 2>&1" >> $J
  done
done
xargs -P 8 -I CMD bash -c CMD < $J
C=y_pre_v3.t080,y_si_r10.t055,y_si_r14.t055,y_si_r14.t080
$PY analyze_p3.py --tag FINAL3 --cfgs $C --ref y_pre_v3.t080,y_si_r10.t055 --outdir $O
echo ALL_DONE_FINAL3 $(date -u)
bash si_round.sh r15 si_r14 si_r15 1500000 1700000 > out/si/si_round_r15.log 2>&1
bash si_round.sh r16 si_r15 si_r16 1520000 1720000 > out/si/si_round_r16.log 2>&1
bash si_round.sh r17 si_r16 si_r17 1540000 1740000 > out/si/si_round_r17.log 2>&1
bash si_round.sh r18 si_r17 si_r18 1560000 1760000 > out/si/si_round_r18.log 2>&1
echo CHAIN_R15_18_DONE $(date -u) > out/si/chain_r15_18.done
