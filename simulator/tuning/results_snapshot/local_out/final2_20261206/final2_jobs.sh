#!/bin/bash
# coordinator 2026-12-06 23:30 UTC: second fresh-seed test after rounds 7-10, then rounds 11-14.
# PRE-REGISTERED before any of these games ran:
#   candidate = si_r10 at tau 0.055 (rule: best trainer+pool crown-diff sum on the OLD seeds among r8/r9/r10:
#               r8 0.720+0.259, r9 0.795+0.291, r10 0.853+0.307)
#   reference = pre_v3 at tau 0.08; primary = paired crown difference per opponent, 95% bootstrap interval
#   also planned: si_r10@0.055 minus si_r6@0.055 (does continuing past round 6 help?)
#   opponents = trainer v3 (seed0 2000000), pool TUNE split (seed0 2100000); seeds never used before.
#   The held-out deck split is NOT used here (it was used once in out/final).
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
O=out/final2
mkdir -p $O/logs
J=$O/jobs.txt; : > $J
for opp in pool trainer; do
  if [ $opp = trainer ]; then S=2000000; E=128; else S=2100000; E=250; fi
  for a in pre_v3:080 si_r6:055 si_r10:055 si_r10:080; do
    ck=${a%%:*}; t=${a##*:}
    echo "$PY -u ck_run_cfg.py --card $ck --name y_$ck.t$t --opp $opp --seed0 $S --envs $E --tau 0.$t --shield none --lock 4.0 --r_troop 0.6 --games 1000 --split tune --trainer v3 --threads 2 --outdir $O > $O/logs/y_$ck.t$t.$opp.log 2>&1" >> $J
  done
done
xargs -P 8 -I CMD bash -c CMD < $J
C=y_pre_v3.t080,y_si_r6.t055,y_si_r10.t055,y_si_r10.t080
$PY analyze_p3.py --tag FINAL2 --cfgs $C --ref y_pre_v3.t080,y_si_r6.t055 --outdir $O
echo ALL_DONE_FINAL2 $(date -u)
bash si_round.sh r11 si_r10 si_r11 1110000 1310000 > out/si/si_round_r11.log 2>&1
bash si_round.sh r12 si_r11 si_r12 1130000 1330000 > out/si/si_round_r12.log 2>&1
bash si_round.sh r13 si_r12 si_r13 1150000 1350000 > out/si/si_round_r13.log 2>&1
bash si_round.sh r14 si_r13 si_r14 1170000 1370000 > out/si/si_round_r14.log 2>&1
echo CHAIN_R11_14_DONE $(date -u) > out/si/chain_r11_14.done
