#!/bin/bash
# coordinator 2026-12-07: EXPLORATORY (not pre-registered). How strong are the existing checkpoints in the simulator
# when the phone/vision limits are removed?  phone-like = lock 4.0 s + noisy opponent info (r_troop 0.6);
# novision = perfect opponent info with lock 1.0 s or 0.5 s.  Fresh seeds 6000000 (trainer) / 6100000 (pool tune).
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
O=out/novision
mkdir -p $O/logs
J=$O/jobs.txt; : > $J
for opp in pool trainer; do
  if [ $opp = trainer ]; then S=6000000; E=128; else S=6100000; E=250; fi
  for a in pre_v3:080 si_r20:055; do
    ck=${a%%:*}; t=${a##*:}
    for m in "L40n:--lock 4.0 --r_troop 0.6 --opp_info noisy" "L10p:--lock 1.0 --opp_info perfect" "L05p:--lock 0.5 --opp_info perfect"; do
      tag=${m%%:*}; fl=${m#*:}
      echo "$PY -u ck_run_cfg.py --card $ck --name n_$ck.$tag --opp $opp --seed0 $S --envs $E --tau 0.$t --shield none $fl --games 1000 --split tune --trainer v3 --threads 2 --outdir $O > $O/logs/n_$ck.$tag.$opp.log 2>&1" >> $J
    done
  done
done
xargs -P 8 -I CMD bash -c CMD < $J
C=n_pre_v3.L40n,n_pre_v3.L10p,n_pre_v3.L05p,n_si_r20.L40n,n_si_r20.L10p,n_si_r20.L05p
$PY analyze_p3.py --tag NOVISION --cfgs $C --ref n_pre_v3.L40n,n_si_r20.L40n --outdir $O
echo ALL_DONE_NOVISION $(date -u)
