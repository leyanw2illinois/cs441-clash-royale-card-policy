#!/bin/bash
# agent E 2026-12-07: wait for ALL_DONE_NOVISION, pick the lock, GPU smoke of bs_train, then bs_batch.sh.
# Lock rule (fixed before seeing the novision numbers): 0.5 only if si_r20 at lock 0.5 beats lock 1.0 on the paired crown
# difference with the 95 % interval above 0 on BOTH trainer and pool; otherwise 1.0.
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
until grep -q ALL_DONE_NOVISION out/novision/novision_jobs.log 2>/dev/null; do sleep 60; done
echo NOVISION_SEEN $(date)
$PY bs_analyze.py --dir out/novision --ref n_si_r20.L10p --arms n_si_r20.L05p
$PY bs_analyze.py --dir out/novision --ref n_pre_v3.L10p --arms n_pre_v3.L05p
LOCK=$($PY - <<'EOF'
import json
d = json.load(open("out/novision/paired_n_si_r20.L10p_n_si_r20.L05p.json"))
ok = all(d.get(o, {}).get("n_si_r20.L05p", {}).get("crown_diff", [0, -1, 0])[1] > 0 for o in ("trainer", "pool"))
print("0.5" if ok else "1.0")
EOF
)
echo LOCK_CHOSEN $LOCK
$PY -u bs_train.py --runs out/bs/smoke/smk_s__trainer,out/bs/smoke/smk_bself__self --init bs_r0 --out bs_smoke_gpu --steps 60 --batch 256 --eval_every 30 > out/bs/logs/smk_train_gpu.log 2>&1
if ! grep -q saved out/bs/logs/smk_train_gpu.log; then echo BLOCKED_GPU_SMOKE; tail -5 out/bs/logs/smk_train_gpu.log; echo ALL_DONE_BS; exit 1; fi
rm -f ~/katacr-reproduction/event_policy/out/bs_smoke_gpu.pt
echo GPU_SMOKE_OK
./bs_batch.sh $LOCK
