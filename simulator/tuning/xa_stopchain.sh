#!/bin/bash
# xa (2026-12-09): stop the xi chain cleanly after round 3 IF r3 is REJECTED (coordinator's instruction); leave it if ACCEPTED.
# Polls out/xi/full/gate/xi_r3/decision.json (written by xi_decide before the chain writes state/r3.done).
# REJECT: writes state/r4.done and state/r5.done ("SKIPPED ...") at once, so the running xi_go.sh skips r4 / r5 and ends
# with its summary and ALL_DONE_XI; a restart of xi_go.sh also skips them.  If r4 generation had already started
# (race), it kills exactly that xi_go.sh process tree, then reruns xi_go.sh once to write the summary.
cd ~/katacr-reproduction/sim/tuning || exit 1
O=out/xi/full
D=$O/gate/xi_r3/decision.json
while [ ! -f $D ]; do sleep 0.2; done
DEC=$(python3 -c "import json; print(json.load(open('$D'))['decision'])" 2>/dev/null)
while [ -z "$DEC" ]; do sleep 0.2; DEC=$(python3 -c "import json; print(json.load(open('$D'))['decision'])" 2>/dev/null); done
if [ "$DEC" != REJECT ]; then echo "XA_STOPCHAIN r3 $DEC: chain left running $(date -u)"; exit 0; fi
for R in 4 5; do [ -f $O/state/r$R.done ] || echo "SKIPPED stopped by xa after r3 REJECT $(date -u)" > $O/state/r$R.done; done
echo "XA_STOPCHAIN r3 REJECT: wrote state/r4.done, r5.done $(date -u)"
sleep 20
if grep -q "^ROUND r4 xi_r4 gen_from" $O/xi_go.log; then
  P=$(ps -eo pid,args | awk '$2=="bash" && $3=="xi_go.sh" && $4=="full" {print $1}')
  kids() { local c; for c in $(ps -o pid= --ppid $1); do kids $c; echo $c; done; }
  for p in $P; do K="$(kids $p) $p"; echo "XA_STOPCHAIN r4 had started: killing $K"; kill $K; done
  sleep 5
  nohup bash xi_go.sh full >> $O/xi_go.log 2>&1
fi
echo "XA_STOPCHAIN done $(date -u)"
