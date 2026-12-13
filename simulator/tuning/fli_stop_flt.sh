#!/bin/bash
# fli (2026-12-09, coordinator decision 06:5x UTC): end the flt FULL batch after round 3.  Waits for "ROUND_END r3" in
# out/flt/full/flt_go.log (round 3 is not interrupted), then stops flt_go.sh's process group at once (round 4 has at most
# just started its first jobs; its partial dirs under out/flt/full/gen/r4 are incomplete by construction: no done
# markers), writes state/r4..r6.done so a later resume of flt does not run them, and appends
# "STOPPED_AFTER_R3 by coordinator decision" + "ALL_DONE_FLT" to the log (waiters key on ALL_DONE_FLT).
cd ~/katacr-reproduction/sim/tuning
O=out/flt/full; LOG=$O/flt_go.log
PID=""
for p in /proc/[0-9]*; do
  c=$(tr '\0' ' ' < $p/cmdline 2>/dev/null)
  case "$c" in "bash flt_go.sh full"*) PID=${p#/proc/};; esac
done
[ -n "$PID" ] || { echo "no flt_go.sh full process $(date -u)"; exit 1; }
PG=$(awk '{print $5}' /proc/$PID/stat)
echo "watching flt_go.sh pid $PID pgid $PG $(date -u)"
until grep -q "^ROUND_END r3 " $LOG; do sleep 0.2; done
kill -TERM -- -$PG
echo "sent TERM to pgid $PG $(date -u)"
sleep 5
kill -KILL -- -$PG 2>/dev/null && echo "sent KILL to pgid $PG"
for R in 4 5 6; do [ -f $O/state/r$R.done ] || echo "STOPPED_AFTER_R3 not run $(date -u)" > $O/state/r$R.done; done
echo "STOPPED_AFTER_R3 by coordinator decision" >> $LOG
echo "ALL_DONE_FLT $(date -u)" >> $LOG
echo "flt stopped $(date -u)"
