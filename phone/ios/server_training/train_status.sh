#!/bin/bash
# One-screen status of the GPU queue: training step / ETA, last logged losses, held-out evals.
# Live view:  cd ~/katacr-reproduction && watch -n 10 setup/train_status.sh      (Ctrl+C to quit)
# Other runs: setup/train_status.sh ft8_opp ft8_ctrl
cd "$HOME/katacr-reproduction" || exit 1
PY=$PWD/envs/policy/bin/python
RUNS="${*:-ft9_poe ft9_ctrl}"
echo "$(date -u '+%m-%d %H:%M:%S UTC')  (Chicago $(TZ=America/Chicago date '+%H:%M'))"
echo "[queue]"
tail -n 3 logs/queue_ft9.log 2>/dev/null | sed -E 's#(/home/[^ ]*/)?KataCR/logs/StARformer_3L_v0.8_fasthog_##g; s#_cnn_blocks[^ ]*##g' | cut -c1-70
for name in $RUNS; do
  log=logs/train_$name.log
  [ -f "$log" ] || continue
  echo "[$name]"
  bar=$(tail -c 3000 "$log" | tr '\r' '\n' | grep -E '[0-9]+/[0-9]+ \[' | tail -n 1 | sed -E 's/\|[^|]*\|/ /; s/^ +//')
  [ -n "$bar" ] && echo "  progress $bar"
  d=$(ls -td KataCR/logs/StARformer_3L_v0.8_fasthog_${name}_* 2>/dev/null | head -1)
  [ -n "$d" ] && [ -f "$d/progress.jsonl" ] && $PY - "$d/progress.jsonl" <<'EOF'
import json, sys
rows = []
for line in open(sys.argv[1]):
  try:
    r = json.loads(line)
  except ValueError:
    continue
  if "loss" in r and "step" in r:
    rows.append(r)
if rows:
  r = rows[-1]
  print(f"  logged   stage {r['epoch']}  step {r['step']}/{r['of']}  {r['steps_per_s']:.2f} it/s")
  print(f"  loss     select {r['loss_select']:.3f}  pos {r['loss_pos']:.3f}  delay {r['loss_delay']:.3f}")
  print(f"  train acc select {r['acc_select_use']:.3f}  pos {r['acc_pos']:.3f}")
EOF
  for e in 1 2; do
    f=logs/eval_${name}_e$e.json
    if [ -f "$f" ]; then
      $PY - "$f" "$e" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
m = list(d["models"].values())[0]["metrics"]["s3/fast_hog"]
print(f"  eval e{sys.argv[2]}  card {m['card_match']:.3f} w1 {m['cell_within1']:.3f} card+w1 {m['card_and_within1']:.3f}"
      f" fw {m['false_wait']:.3f} pre8 {m['premature_bound8']:.3f}")
EOF
    elif pgrep -f "eval_heldout.py.*${name}_e$e=" > /dev/null; then
      echo "  eval e$e  running $(tail -c 300 logs/eval_${name}_e$e.log 2>/dev/null | tr '\r' '\n' | grep -v '^$' | tail -n 1 | sed -E 's/\|[^|]*\|/ /' | cut -c1-50)"
    fi
  done
done
echo "[reference ft2a_e2, same held-out eval]"
echo "  eval     card 0.441 w1 0.159 card+w1 0.091 fw 0.350 pre8 0.311"
echo "w1 = cell within 1 tile; fw = waits when the pro plays;"
echo "pre8 = plays early when the pro waits (all at live cadence)"
