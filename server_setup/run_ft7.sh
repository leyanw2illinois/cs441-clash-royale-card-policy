#!/usr/bin/env bash
# ft7_hog: top-player Hog 2.6 only (no Golem AI, no user games). Warm start ft2a e2.
# Usage: setup/run_ft7.sh [NAME] [EPOCHS]
set -u
cd "$HOME/katacr-reproduction"
P=$PWD/envs/policy/bin/python
NAME=${1:-ft7_hog}; EPOCHS=${2:-2}
INIT=$(ls -td KataCR/logs/StARformer_3L_v0.8_fasthog_ft2a_delayall_* | head -1)
log() { echo "$(date -u +%H:%M:%S) $*"; }
wait_ckpt() {
  local d
  while true; do
    d=$(ls -td KataCR/logs/StARformer_3L_v0.8_fasthog_$1_* 2>/dev/null | head -1)
    if [ -n "$d" ] && [ -d "$d/ckpt/$(printf %03d "$2")/variables" ] && \
       grep -q "\"epoch_done\", \"epoch\": $2," "$d/progress.jsonl" 2>/dev/null; then echo "$d"; return; fi
    sleep 60
  done
}
log "start $NAME init $INIT"
XLA_PYTHON_CLIENT_ALLOCATOR=platform $P setup/memory_guard_v2.py --margin-gb 3 --report "logs/guard_$NAME.json" -- \
  $P setup/train_v2.py --name "StARformer_3L_v0.8_fasthog_$NAME" --model base \
  --replay-dataset "$HOME/katacr-reproduction/data/splits/train/fast_hog_2.6" --total-epochs "$EPOCHS" --batch-size 8 --nominal-batch-size 128 \
  --n-step 50 --pred-card-idx --random-interval 4 --num-workers 6 --cnn-mode cnn_blocks --max-steps-per-epoch 6000 \
  --learning-rate 1e-4 --delay-loss-all --mask-empty-target --n-cards-min 11 --init-from "$PWD/$INIT/ckpt" --init-epoch 2 \
  > "logs/train_$NAME.log" 2>&1 < /dev/null &
for e in $(seq 1 "$EPOCHS"); do
  d=$(wait_ckpt "$NAME" $e); log "$NAME e$e ready $d"
  while pgrep -f "setup/eval_heldout.py" > /dev/null; do sleep 15; done
  setup/eval_queue.sh "${NAME}_e$e=$PWD/$d/ckpt:$e" data/compact_val_n50 "logs/eval_${NAME}_e$e"
done
wait
log "done"
