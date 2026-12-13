#!/usr/bin/env bash
# Final candidate: best init + top-player train split + ALL 8 user games (30% of samples)
# + empty-card targets dropped + delay on every frame; 2 stages; evaluates each stage when saved.
# Usage: setup/night_final.sh INIT_RUN_NAME INIT_EPOCH MODEL [NAME] [EPOCHS] [USER_SHARE]
#   e.g. setup/night_final.sh ft4_condpos 1 condpos   |   setup/night_final.sh ft2a_delayall 2 base
set -u
cd "$HOME/katacr-reproduction"
P=$PWD/envs/policy/bin/python
INIT_RUN=$1; INIT_EPOCH=$2; MODEL=$3; NAME=${4:-ft5_final}; EPOCHS=${5:-1}; SHARE=${6:-0.3}
INIT=$(ls -td KataCR/logs/StARformer_3L_v0.8_fasthog_${INIT_RUN}_* | head -1)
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
log "final $NAME: init $INIT epoch $INIT_EPOCH model $MODEL epochs $EPOCHS user_share $SHARE"
XLA_PYTHON_CLIENT_ALLOCATOR=platform $P setup/memory_guard_v2.py --margin-gb 3 --report "logs/guard_$NAME.json" -- \
  $P setup/train_v2.py --name "StARformer_3L_v0.8_fasthog_$NAME" --model "$MODEL" \
  --replay-dataset "$HOME/katacr-reproduction/data/splits/train" --total-epochs "$EPOCHS" --batch-size 8 --nominal-batch-size 128 \
  --n-step 50 --pred-card-idx --random-interval 4 --num-workers 6 --cnn-mode cnn_blocks --max-steps-per-epoch 6000 \
  --learning-rate 1e-4 --delay-loss-all --mask-empty-target --init-from "$PWD/$INIT/ckpt" --init-epoch "$INIT_EPOCH" \
  --extra-cache "$PWD/data/compact_user_n50" --extra-share "$SHARE" > "logs/train_$NAME.log" 2>&1 < /dev/null &
for e in $(seq 1 "$EPOCHS"); do
  d=$(wait_ckpt "$NAME" $e); log "$NAME e$e ready $d"
  while pgrep -f "setup/eval_heldout.py" > /dev/null; do sleep 15; done
  setup/eval_queue.sh "${NAME}_e$e=$PWD/$d/ckpt:$e" data/compact_val_n50 "logs/eval_${NAME}_e$e"
  while pgrep -f "setup/eval_heldout.py" > /dev/null; do sleep 15; done
  setup/eval_queue.sh "${NAME}_e$e=$PWD/$d/ckpt:$e" data/compact_user_n50 "logs/eval_user_${NAME}_e$e" --max-anchors 70
done
wait
log "final finished"
