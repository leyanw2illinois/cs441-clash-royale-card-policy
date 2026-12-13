#!/bin/bash
# PoE placement fine-tune on the full training split (fast_hog + golem, same data as ft2a), then evaluate every
# epoch on the held-out split.  Usage: setup/run_poe.sh NAME INIT_RUN INIT_EPOCH EPOCHS [extra train_v2 flags...]
# e.g. setup/run_poe.sh ft9_poe ft2a_delayall 2 2 --poe-prior data/placement_prior_mix_v1.json --poe-beta 1.0
set -u
cd "$HOME/katacr-reproduction"
P=$PWD/envs/policy/bin/python
NAME=$1; INIT_RUN=$2; INIT_EPOCH=$3; EPOCHS=$4; shift 4
INIT=$(ls -td KataCR/logs/StARformer_3L_v0.8_fasthog_${INIT_RUN}_* | head -1)
log() { echo "$(date -u +%H:%M:%S) $*"; }
wait_ckpt() {
  local d
  while true; do
    d=$(ls -td KataCR/logs/StARformer_3L_v0.8_fasthog_$1_* 2>/dev/null | head -1)
    if [ -n "$d" ] && [ -d "$d/ckpt/$(printf %03d "$2")/variables" ] && \
       grep -q "\"epoch_done\", \"epoch\": $2," "$d/progress.jsonl" 2>/dev/null; then echo "$d"; return; fi
    if ! kill -0 "$TP" 2>/dev/null && ! [ -d "$d/ckpt/$(printf %03d "$2")/variables" ]; then echo ""; return; fi
    sleep 60
  done
}
log "start $NAME init $INIT e$INIT_EPOCH extra: $*"
XLA_PYTHON_CLIENT_ALLOCATOR=platform $P setup/memory_guard_v2.py --margin-gb 3 --report "logs/guard_$NAME.json" -- \
  $P setup/train_v2.py --name "StARformer_3L_v0.8_fasthog_$NAME" --model base \
  --replay-dataset "$HOME/katacr-reproduction/data/splits/train" --total-epochs "$EPOCHS" --batch-size 8 --nominal-batch-size 128 \
  --n-step 50 --pred-card-idx --random-interval 4 --num-workers 6 --cnn-mode cnn_blocks --max-steps-per-epoch 6000 \
  --learning-rate 1e-4 --delay-loss-all --mask-empty-target --n-cards-min 11 --init-from "$PWD/$INIT/ckpt" \
  --init-epoch "$INIT_EPOCH" "$@" > "logs/train_$NAME.log" 2>&1 < /dev/null &
TP=$!
for e in $(seq 1 "$EPOCHS"); do
  d=$(wait_ckpt "$NAME" $e)
  if [ -z "$d" ]; then log "$NAME stopped before e$e"; break; fi
  log "$NAME e$e ready $d"
  while pgrep -f "setup/eval_heldout.py" > /dev/null; do sleep 15; done
  setup/eval_queue.sh "${NAME}_e$e=$PWD/$d/ckpt:$e" data/compact_val_n50 "logs/eval_${NAME}_e$e"
done
wait $TP
log "done $NAME rc=$?"
