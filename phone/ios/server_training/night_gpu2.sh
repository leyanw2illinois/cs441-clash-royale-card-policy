#!/usr/bin/env bash
# After the final run: cross-fit folds with a stronger user share (0.5; otherwise identical to the 0.3 folds) to test whether more weight on the
# user's games helps further; each fold is evaluated on its own held-out user games (CPU) while the next trains.
set -u
cd "$HOME/katacr-reproduction"
P=$PWD/envs/policy/bin/python
A=$(ls -td KataCR/logs/StARformer_3L_v0.8_fasthog_ft2a_delayall_* | head -1)
COMMON="--replay-dataset $HOME/katacr-reproduction/data/splits/train --batch-size 8 --nominal-batch-size 128 --n-step 50 --pred-card-idx --random-interval 4 --num-workers 6 --cnn-mode cnn_blocks --delay-loss-all --init-from $PWD/$A/ckpt --init-epoch 2 --total-epochs 1 --max-steps-per-epoch 2500 --learning-rate 1e-4 --extra-cache $PWD/data/compact_user_n50 --extra-share 0.5"
log() { echo "$(date -u +%H:%M:%S) $*"; }
wait_proc() { while pgrep -f "$1" > /dev/null; do sleep 30; done; }
train() {
  local name=$1; shift
  log "start $name $*"
  # shellcheck disable=SC2086
  XLA_PYTHON_CLIENT_ALLOCATOR=platform $P setup/memory_guard_v2.py --margin-gb 3 --report "logs/guard_$name.json" -- \
    $P setup/train_v2.py --name "StARformer_3L_v0.8_fasthog_$name" $COMMON "$@" > "logs/train_$name.log" 2>&1 < /dev/null
  log "done $name rc=$?"
}
evaluate() {  # run in background, one at a time
  local name=$1 d
  d=$(ls -td KataCR/logs/StARformer_3L_v0.8_fasthog_${name}_* | head -1)
  while pgrep -f "setup/eval_heldout.py" > /dev/null; do sleep 15; done
  setup/eval_queue.sh "$name=$PWD/$d/ckpt:1" data/compact_user_n50 "logs/eval_user_$name" --max-anchors 70
}
wait_proc "name StARformer_3L_v0.8_fasthog_ft5_final"
train ft6_s05_foldA --extra-holdout Atlas,chinoantraxzzz,_EDO_,Nicolas
evaluate ft6_s05_foldA &
train ft6_s05_foldB --extra-holdout mnr.silva,pompas,Steve-Stranger,GoatedDude67
wait
evaluate ft6_s05_foldB
log "gpu2 queue finished"
