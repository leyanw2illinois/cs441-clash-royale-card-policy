#!/usr/bin/env bash
# Night GPU queue: runs training jobs one after another (one GPU slice).
set -u
cd "$HOME/katacr-reproduction"
P=$PWD/envs/policy/bin/python
A=$(ls -td KataCR/logs/StARformer_3L_v0.8_fasthog_ft2a_delayall_* | head -1)
COMMON="--replay-dataset $HOME/katacr-reproduction/data/splits/train --batch-size 8 --nominal-batch-size 128 --n-step 50 --pred-card-idx --random-interval 4 --num-workers 6 --cnn-mode cnn_blocks --delay-loss-all --init-from $PWD/$A/ckpt --init-epoch 2"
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
log "base for all runs: $A (epoch 2)"
wait_proc "fasthog_ft3u_foldA"
train ft3u_foldB --total-epochs 1 --max-steps-per-epoch 2500 --learning-rate 1e-4 \
  --extra-cache "$PWD/data/compact_user_n50" --extra-share 0.3 --extra-holdout mnr.silva,pompas,Steve-Stranger,GoatedDude67
train ft4_condpos --model condpos --total-epochs 2 --max-steps-per-epoch 6000 --learning-rate 1.5e-4
log "gpu queue finished"
