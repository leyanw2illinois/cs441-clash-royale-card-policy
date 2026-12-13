#!/usr/bin/env bash
# Side CPU job: once night_cpu2's probes are done (and no eval is running), check whether mixing the
# user's games hurts agreement with top players: fold B on the fast_hog/golem held-out split (s3 only).
set -u
cd "$HOME/katacr-reproduction"
log() { echo "$(date -u +%H:%M:%S) $*"; }
while [ ! -f logs/eval_user_ft2a_e2_rtg6.0.json ]; do sleep 30; done
while pgrep -f "setup/eval_heldout.py" > /dev/null; do sleep 15; done
d=$(ls -td KataCR/logs/StARformer_3L_v0.8_fasthog_ft3u_foldB_* | head -1)
log "foldB val eval $d"
setup/eval_queue.sh "foldB=$PWD/$d/ckpt:1" data/compact_val_n50 logs/eval_foldB_val --strides 3
log "side queue finished"
