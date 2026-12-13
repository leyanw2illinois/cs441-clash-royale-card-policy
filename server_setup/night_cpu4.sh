#!/usr/bin/env bash
# CPU queue for the decoding study: re-evaluate with head distributions stored (p_sel / p_y / p_x, new eval_heldout)
# once ft5_final's own evals and the s05 fold-A user eval are done; one eval at a time.
set -u
cd "$HOME/katacr-reproduction"
log() { echo "$(date -u +%H:%M:%S) $*"; }
wait_file() { while [ ! -f "$1" ]; do sleep 20; done; }
idle() { while pgrep -f "setup/eval_heldout.py" > /dev/null; do sleep 10; done; }
d5=$(ls -td KataCR/logs/StARformer_3L_v0.8_fasthog_ft5_final_* | head -1)
dA=$(ls -td KataCR/logs/StARformer_3L_v0.8_fasthog_ft2a_delayall_* | head -1)
fA=$(ls -td KataCR/logs/StARformer_3L_v0.8_fasthog_ft3u_foldA_* | head -1)
fB=$(ls -td KataCR/logs/StARformer_3L_v0.8_fasthog_ft3u_foldB_* | head -1)
log "cpu4: ft5=$d5 ft2a=$dA foldA=$fA foldB=$fB"
wait_file logs/eval_user_ft5_final_e1.ft5_final_e1.rows.json
wait_file logs/eval_user_ft6_s05_foldA.ft6_s05_foldA.rows.json
idle; setup/eval_queue.sh "ft5_final_e1=$PWD/$d5/ckpt:1" data/compact_val_n50 logs/evalpd_ft5_final_e1
idle; setup/eval_queue.sh "ft3u_foldA=$PWD/$fA/ckpt:1" data/compact_user_n50 logs/evalpd_user_ft3u_foldA --max-anchors 70
idle; setup/eval_queue.sh "ft3u_foldB=$PWD/$fB/ckpt:1" data/compact_user_n50 logs/evalpd_user_ft3u_foldB --max-anchors 70
idle; setup/eval_queue.sh "ft2a_e2=$PWD/$dA/ckpt:2" data/compact_val_n50 logs/evalpd_ft2a_e2
log "cpu4 finished"
