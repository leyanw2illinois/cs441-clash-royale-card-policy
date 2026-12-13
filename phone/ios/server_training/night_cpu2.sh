#!/usr/bin/env bash
# Night CPU queue v2 (replaces night_cpu.sh): strictly one eval at a time, each waits for its checkpoint;
# cheap inference-side probes (rtg, mirror TTA) fill the gaps between training checkpoints.
set -u
cd "$HOME/katacr-reproduction"
log() { echo "$(date -u +%H:%M:%S) $*"; }
wait_proc() { while pgrep -f "$1" > /dev/null; do sleep 30; done; }
wait_ckpt() {
  local d
  while true; do
    d=$(ls -td KataCR/logs/StARformer_3L_v0.8_fasthog_$1_* 2>/dev/null | head -1)
    if [ -n "$d" ] && [ -d "$d/ckpt/$(printf %03d "$2")/variables" ] && \
       grep -q "\"epoch_done\", \"epoch\": $2," "$d/progress.jsonl" 2>/dev/null; then echo "$d"; return; fi
    sleep 60
  done
}
A=$(ls -td KataCR/logs/StARformer_3L_v0.8_fasthog_ft2a_delayall_* | head -1)
wait_proc "eval_queue.sh --jobs logs/queue1.txt"
d=$(wait_ckpt ft3u_foldA 1); log "foldA ready $d"
setup/eval_queue.sh "foldA=$PWD/$d/ckpt:1" data/compact_user_n50 logs/eval_user_foldA --max-anchors 70
for R in 1.0 6.0; do   # rtg probe on the current best (live feeds a constant 3.0)
  setup/eval_queue.sh "ft2a_e2_rtg$R=$PWD/$A/ckpt:2" data/compact_val_n50 logs/eval_ft2a_e2_rtg$R --strides 3 --rtg $R
done
d=$(wait_ckpt ft3u_foldB 1); log "foldB ready $d"
setup/eval_queue.sh "foldB=$PWD/$d/ckpt:1" data/compact_user_n50 logs/eval_user_foldB --max-anchors 70
setup/eval_queue.sh "ft2a_e2_tta=$PWD/$A/ckpt:2" data/compact_val_n50 logs/eval_ft2a_e2_tta --strides 3 --tta
for R in 1.0 6.0; do
  setup/eval_queue.sh "ft2a_e2_rtg$R=$PWD/$A/ckpt:2" data/compact_user_n50 logs/eval_user_ft2a_e2_rtg$R --strides 3 --rtg $R --max-anchors 70
done
for e in 1 2; do
  d=$(wait_ckpt ft4_condpos $e); log "condpos e$e ready $d"
  setup/eval_queue.sh "condpos_e$e=$PWD/$d/ckpt:$e" data/compact_val_n50 logs/eval_condpos_e$e
  setup/eval_queue.sh "condpos_e$e=$PWD/$d/ckpt:$e" data/compact_user_n50 logs/eval_user_condpos_e$e --max-anchors 70
done
log "cpu queue v2 finished"
