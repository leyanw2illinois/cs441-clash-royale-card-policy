#!/usr/bin/env bash
# After the s05 fold-B training: train the share-0.5 final candidate (same recipe as ft5_final, user share 0.5)
# so it is ready by morning; whether it is recommended is decided from the s05 vs s03 cross-fit results.
set -u
cd "$HOME/katacr-reproduction"
log() { echo "$(date -u +%H:%M:%S) $*"; }
while ! grep -q "start ft6_s05_foldB" logs/night_gpu2.log 2>/dev/null; do sleep 30; done
while pgrep -f "name StARformer_3L_v0.8_fasthog_ft6_s05_foldB" > /dev/null; do sleep 30; done
log "gpu3: fold B training finished; starting ft5_final_s05"
setup/night_final.sh ft2a_delayall 2 base ft5_final_s05 1 0.5
log "gpu3 finished"
