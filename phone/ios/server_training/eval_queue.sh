#!/usr/bin/env bash
# Sequential CPU evaluation queue (one eval at a time: two concurrent evals once pushed
# the 32 GB cgroup to 29 GB and the memory guard stopped training).
# Usage: setup/eval_queue.sh NAME=CKPT_DIR:EPOCH CACHE OUT_PREFIX [extra eval args...]  (repeatable via a jobs file)
#        setup/eval_queue.sh --jobs FILE   (each line: NAME=CKPT_DIR:EPOCH|CACHE|OUT_PREFIX|extra args)
set -u
cd "$HOME/katacr-reproduction"
P=$PWD/envs/policy/bin/python
run_one() {
  local spec="$1" cache="$2" out="$3"; shift 3
  echo "$(date -u +%H:%M:%S) start $spec $cache -> $out $*"
  JAX_PLATFORMS=cpu $P setup/memory_guard_v2.py --margin-gb 6 --report "$out.guard.json" -- \
    $P setup/eval_heldout.py --ckpt "$spec" --cache "$cache" --strides 1 3 --max-anchors 30 --batch 2 \
    --output "$out.json" "$@" > "$out.log" 2>&1 < /dev/null
  echo "$(date -u +%H:%M:%S) done  $spec rc=$?"
}
if [ "${1:-}" = "--jobs" ]; then
  while IFS='|' read -r spec cache out extra; do
    [ -z "$spec" ] && continue
    case "$spec" in \#*) continue;; esac
    # shellcheck disable=SC2086
    run_one "$spec" "$cache" "$out" $extra
  done < "$2"
else
  run_one "$@"
fi
echo "$(date -u +%H:%M:%S) queue finished"
