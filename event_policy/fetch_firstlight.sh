#!/usr/bin/env bash
# Download the FirstLight CR anonymized replay corpus (Hugging Face VanguardX101/IL_Replay) to the server.
# Pinned revision so the training data is reproducible; every file is checked against the dataset's SHA256SUMS.
# Usage (server, from ~/katacr-reproduction/event_policy):  nohup bash fetch_firstlight.sh > ../data/hf_firstlight.log 2>&1 &
set -euo pipefail
REV=059d43a02138a34b1b3009cc2acc7630fb99a638
BASE="https://huggingface.co/datasets/VanguardX101/IL_Replay/resolve/$REV"
OUT="${1:-$HOME/katacr-reproduction/data/hf_firstlight}"
mkdir -p "$OUT/replays" "$OUT/actions"
cd "$OUT"
for f in README.md manifest.json compatibility.json SHA256SUMS; do
  curl -fsSL --retry 5 -o "$f" "$BASE/$f"
done
echo "REV $REV" > REVISION
sed -i 's/\r$//' SHA256SUMS   # the published file has CRLF line endings
# SHA256SUMS lines: <sha>  <path>
awk '{print $2}' SHA256SUMS | sed 's#^\*##' > files.txt
n=$(wc -l < files.txt); i=0
while read -r p; do
  i=$((i+1))
  if [ -s "$p" ] && grep -F "  $p" SHA256SUMS | sha256sum -c --status - 2>/dev/null; then
    echo "[$i/$n] have $p"; continue
  fi
  curl -fsSL --retry 5 -o "$p.part" "$BASE/$p"; mv "$p.part" "$p"
  echo "[$i/$n] got $p $(stat -c %s "$p")"
done < files.txt
echo "VERIFY"
sha256sum -c SHA256SUMS | grep -v ': OK$' || true
echo "BAD $(sha256sum -c SHA256SUMS 2>/dev/null | grep -vc ': OK$' || true)"
du -sh "$OUT"
echo "FETCH_DONE"
