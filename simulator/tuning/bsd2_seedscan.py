"""bsd2 helper: which seeds were already used by any games.jsonl on the server (blocks of 10,000 from 200,000 up)."""
import os, re, sys, collections
root = os.path.expanduser("~/katacr-reproduction")
pat = re.compile(r'"seed": *(\d+)')
blk = collections.Counter()
files = collections.defaultdict(set)
for dp, dn, fn in os.walk(root):
  if "venv" in dp or "/envs/" in dp or "/.git" in dp:
    continue
  for f in fn:
    if f != "games.jsonl":
      continue
    p = os.path.join(dp, f)
    try:
      for line in open(p, errors="ignore"):
        m = pat.search(line)
        if m:
          s = int(m.group(1))
          if s >= 200000:
            b = s // 10000
            blk[b] += 1
            files[b].add(os.path.relpath(dp, root)[:70])
    except Exception as e:
      print("ERR", p, e)
for b in sorted(blk):
  print("block", b * 10000, "-", b * 10000 + 9999, "games", blk[b], "dirs", len(files[b]), sorted(files[b])[:2])
print("SCAN_DONE")
