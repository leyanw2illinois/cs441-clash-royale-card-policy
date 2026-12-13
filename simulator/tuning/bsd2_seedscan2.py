"""bsd2 helper: used seed ranges below 500,000 over every games.jsonl (merged into contiguous ranges of used 1,000-blocks)."""
import os, re, collections
root = os.path.expanduser("~/katacr-reproduction")
pat = re.compile(r'"seed": *(\d+)')
used = collections.Counter()
for dp, dn, fn in os.walk(root):
  if "venv" in dp or "/envs/" in dp or "/.git" in dp:
    continue
  if "games.jsonl" in fn:
    for line in open(os.path.join(dp, "games.jsonl"), errors="ignore"):
      m = pat.search(line)
      if m and int(m.group(1)) < 500000:
        used[int(m.group(1)) // 1000] += 1
bl = sorted(used)
rs = []
for b in bl:
  if rs and b == rs[-1][1] + 1:
    rs[-1][1] = b
  else:
    rs.append([b, b])
print(" ".join(str(a) + "k-" + str(b + 1) + "k" for a, b in rs))
print("SCAN2_DONE")
