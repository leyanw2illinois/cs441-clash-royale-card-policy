import gzip, json, re, collections
from data import HOG26
base = lambda c: re.sub(r"-(ev1|ev2|hero)$", "", c)
cnt = collections.Counter()
with gzip.open("../data/hf_cochon/battles.jsonl.gz", "rt") as f:
  for line in f:
    r = json.loads(line)
    for ck, tk in (("team_cards", "team_tag"), ("opp_cards", "opponent_tag")):
      tag = (r.get(tk) or "").lstrip("#")
      if tag and {base(c) for c in r[ck]} == set(HOG26):
        cnt[tag] += 1
top = [t for t, n in cnt.most_common(260)]
open("out/hf_hog_tags.txt", "w").write(",".join(top))
print(len(cnt), [n for t, n in cnt.most_common(260)][::26])
