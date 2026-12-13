"""Which FirstLight corpus battles (HF VanguardX101/IL_Replay) are also in OUR battles?
The corpus has no battle tags, dates or player IDs, so battles are matched by content: the sorted list of
(replay tick, base card) over all card plays (abilities excluded, side ignored so both perspectives match).
A battle counts as overlapping if the full list is equal, or if both have >= 12 plays and the first 12 are equal.
Writes OUT/overlap.json (counts per own file group) and OUT/exclude_replay_tags.txt (corpus tags to drop before any
training, so the frozen tests stay unseen).
Usage: firstlight_overlap.py --corpus ../data/hf_firstlight --own "data/raw/*.json" --own "data/fresh/*.json" ..."""
import argparse
import collections
import glob
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

PREFIX = 12
base = lambda c: re.sub(r"-(ev1|ev2|hero)$", "", c or "")


def keys(plays):
  plays = sorted(plays)
  full = tuple(plays)
  pre = tuple(plays[:PREFIX]) if len(plays) >= PREFIX else None
  return full, pre


def own_battles(pattern):
  out = {}
  for fn in sorted(glob.glob(pattern)):
    data = json.loads(Path(fn).read_text())
    for b in data if isinstance(data, list) else data.get("battles", []):
      if not b.get("events"):
        continue
      plays = [(int(e["t_tick"]), base(e["card"])) for e in b["events"] if not e.get("is_ability") and e.get("card")]
      out[b.get("battle_tag") or f"{fn}#{len(out)}"] = keys(plays)
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--corpus", default="../data/hf_firstlight")
  ap.add_argument("--own", action="append", required=True, help="glob of our battle JSON files; repeatable")
  ap.add_argument("--out", default=None)
  a = ap.parse_args()
  out = Path(a.out or a.corpus)

  groups = {g: own_battles(g) for g in a.own}
  full_idx, pre_idx = collections.defaultdict(set), collections.defaultdict(set)
  for g, bs in groups.items():
    for tag, (full, pre) in bs.items():
      full_idx[full].add((g, tag))
      if pre:
        pre_idx[pre].add((g, tag))
  print({g: len(b) for g, b in groups.items()}, flush=True)

  plays = collections.defaultdict(list); kinds = collections.Counter(); n_rows = 0
  for fn in sorted(glob.glob(str(Path(a.corpus) / "actions" / "*.parquet"))):
    t = pq.read_table(fn, columns=["replay_tag", "kind", "card_key", "replay_tick_20hz"]).to_pydict()
    n_rows += len(t["replay_tag"])
    for tag, kind, card, tick in zip(t["replay_tag"], t["kind"], t["card_key"], t["replay_tick_20hz"]):
      kinds[kind] += 1
      if kind == "play_card" and card:
        plays[tag].append((int(tick), base(card)))
  print("corpus action rows", n_rows, "battles with plays", len(plays), "kinds", dict(kinds), flush=True)

  hit_tags, hit_own = set(), collections.defaultdict(set)
  for tag, p in plays.items():
    full, pre = keys(p)
    m = full_idx.get(full, set()) | (pre_idx.get(pre, set()) if pre else set())
    if m:
      hit_tags.add(tag)
      for g, own_tag in m:
        hit_own[g].add(own_tag)
  rep = {"corpus_battles": len(plays), "corpus_battles_matching_ours": len(hit_tags),
         "own": {g: {"battles": len(groups[g]), "found_in_corpus": len(hit_own[g])} for g in groups},
         "rule": f"equal sorted (tick, base card) play list, or equal first {PREFIX} plays"}
  (out / "overlap.json").write_text(json.dumps(rep, indent=1))
  (out / "exclude_replay_tags.txt").write_text("".join(t + "\n" for t in sorted(hit_tags)))
  print("OVERLAP", json.dumps(rep), flush=True)


if __name__ == "__main__":
  main()
