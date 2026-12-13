"""Feasibility pilot: how many Hog 2.6 games are in the MIT-licensed
chrisrca/clash-royale-tv-replays label tables?  Reads only small label columns
(column projection over HTTP range requests; the png_bytes column is skipped).
Writes data/hf_tv/pilot_summary.json.  No frames are downloaded here.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

REPO = "datasets/chrisrca/clash-royale-tv-replays"
TABLES = ["training.parquet", "placement.parquet", "initial_training_hand_elixir.parquet",
          "new_arena_placement.parquet", "training_offset_1_all_arenas.parquet"]
HOG26 = {"hog-rider", "cannon", "fireball", "the-log", "ice-golem", "ice-spirit", "musketeer", "skeletons"}


def norm(card):
  c = str(card).lower().replace("_", "-").replace(" ", "-")
  for pre in ("evo-", "evolution-"):
    if c.startswith(pre):
      c = c[len(pre):]
  for suf in ("-evolution", "-evo", "-ev1"):
    if c.endswith(suf):
      c = c[: -len(suf)]
  return {"hog": "hog-rider", "log": "the-log", "skeleton": "skeletons", "icegolem": "ice-golem",
          "ice-spirits": "ice-spirit", "skele": "skeletons"}.get(c, c)


def main():
  fs = HfFileSystem()
  out = {"tables": {}}
  for name in TABLES:
    try:
      f = fs.open(f"{REPO}/{name}")
      pf = pq.ParquetFile(f)
      out["tables"][name] = {"rows": pf.metadata.num_rows, "row_groups": pf.metadata.num_row_groups,
                             "schema": [f"{fld.name}:{fld.type}" for fld in pf.schema_arrow]}
    except Exception as e:  # keep going; report
      out["tables"][name] = {"error": repr(e)[:300]}
  print(json.dumps(out["tables"], indent=1)[:4000], flush=True)
  name = sys.argv[1] if len(sys.argv) > 1 else "training.parquet"
  pf = pq.ParquetFile(fs.open(f"{REPO}/{name}"))
  cols = [c for c in ("card", "x", "y", "arena", "replay", "frame", "hand", "elixir") if c in pf.schema_arrow.names]
  t = pf.read(columns=cols).to_pandas()
  print("read", name, t.shape, cols, flush=True)
  t["base"] = t["card"].map(norm)
  played = t[(t["x"] >= 0) & (t["y"] >= 0)]
  out["read_table"] = name
  out["cards_top"] = Counter(t["card"]).most_common(80)
  out["y_quantiles"] = [float(v) for v in played["y"].quantile([0, .1, .25, .5, .75, .9, 1]).values]
  per = defaultdict(set)
  n_play = Counter()
  for (arena, replay), g in played.groupby(["arena", "replay"]):
    per[(arena, replay)] = set(g["base"])
    n_play[(arena, replay)] = len(g)
  hog = {k: v for k, v in per.items() if "hog-rider" in v}
  pure = {k: v for k, v in per.items() if v and v <= HOG26}
  most = {k: v for k, v in per.items() if len(v & HOG26) >= 6}
  out["replays_with_plays"] = len(per)
  out["replays_with_hog"] = len(hog)
  out["replays_only_hog26_cards"] = len(pure)
  out["replays_with_6plus_hog26_cards"] = len(most)
  out["examples_6plus"] = [{"arena": a, "replay": r, "cards": sorted(v), "plays": n_play[(a, r)]}
                           for (a, r), v in list(most.items())[:20]]
  out["plays_per_replay_quantiles"] = [float(v) for v in
                                       __import__("numpy").quantile(list(n_play.values()), [0, .25, .5, .75, 1])]
  Path("data/hf_tv").mkdir(parents=True, exist_ok=True)
  Path("data/hf_tv/pilot_summary.json").write_text(json.dumps(out, indent=1, default=str))
  print(json.dumps({k: v for k, v in out.items() if k not in ("tables", "cards_top", "examples_6plus")}, default=str))
  print("6+ hog26 examples:", json.dumps(out["examples_6plus"][:6], default=str)[:1500])


if __name__ == "__main__":
  main()
