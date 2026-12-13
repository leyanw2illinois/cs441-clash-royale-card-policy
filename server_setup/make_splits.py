"""Train / held-out split of the author's replay dataset via symlink dirs.

Held out (never trained on): newest fast_hog_2.6 videos (OYASSU 2023-12-18,
2023-12-22) plus every lan77 episode (a different player), and golem_ai
episodes from 2024-05-12 (the author's own /test/ split).  Episodes the
quality scan flagged (timer never past 60 s, or fewer than 8 deck cards)
are excluded from both.
"""
import json
from pathlib import Path

ROOT = Path.home() / "katacr-reproduction/data"
SRC = ROOT / "github/Clash-Royale-Replay-Dataset"
quality = {r["file"]: r for r in json.loads((ROOT / "github/replay_quality.json").read_text()) if "frames" in r}
HELD = ("OYASSU_20231218", "OYASSU_20231222", "lan77_", "golem_ai_episodes_WTY_20240512", "WTY_20240512")
out = {"train": [], "val": [], "excluded": []}
for f in sorted(quality):
  q = quality[f]
  if (q["time_max"] or 0) < 60 or q["deck_cards_seen"] < 8:
    out["excluded"].append(f); continue
  name = Path(f).name
  out["val" if any(name.startswith(h) or h in name for h in HELD) else "train"].append(f)
for split in ("train", "val"):
  for group in ("fast_hog_2.6", "golem_ai"):
    d = ROOT / "splits" / split / group
    d.mkdir(parents=True, exist_ok=True)
    for f in out[split]:
      if f.startswith(group):
        link = d / Path(f).name
        if not link.exists():
          link.symlink_to(SRC / f)
summary = {k: {"episodes": len(v), "fast_hog": sum(x.startswith("fast_hog") for x in v),
               "golem_ai": sum(x.startswith("golem_ai") for x in v),
               "frames": sum(quality[x]["frames"] for x in v)} for k, v in out.items()}
summary["excluded_files"] = out["excluded"]
(ROOT / "splits/split.json").write_text(json.dumps({"summary": summary, **out}, indent=1))
print(json.dumps(summary))
