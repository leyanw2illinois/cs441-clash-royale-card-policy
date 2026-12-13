"""Summarize episodes written by build_replay_dataset.py (offline, read-only).

Loads every ``*.npy.xz`` episode the same way the author's loader does and
reports per-episode and total quality, plus whether each file is usable by
``katacr/policy/offline/dataset.py`` (episode clipped at its last action must
still be >= 50 frames).
"""
import argparse
import io
import json
import lzma
from pathlib import Path


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--episodes", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  import numpy as np
  rows, total = [], {}
  for path in sorted(args.episodes.glob("*.npy.xz")):
    data = np.load(io.BytesIO(lzma.open(path).read()), allow_pickle=True).item()
    actions = data["action"]
    last = max((i for i, a in enumerate(actions) if a["card_id"]), default=-1) + 1
    q, m = data["quality"], data["meta"]
    plays = [a for a in actions if a["card_id"]]
    row = {"file": path.name, "opponent": m["opponent"], "result": f"{m['team_crowns']}-{m['opponent_crowns']}",
           "frames": q["frames"], "frames_until_last_action": last, "author_loader_usable": last >= 50,
           "hand_known": round(q["cards_known_frames"] / q["frames"], 3),
           "hand_agree_rate": round(q["stable_reads_agree"] / max(1, q["stable_reads_agree"] + q["stable_reads_disagree"]), 3),
           "team_plays": q["team_plays"], "team_plays_bound": q["team_plays_bound"], "opponent_plays": q["opponent_plays"],
           "actions_by_slot": {str(k): sum(a["card_id"] == k for a in plays) for k in range(1, 5)},
           "clock_p90_s": round(m["timer_residual_p90_s"], 2)}
    rows.append(row)
    for key in ("frames", "team_plays", "team_plays_bound", "opponent_plays"):
      total[key] = total.get(key, 0) + row[key]
  total["episodes"] = len(rows)
  total["wins"] = sum(r["result"].split("-")[0] > r["result"].split("-")[1] for r in rows)
  report = {"schema": "katacr.replay_dataset_summary/v1", "episodes": rows, "total": total}
  args.output.write_text(json.dumps(report, indent=1))
  for r in rows:
    print(json.dumps(r))
  print(json.dumps(total))


if __name__ == "__main__":
  main()
