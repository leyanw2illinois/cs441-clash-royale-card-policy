"""Collect labelled "Next" thumbnail crops from the overnight 2026-11-09 recordings.

No phone, no network.  Sources (all from the bot's own Training Camp games):

* ``strict``: between two consecutive decision ticks whose five-card read was
  accepted by the strict gate with the same Next and no play in between, the
  Next card is known; one frame per such interval (midpoint).
* ``elimination``: windows where the verified deck cycle left exactly one
  possible Next (always Skeletons overnight): label from the cycle invariant.
* ``stall``: unknown-Next windows with several candidates (unlabelled here;
  candidates stored).
* ``start_failure``: games that never got a first accepted frame
  (unlabelled; whole recording sampled, kept only when the four hand slots
  read strongly).

Every sampled frame is also passed through the original card corrector so
its reason, hand margin and the art classifier's Next row are stored.
Output goes to the local, non-synced perception cache.
"""
from __future__ import annotations

import argparse
import bisect
import json
import sys
from collections import Counter
from pathlib import Path

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))

import perception_truth as T  # noqa: E402
from evaluate_next_deduction import LIVE, REC, windows  # noqa: E402

OUT = Path("/Users/leyanwang/tools/KataCR-perception-cache/20261109/next_thumbs")


class Recording:
  def __init__(self, directory: Path):
    import json as _j
    s = _j.loads((directory / "summary.json").read_text())
    rows = [_j.loads(line) for line in (directory / "frames.jsonl").open()]
    self.pts = [(s["wall_time_start_ns"] + r["arrival_monotonic_ns"] - s["monotonic_start_ns"]) / 1e9 for r in rows]
    self.rows = rows
    self.handle = (directory / "frames.mjpeg").open("rb")

  def at(self, t: float, tol: float = 0.4):
    import cv2
    import numpy as np
    i = bisect.bisect_left(self.pts, t)
    best = min((j for j in (i - 1, i) if 0 <= j < len(self.pts)), key=lambda j: abs(self.pts[j] - t), default=None)
    if best is None or abs(self.pts[best] - t) > tol:
      return None, None
    row = self.rows[best]
    self.handle.seek(row["offset"])
    return self.pts[best], cv2.imdecode(np.frombuffer(self.handle.read(row["bytes"]), np.uint8), cv2.IMREAD_COLOR)

  def span(self, t0: float, t1: float, step: float, cap: int):
    t, n = t0, 0
    while t <= t1 and n < cap:
      pts, image = self.at(t, tol=step)
      if image is not None:
        yield pts, image
        n += 1
      t += step


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--ledger", type=Path, default=IOS / "test_out/overnight_20261109/ledger.jsonl")
  p.add_argument("--cap-per-card-game", type=int, default=20)
  p.add_argument("--window-cap", type=int, default=30)
  args = p.parse_args(argv)
  import numpy as np
  from perception_extract import HandReader
  reader = HandReader()  # puts the KataCR checkout on sys.path
  from katacr.build_dataset.constant import part3_bbox_params
  from katacr.build_dataset.utils.split_part import extract_bbox
  OUT.mkdir(parents=True, exist_ok=True)
  ledger = [json.loads(line) for line in args.ledger.open() if '"game"' in line]
  crops, meta = [], []
  counts = Counter()

  def add(image, pts, game, source, label, extra):
    part3 = reader.process_part(image, 3)
    read = reader.read(image)
    crop = extract_bbox(np.asarray(part3)[..., ::-1], *part3_bbox_params[0])  # RGB, like the classifier
    crops.append(np.asarray(crop))
    meta.append({"game": game, "t": pts, "source": source, "label": label, "reason": read["reason"],
                 "best_cards": read["best_cards"], "hand_score_margin": read["hand_score_margin"],
                 "art_next": dict(zip(reader.deck, read["deck_probs"][0])), **extra})
    counts[(source, label)] += 1

  for r in ledger:
    game = r["game"]
    if not (REC / game / "frames.jsonl").exists():
      continue
    rec = Recording(REC / game)
    ev_path = LIVE / game / "events.jsonl"
    events = []
    if ev_path.exists():
      for line in ev_path.open():
        try:
          events.append(json.loads(line))
        except json.JSONDecodeError:
          pass
    ticks = [e for e in events if e.get("event") == "decision_tick" and e.get("captured_at") and e.get("cards")]
    per = Counter()
    for a, b in zip(ticks, ticks[1:]):
      ra = (a.get("card_correction") or {}).get("reason")
      rb = (b.get("card_correction") or {}).get("reason")
      if ra == rb == "accepted" and a["cards"][0] == b["cards"][0] and not a.get("execution"):
        label = a["cards"][0]
        if per[label] >= args.cap_per_card_game:
          continue
        ta, tb = T.iso(a["captured_at"]), T.iso(b["captured_at"])
        pts, image = rec.at((ta + tb) / 2)
        if image is not None:
          add(image, pts, game, "strict", label, {"hand": a["cards"][1:]})
          per[label] += 1
    for w in windows(events):
      if not w["margin_rejections"] or w["start_t"] is None:
        continue
      cands = sorted(set(reader.deck) - set(w["hand"]) - {q for q in w["queue"] if q})
      end = w["end_t"] if w["end_t"] is not None else rec.pts[-1]
      source, label = ("elimination", cands[0]) if len(cands) == 1 else ("stall", None)
      for pts, image in rec.span(w["start_t"] + 1.5, end - 0.3, 1.0, args.window_cap):
        add(image, pts, game, source, label, {"hand": w["hand"], "candidates": cands,
                                             "stuck_to_end": w["end_t"] is None})
    if r.get("status") == "failed_closed" and "no complete timer" in (r.get("error") or ""):
      for pts, image in rec.span(rec.pts[0], rec.pts[-1], 1.0, 200):
        part3 = reader.process_part(image, 3)
        cards = reader.corrector.process_part3(part3, pil=False)
        d = reader.corrector.last_diagnostics
        if d.get("reason") == "assignment_margin_below_threshold" and (d.get("hand_score_margin") or 0) >= 2:
          add(image, pts, game, "start_failure", None, {"hand": (d.get("cards") or [None] * 5)[1:]})
    print(game, dict(per), flush=True)
  np.savez_compressed(OUT / "crops.npz", crops=np.stack(crops))
  with (OUT / "meta.jsonl").open("w") as f:
    for m in meta:
      f.write(json.dumps(m) + "\n")
  print(json.dumps({f"{s}:{l}": n for (s, l), n in sorted(counts.items(), key=str)}, indent=1))


if __name__ == "__main__":
  main()
