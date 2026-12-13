"""Offline check of --next-card-deduction on the overnight 2026-11-09 games.

No phone, no network.  For every run of rejected frames whose only problem
was an unknown Next (cycle reason ``current_next_unknown``), this replays
``VerifiedDeckCycle.deduce_next`` with the logged hand/queue:

* one candidate left -> elimination (no image needed);
* several -> the real card classifier is run on the recorded MJPEG frames
  between the surrounding decision ticks (``perception_extract.HandReader``),
  and each frame goes through the same ``deduce_next`` code.

Truth for the Next card of a window, when the game provides it: the card the
cycle later shows as Next by a strict read with the same hand, or the card
that entered the hand at the next confirmed play from that hand.  Windows
the bot never left (stuck to the end) have no such truth; their crops are
saved for a visual check.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))

from verified_deck_cycle import VerifiedDeckCycle  # noqa: E402
import perception_truth as T  # noqa: E402

LIVE = Path("/Users/leyanwang/tools/KataCR-phone-data/overnight_20261109/live")
REC = Path("/Volumes/TOSHIBA EXT/KataCR-overnight-20261109/rec")


def windows(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
  """Runs of unknown-Next rejections, with the surrounding tick times."""
  out: List[Dict[str, Any]] = []
  last_tick_t = None
  cur = None
  for i, e in enumerate(events):
    kind = e.get("event")
    if kind == "decision_tick":
      if cur is not None:
        cur["end_t"], cur["end_index"] = T.iso(e["captured_at"]), i
        out.append(cur)
        cur = None
      last_tick_t = T.iso(e["captured_at"]) if e.get("captured_at") else last_tick_t
      continue
    if kind == "battle_finished" and cur is not None:
      cur["end_t"] = T.iso(e["captured_at"]) if e.get("captured_at") else None
      cur["end_index"] = i
      out.append(cur)
      cur = None
      continue
    c = e.get("card_correction") or {}
    v = c.get("verified_deck_cycle") or {}
    if kind != "frame_skipped" or v.get("reason") != "current_next_unknown":
      continue
    key = (tuple(v["hand"]), tuple(v["queue"]))
    if cur is None or cur["key"] != key:
      if cur is not None:
        cur["end_t"], cur["end_index"] = None, i
        out.append(cur)
      cur = {"key": key, "hand": v["hand"], "queue": v["queue"], "start_t": last_tick_t,
             "start_index": i, "frames": 0, "margin_rejections": 0, "corrections": []}
    cur["frames"] += 1
    if c.get("reason") == "assignment_margin_below_threshold":
      cur["margin_rejections"] += 1
      cur["corrections"].append(c)
  if cur is not None:
    cur["end_t"], cur["end_index"] = None, len(events)
    out.append(cur)
  return out


def truth_next(events: List[Dict[str, Any]], w: Dict[str, Any]) -> Optional[Dict[str, Any]]:
  hand = list(w["hand"])
  for e in events[w["end_index"]:]:
    if e.get("event") != "decision_tick":
      continue
    cards = e.get("cards")
    if not cards or len(cards) != 5:
      continue
    if list(cards[1:]) == hand:
      reason = (e.get("card_correction") or {}).get("reason")
      if reason in ("accepted", "accepted_verified_deck_cycle_next"):
        return {"card": cards[0], "source": "strict_read_same_hand"}
      continue
    entered = [card for card in cards[1:] if card not in hand]
    if len(entered) == 1:
      return {"card": entered[0], "source": "entered_hand_at_next_play"}
    return None
  return None


def replay(correction: Dict[str, Any], hand, queue, probs: Optional[Dict[str, float]],
           template: Optional[Dict[str, float]] = None, min_gap: Optional[float] = None):
  cycle = VerifiedDeckCycle()
  cycle.reset("offline")
  cycle.hand, cycle.queue, cycle.last_frame_id = tuple(hand), tuple(queue), 0
  return cycle.deduce_next(correction, probs, episode_id="offline", frame_id=1,
                           next_template=template, template_min_gap=min_gap)


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--ledger", type=Path, default=IOS / "test_out/overnight_20261109/ledger.jsonl")
  p.add_argument("--output", type=Path, default=IOS / "test_out/overnight_20261109/next_deduction/NEXT_DEDUCTION.json")
  p.add_argument("--fps", type=float, default=2.0)
  p.add_argument("--max-frames-per-window", type=int, default=40)
  p.add_argument("--no-images", action="store_true")
  p.add_argument("--matcher", action="store_true", help="also use ios/next_thumbnail_exemplars_v1.npz")
  args = p.parse_args(argv)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  crops = args.output.parent / "crops"
  crops.mkdir(exist_ok=True)
  games = [json.loads(line)["game"] for line in args.ledger.open() if '"game"' in line]
  reader = None
  matcher = None
  if args.matcher:
    from next_thumbnail import NextThumbnailMatcher
    matcher = NextThumbnailMatcher.load()
  summary = Counter()
  per_game = {}
  confusion = Counter()
  for game in games:
    path = LIVE / game / "events.jsonl"
    if not path.exists():
      continue
    events = []
    for line in path.open():
      try:
        events.append(json.loads(line))
      except json.JSONDecodeError:
        pass
    rows = []
    for w in windows(events):
      if not w["margin_rejections"]:
        continue
      truth = truth_next(events, w)
      cands = sorted(set(VerifiedDeckCycle().deck) - set(w["hand"]) - {q for q in w["queue"] if q})
      row = {"hand": w["hand"], "queue": w["queue"], "candidates": cands, "frames": w["frames"],
             "margin_rejections": w["margin_rejections"], "truth": truth,
             "stuck_to_end": w["end_t"] is None or truth is None}
      if len(cands) == 1:
        restored, proof = replay(w["corrections"][0], w["hand"], w["queue"], None)
        row.update(method="elimination", deduced=restored["cards"][0] if restored else None,
                   reason=proof["reason"], accepted_frames=w["margin_rejections"] if restored else 0)
      elif args.no_images or w["start_t"] is None or w["end_t"] is None and not (REC / game).exists():
        row.update(method="needs_images", deduced=None, accepted_frames=None)
      else:
        if reader is None:
          from perception_extract import HandReader, mjpeg_frames
          reader = HandReader()
        from perception_extract import mjpeg_frames
        end = w["end_t"] if w["end_t"] is not None else w["start_t"] + 600
        votes, acc, seen = Counter(), 0, 0
        saved = False
        for pts, image in mjpeg_frames([str(REC / game)], w["start_t"] + 1.5, end - 0.2, fps=args.fps):
          if seen >= args.max_frames_per_window:
            break
          read = reader.read(image)
          seen += 1
          d = dict(reader.corrector.last_diagnostics)
          if d.get("reason") != "assignment_margin_below_threshold":
            votes["frame_not_margin_rejection:" + str(d.get("reason"))] += 1
            continue
          probs = dict(zip(reader.deck, read["deck_probs"][0]))
          template = None
          if matcher is not None:
            from katacr.build_dataset.constant import part3_bbox_params
            from katacr.build_dataset.utils.split_part import extract_bbox
            from katacr.build_dataset.utils.split_part import process_part
            rgb = process_part(image, 3)[..., ::-1]
            template = matcher.similarities(extract_bbox(rgb, *part3_bbox_params[0]))
          restored, proof = replay(d, w["hand"], w["queue"], probs, template,
                                   matcher.min_gap if matcher is not None else None)
          if restored is None:
            votes["rejected:" + proof["reason"]] += 1
          else:
            acc += 1
            votes["accepted:" + restored["cards"][0]] += 1
          if not saved:
            import cv2
            from katacr.build_dataset.utils.split_part import process_part
            cv2.imwrite(str(crops / f"{game}_{len(rows)}.png"), process_part(image, 3))
            saved = True
        row.update(method="art_within_cycle_candidates", image_frames=seen, accepted_image_frames=acc,
                   votes=dict(votes))
        accepted_cards = {k.split(":", 1)[1] for k in votes if k.startswith("accepted:")}
        row["deduced"] = sorted(accepted_cards)
      if truth and row.get("deduced"):
        got = row["deduced"] if isinstance(row["deduced"], list) else [row["deduced"]]
        for card in got:
          confusion[(truth["card"], card)] += 1
          summary["correct" if card == truth["card"] else "WRONG"] += 1
      summary[f"windows_{row['method']}"] += 1
      rows.append(row)
    if rows:
      per_game[game] = rows
  out = {"schema": "katacr.next_deduction_offline/v1", "phone_used": False,
         "summary": dict(summary), "confusion_truth_to_deduced": {f"{a}->{b}": n for (a, b), n in confusion.items()},
         "games_with_windows": len(per_game), "per_game": per_game}
  args.output.write_text(json.dumps(out, indent=1, default=str))
  print(json.dumps({k: out[k] for k in ("summary", "confusion_truth_to_deduced", "games_with_windows")}, indent=1))


if __name__ == "__main__":
  main()
