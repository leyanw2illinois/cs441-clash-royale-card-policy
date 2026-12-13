"""False-accept check for --next-card-deduction in the 0-3 s after each play.

Right after a play the hand refills and the Next thumbnail animates; this is
where a deduction could go wrong.  For every overnight play whose new Next is
later confirmed by a strict read with the post-play hand, recorded frames in
[play, play + 3 s] are read by the original corrector; frames it rejects only
on the five-card margin with the post-play hand go through ``deduce_next``
with every card outside the hand as a candidate (the battle-start case, the
hardest) using art + the Next-thumbnail matcher.  Any accepted card that is
not the confirmed new Next is a false accept.  No phone, no network.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))

import perception_truth as T  # noqa: E402
from build_next_thumbnail_set import Recording  # noqa: E402
from evaluate_next_deduction import LIVE, REC  # noqa: E402
from verified_deck_cycle import VerifiedDeckCycle  # noqa: E402


def plays_with_truth(events):
  ticks = [e for e in events if e.get("event") == "decision_tick" and e.get("captured_at") and e.get("cards")]
  for k, e in enumerate(ticks):
    ex = e.get("execution")
    if not ex or not ex.get("card_consumed_confirmed"):
      continue
    slot = int((e.get("effective_candidate") or e.get("raw_candidate"))["slot"])
    pre = list(e["cards"])
    post_hand = pre[1:]
    post_hand[slot - 1] = pre[0]
    for later in ticks[k + 1:]:
      if list(later["cards"][1:]) != post_hand:
        break
      if (later.get("card_correction") or {}).get("reason") == "accepted":
        yield T.iso(e["captured_at"]), post_hand, later["cards"][0], T.iso(later["captured_at"])
        break


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--ledger", type=Path, default=IOS / "test_out/overnight_20261109/ledger.jsonl")
  p.add_argument("--output", type=Path, default=IOS / "test_out/overnight_20261109/next_deduction/NEXT_TRANSITIONS.json")
  p.add_argument("--step", type=float, default=0.2)
  p.add_argument("--window", type=float, default=3.0)
  args = p.parse_args(argv)
  from perception_extract import HandReader
  from next_thumbnail import NextThumbnailMatcher
  reader = HandReader()
  from katacr.build_dataset.constant import part3_bbox_params
  from katacr.build_dataset.utils.split_part import extract_bbox
  matcher = NextThumbnailMatcher.load()
  counts, wrong = Counter(), []
  games = [json.loads(line)["game"] for line in args.ledger.open() if '"game"' in line]
  for game in games:
    path = LIVE / game / "events.jsonl"
    if not path.exists() or not (REC / game / "frames.jsonl").exists():
      continue
    events = [json.loads(line) for line in path.open() if line.strip()]
    rec = Recording(REC / game)
    for t_play, hand, truth, t_truth in plays_with_truth(events):
      counts["plays"] += 1
      end = min(t_play + args.window, t_truth)
      for pts, image in rec.span(t_play, end, args.step, 100):
        part3 = reader.process_part(image, 3)
        reader.corrector.process_part3(part3, pil=False)
        d = dict(reader.corrector.last_diagnostics)
        counts["frames"] += 1
        if d.get("reason") != "assignment_margin_below_threshold":
          continue
        if list((d.get("cards") or [None])[1:]) != hand:
          counts["margin_rejected_other_hand"] += 1
          continue
        counts["eligible"] += 1
        deck_probs, _, _ = reader.corrector._card_probabilities(part3, False)
        probs = dict(zip(reader.corrector.deck, deck_probs[0].tolist()))
        template = matcher.similarities(extract_bbox(part3[..., ::-1], *part3_bbox_params[0]))
        cycle = VerifiedDeckCycle()
        cycle.reset("t")
        restored, proof = cycle.deduce_next(d, probs, episode_id="t", frame_id=1,
                                            next_template=template, template_min_gap=matcher.min_gap)
        if restored is None:
          counts["refused:" + proof["reason"]] += 1
          continue
        got = restored["cards"][0]
        counts["accepted"] += 1
        counts["accepted_" + ("correct" if got == truth else "WRONG")] += 1
        counts["method:" + proof["method"]] += 1
        if got != truth:
          wrong.append({"game": game, "t_after_play": round(pts - t_play, 2), "truth": truth, "got": got,
                        "method": proof["method"], "template_gap": proof.get("template_gap"),
                        "next_margin": proof.get("next_margin")})
    print(game, dict(counts), flush=True)
  out = {"schema": "katacr.next_deduction_transitions/v1", "phone_used": False,
         "candidates": "every deck card outside the post-play hand (battle-start case)",
         "counts": dict(counts), "wrong": wrong}
  args.output.write_text(json.dumps(out, indent=1))
  print(json.dumps(out["counts"], indent=1))


if __name__ == "__main__":
  main()
