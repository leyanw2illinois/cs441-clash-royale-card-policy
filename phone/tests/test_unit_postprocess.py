import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ios"))
import unit_postprocess as U  # noqa: E402

IDX = {0: "king-tower", 1: "hog-rider", 2: "giant", 3: "ice-golem", 4: "electro-wizard", 5: "skeleton"}
OURS = {"hog-rider", "ice-golem", "skeleton"}
RED = {"red": 0.6, "blue": 0.0}
BLUE = {"red": 0.0, "blue": 0.6}


def unit(cls, bel, xy=(5.0, 20.0), body_id=None, colour=None, bar=False):
  return {"cls": cls, "bel": bel, "xy": list(xy),
          "body": None if body_id is None else {"id": body_id, "cls": cls, "bel": bel},
          "bar1": {"id": 900 + (body_id or 0), "cls": 7, "bel": bel} if bar else None,
          "bar1_colour": colour}


class RuleTests(unittest.TestCase):
  def pp(self, rules):
    return U.UnitPostprocessor(rules, idx2unit=IDX, own_units=OURS)

  def test_towers_and_inputs_untouched(self):
    units = [unit(0, 0, colour=RED), unit(2, 0, colour=RED, bar=True)]
    out = self.pp(["bar_colour_side", "own_deck_side"]).process(units)
    self.assertEqual(out[0]["bel"], 0)          # tower kept as is
    self.assertEqual(out[1]["bel"], 1)
    self.assertEqual(units[1]["bel"], 0)        # input not mutated

  def test_own_deck_side_moves_red_and_drops_unknown(self):
    pp = self.pp(["own_deck_side"])
    out = pp.process([unit(2, 0, colour=RED, bar=True), unit(4, 0), unit(1, 0), unit(4, 1)])
    self.assertEqual([(u["cls"], u["bel"]) for u in out], [(2, 1), (1, 0), (4, 1)])
    self.assertEqual(pp.stats["own_deck_dropped"], 1)

  def test_own_card_blue_bar_needs_both_cues(self):
    pp = self.pp(["own_card_blue_bar"])
    out = pp.process([unit(3, 1, colour=BLUE, bar=True), unit(3, 1), unit(2, 1, colour=BLUE, bar=True)])
    self.assertEqual([u["bel"] for u in out], [0, 1, 1])

  def test_body_track_vote_only_without_bar(self):
    pp = self.pp(["body_track_class_vote"])
    pp.process([unit(2, 1, body_id=7)])
    pp.process([unit(2, 1, body_id=7)])
    out = pp.process([unit(4, 1, body_id=7), unit(4, 1, body_id=8, bar=True)])
    self.assertEqual([u["cls"] for u in out], [2, 4])

  def test_unknown_rule(self):
    with self.assertRaises(ValueError):
      U.parse_rules("bar_colour_side+nope")

  def test_opp_seen_flip_needs_earlier_opponent_frames(self):
    pp = self.pp(["own_deck_side", "opp_seen_flip"])
    self.assertEqual(pp.process([unit(2, 0)]), [])                 # never seen: dropped
    for _ in range(U.OPP_SEEN_MIN_FRAMES):
      pp.process([unit(2, 1)])                                     # opponent shows a giant
    out = pp.process([unit(2, 0), unit(4, 0)])
    self.assertEqual([(u["cls"], u["bel"]) for u in out], [(2, 1)])  # giant flipped, e-wiz dropped

  def test_live_aliases(self):
    self.assertEqual(U.parse_rules("anchor"), ["own_play_anchor"])
    self.assertIn("own_deck_side", U.parse_rules("anchor_deck"))
    self.assertNotIn("own_deck_flip", U.parse_rules("anchor_deck"))
    self.assertEqual(set(U.LIVE_VARIANTS), set(U.ALIASES))


class OwnPlayAnchorTests(unittest.TestCase):
  def test_new_track_near_own_play_becomes_ours_for_life(self):
    pp = U.UnitPostprocessor(["own_play_anchor"], idx2unit=IDX, own_units=OURS)
    pp.note_own_play("ice-golem", (5, 20), 10.0)
    a = pp.process([unit(3, 1, xy=(5.5, 20.4), body_id=1)], now=10.4)
    self.assertEqual(a[0]["bel"], 0)
    b = pp.process([unit(3, 1, xy=(9.0, 12.0), body_id=1)], now=20.0)   # walked away, much later
    self.assertEqual(b[0]["bel"], 0)

  def test_old_track_wrong_class_or_far_unit_not_anchored(self):
    pp = U.UnitPostprocessor(["own_play_anchor"], idx2unit=IDX, own_units=OURS)
    pp.process([unit(3, 1, xy=(5, 20), body_id=1)], now=5.0)          # existed before our play
    pp.note_own_play("ice-golem", (5, 20), 10.0)
    out = pp.process([unit(3, 1, xy=(5, 20), body_id=1), unit(2, 1, xy=(5, 20), body_id=2),
                      unit(3, 1, xy=(12, 20), body_id=3)], now=10.5)
    self.assertEqual([u["bel"] for u in out], [1, 1, 1])

  def test_play_not_known_before_it_happens(self):
    frames = [{"wall": 9.0, "units": [unit(3, 1, xy=(5, 20), body_id=1)]},
              {"wall": 10.4, "units": [unit(3, 1, xy=(5, 20), body_id=2)]}]
    out = U.apply_variant("own_play_anchor", frames, idx2unit=IDX, team_deck=["ice-golem"],
                          own_plays=[("ice-golem", (5, 20), 10.0)])
    self.assertEqual(out[0]["units"][0]["bel"], 1)    # before the play: untouched
    self.assertEqual(out[1]["units"][0]["bel"], 0)

  def test_reset_forgets_everything(self):
    pp = U.UnitPostprocessor(["own_play_anchor"], idx2unit=IDX, own_units=OURS)
    pp.note_own_play("ice-golem", (5, 20), 10.0)
    pp.process([unit(3, 1, body_id=1)], now=10.2)
    pp.reset()
    out = pp.process([unit(3, 1, body_id=1)], now=10.3)
    self.assertEqual(out[0]["bel"], 1)


if __name__ == "__main__":
  unittest.main()
