"""confirm_play accepts exactly the proof rows the live verifier accepted (2026-11-15 fix).

The resident loop's FastHandStreak runs with require_fresh=False, so a rotation read whose processing took
longer than 1 s is still proof.  confirm_play used to demand fresh=True on top, which stopped runs with
"lost continuity" after a correctly confirmed play.  Everything else confirm_play requires is unchanged.
"""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ios"))
from verified_deck_cycle import CORRECTION_SCHEMA, DEFAULT_COSTS, VerifiedDeckCycle

INITIAL = ["cannon", "skeletons", "hog-rider", "ice-golem", "fireball"]
CHECKS = {
  "recognized_hand_margin": True, "five_unique_known_cards": True, "played_slot_matches_original_next": True,
  "other_slots_unchanged": True, "next_card_changed": True, "all_four_costs_match": True,
  "all_four_costs_confident": True, "no_empty_portrait": True, "exact_hand_rotation": True,
}


def correction(cards):
  return {
    "schema": CORRECTION_SCHEMA, "accepted": True, "reason": "accepted", "cards": list(cards),
    "score_margin": 4.0, "hand_score_margin": 4.0, "min_margin": 2.0, "min_cost_confidence": .50,
    "hand_costs": [DEFAULT_COSTS[card] for card in cards[1:]], "hand_cost_confidence": [.99] * 4,
    "raw_empty_probability": [.0001] * 5,
  }


def live_rows(pre, slot, frames=(10, 14), ages=(1104.2, 310.0), next_card="musketeer"):
  """Rows shaped like the runner's own fast proof (FastHandStreak(require_fresh=False))."""
  hand = list(pre[1:])
  hand[slot - 1] = pre[0]
  rows = []
  for index, (frame, age) in enumerate(zip(frames, ages)):
    rows.append({
      "frame_id": frame, "ready": False, "verification_usable": True,
      "verification_source": "fast_hand_rotation", "cards": [next_card, *hand], "elixir": 5,
      "checks": dict(CHECKS), "stable_confirmation_frames": index + 1,
      "fast_hand_evidence": {
        "accepted": True, "reason": "recognized_rotation_and_costs", "frame_id": frame,
        "frame_age_ms": age, "independent": True, "fresh": age <= 1000.0, "freshness_required": False,
        "stable_confirmation_frames": index + 1,
      },
    })
  return rows


class TestSlowReadConfirmation(unittest.TestCase):
  def setUp(self):
    self.cycle = VerifiedDeckCycle()
    self.cycle.reset("episode-a")
    self.cycle.observe_strict(correction(INITIAL), episode_id="episode-a", frame_id=1)

  def confirm(self, rows, pre=INITIAL, slot=2, action_id="action-1", **overrides):
    started = self.cycle.begin_play(action_id, slot, pre, episode_id="episode-a")
    self.assertTrue(started["accepted"])
    kwargs = dict(episode_id="episode-a", taps_sent=2, placement_confirmed=True, card_consumed_confirmed=True)
    kwargs.update(overrides)
    return self.cycle.confirm_play(action_id, slot, pre, rows, **kwargs)

  def test_slow_first_or_second_read_now_confirms(self):
    for ages in ((1104.2, 310.0), (310.0, 1630.5), (1200.0, 1900.0)):
      with self.subTest(ages=ages):
        self.setUp()
        rows = live_rows(INITIAL, 2, ages=ages)
        self.assertTrue(any(row["fast_hand_evidence"]["fresh"] is False for row in rows))
        result = self.confirm(rows)
        self.assertTrue(result["accepted"], result)
        self.assertEqual(result["reason"], "confirmed_cycle_advanced")
        self.assertEqual(self.cycle.hand, ("skeletons", "cannon", "ice-golem", "fireball"))
        self.assertEqual(self.cycle.confirmed_plays, 1)

  def test_row_without_the_runner_marker_keeps_the_fresh_requirement(self):
    for marker in ("missing", True, None, "False", 0):
      with self.subTest(marker=marker):
        self.setUp()
        rows = live_rows(INITIAL, 2)
        for row in rows:
          if marker == "missing":
            del row["fast_hand_evidence"]["freshness_required"]
          else:
            row["fast_hand_evidence"]["freshness_required"] = marker
        result = self.confirm(rows)
        self.assertFalse(result["accepted"])
        self.assertIsNotNone(self.cycle.invalid_reason)

  def test_invalid_frame_age_still_fails_closed(self):
    for age in (None, -1.0, float("nan"), float("inf"), "slow", True):
      with self.subTest(age=age):
        self.setUp()
        rows = live_rows(INITIAL, 2)
        rows[0]["fast_hand_evidence"]["frame_age_ms"] = age
        self.assertFalse(self.confirm(rows)["accepted"])

  def test_wrong_order_and_duplicate_frames_still_fail(self):
    for frames in ((14, 10), (10, 10), (1, 2), (0, 1)):
      with self.subTest(frames=frames):
        self.setUp()
        result = self.confirm(live_rows(INITIAL, 2, frames=frames))
        self.assertFalse(result["accepted"])
        self.assertEqual(self.cycle.confirmed_plays, 0)

  def test_not_independent_or_not_accepted_row_still_fails(self):
    for key, value in (("independent", False), ("accepted", False)):
      with self.subTest(key=key):
        self.setUp()
        rows = live_rows(INITIAL, 2)
        rows[1]["fast_hand_evidence"][key] = value
        self.assertFalse(self.confirm(rows)["accepted"])

  def test_rotation_mismatch_still_fails(self):
    mutations = {
      "wrong card in the played slot": lambda rows: rows[1]["cards"].__setitem__(2, "the-log"),
      "other slot changed": lambda rows: rows[1]["cards"].__setitem__(4, "ice-spirit"),
      "exact rotation check false": lambda rows: rows[1]["checks"].__setitem__("exact_hand_rotation", False),
      "one fast check false": lambda rows: rows[0]["checks"].__setitem__("all_four_costs_match", False),
      "row not usable": lambda rows: rows[0].__setitem__("verification_usable", False),
    }
    for name, mutate in mutations.items():
      with self.subTest(name=name):
        self.setUp()
        rows = live_rows(INITIAL, 2)
        mutate(rows)
        self.assertFalse(self.confirm(rows)["accepted"])

  def test_single_proof_or_broken_streak_still_fails(self):
    rows = live_rows(INITIAL, 2)
    self.assertFalse(self.confirm(rows[:1])["accepted"])
    self.setUp()
    rows = live_rows(INITIAL, 2, frames=(10, 18))
    bad = copy.deepcopy(rows[0])
    bad.update(frame_id=14, verification_usable=False)
    self.assertFalse(self.confirm([rows[0], bad, rows[1]])["accepted"])

  def test_different_rows_than_first_confirmation_are_a_contradiction(self):
    rows = live_rows(INITIAL, 2)
    first = self.confirm(rows)
    self.assertTrue(first["accepted"])
    again = self.cycle.confirm_play("action-1", 2, INITIAL, rows, episode_id="episode-a", taps_sent=2,
                                    placement_confirmed=True, card_consumed_confirmed=True)
    self.assertEqual(again["reason"], "duplicate_confirmation_ignored")
    other = live_rows(INITIAL, 2, frames=(30, 34))
    conflict = self.cycle.confirm_play("action-1", 2, INITIAL, other, episode_id="episode-a", taps_sent=2,
                                       placement_confirmed=True, card_consumed_confirmed=True)
    self.assertFalse(conflict["accepted"])
    self.assertEqual(self.cycle.invalid_reason, "conflicting_duplicate_confirmation")

  def test_binding_requirements_unchanged(self):
    for overrides in ({"taps_sent": 1}, {"placement_confirmed": False}, {"card_consumed_confirmed": False}):
      with self.subTest(overrides=overrides):
        self.setUp()
        self.assertFalse(self.confirm(live_rows(INITIAL, 2), **overrides)["accepted"])


if __name__ == "__main__":
  unittest.main()
