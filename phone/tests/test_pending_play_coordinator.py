"""PendingPlayCoordinator: tracker + verified cycle + corrector context glue (no models, no phone)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ios"))
import pending_play as pp
from pending_play_coordinator import CoordinatorRefused, PendingPlayCoordinator
from training_camp_fast_confirm import validate_fast_rotation
from verified_deck_cycle import DEFAULT_COSTS, VerifiedDeckCycle

EP = "ep"
HAND = ("skeletons", "hog-rider", "ice-golem", "fireball")
QUEUE = ("cannon", "musketeer", "the-log", "ice-spirit")
PRE_A = ["cannon", *HAND]                                                # A: slot 2 (hog-rider)
AFTER_A = ["skeletons", "cannon", "ice-golem", "fireball"]
PRE_B = ["musketeer", *AFTER_A]                                          # B: slot 4 (fireball)
AFTER_B = ["skeletons", "cannon", "ice-golem", "musketeer"]


class FakeCorrector:
  def __init__(self, cycle):
    self.verified_cycle = cycle
    self.pending_frame_context = None
    self.contexts = []
    self.expected_hand = None

  def set_pending_frame_context(self, **context):
    self.pending_frame_context = context
    self.contexts.append(context)

  def clear_pending_frame_context(self):
    self.pending_frame_context = None

  def set_expected_hand(self, cards):
    self.expected_hand = list(cards)


def raw(cards, empty_slots=(), reason="accepted"):
  empty = [0.001] * 5
  for slot in empty_slots:
    empty[slot] = 0.99
  return {"schema": "katacr.known_deck_card_correction/v1", "accepted": reason == "accepted", "reason": reason,
          "cards": list(cards), "hand_costs": [DEFAULT_COSTS[c] for c in cards[1:]], "hand_cost_confidence": [.99] * 4,
          "raw_empty_probability": empty, "hand_score_margin": 5.0, "min_margin": 2.0, "min_cost_confidence": .5}


def info(cards, *, empty_slots=(), elixir=4, partial=True, next_known=True):
  correction = {"reason": "accepted_pending_partial_hand" if partial else "pending_unaffected_slots_changed",
                "pending_raw_correction": raw(cards, empty_slots, "raw_empty_card" if empty_slots else "accepted"),
                "pending_partial_hand": {"next_known": next_known}}
  return {"time": 50, "elixir": elixir, "card_correction": correction}


def cycle_with_queue(queue=QUEUE):
  cycle = VerifiedDeckCycle()
  cycle.reset(EP)
  cycle.hand, cycle.queue = HAND, tuple(queue)
  return cycle


class Harness:
  def __init__(self, queue=QUEUE):
    self.cycle = cycle_with_queue(queue)
    self.corrector = FakeCorrector(self.cycle)
    self.similarity = {}
    self.coord = PendingPlayCoordinator(
      self.corrector, episode_id=EP, ratio="2.16", rotation_validator=validate_fast_rotation,
      similarity_fn=lambda before, after, ratio: self.similarity[(before, after)])
    self.frame = 10

  def register(self, action_id, slot, pre, *, t_dec, start, end, cost):
    return self.coord.register_play(
      action_id=action_id, slot=slot, card=pre[slot], cost=cost, pre_cards=pre, pre_elixir=7,
      decision_image=f"dec-{action_id}", decision_frame_id=self.frame, decision_captured=t_dec, decision_game_time=30,
      gesture_start=start, gesture_end=end, expected_new_cost=DEFAULT_COSTS[pre[0]])

  def tick(self, t, sims, frame_info):
    self.frame += 4
    image = f"img-{self.frame}"
    for action_id, values in sims.items():
      self.similarity[(f"dec-{action_id}", image)] = values
    context = self.coord.prepare_frame(image, self.frame)
    read = self.coord.evidence(self.frame, t, frame_info)
    usable = self.coord.tick_usable(read, frame_info)
    self.coord.finish_frame()
    out = self.coord.observe(read)
    return context, read, usable, out


class TestCoordinator(unittest.TestCase):
  def test_inert_without_pending_play(self):
    h = Harness()
    self.assertIsNone(h.coord.prepare_frame("img", 1))
    self.assertIsNone(h.corrector.pending_frame_context)

  def test_single_play_accepts_settles_and_confirms_the_cycle(self):
    h = Harness(queue=("cannon", None, None, None))
    out = h.register("A", 2, PRE_A, t_dec=100.0, start=100.5, end=101.0, cost=4)
    self.assertEqual(out["event"], "play_sent")
    self.assertEqual(h.cycle.pending["action_id"], "A")
    sims = {"A": [1.0, 0.0, 1.0, 1.0]}
    context, read, usable, res = h.tick(101.3, sims, info(PRE_A, empty_slots=(2,), elixir=None))
    self.assertEqual(context["projected_cards"], ["hog-rider", *AFTER_A])     # Next unknown: played card as placeholder
    self.assertFalse(context["next_known"])
    self.assertEqual(context["blocked_slots"], (2,))
    self.assertIsNone(h.corrector.pending_frame_context)                     # cleared after the frame
    _c, read, usable, res = h.tick(101.6, sims, info(PRE_A, empty_slots=(2,), elixir=3, next_known=False))
    self.assertEqual([e["event"] for e in res["events"]], ["play_accepted"])
    self.assertEqual(usable, (False, "projected_next_unknown_observation_only"))
    rotated = ["musketeer", *AFTER_A]
    h.tick(102.4, sims, info(rotated))
    _c, _r, _u, res = h.tick(102.9, sims, info(rotated))
    self.assertEqual([e["event"] for e in res["events"]], ["play_settled"])
    self.assertEqual(res["cycle"][0]["proof"]["reason"], "confirmed_cycle_advanced")
    self.assertEqual(h.cycle.hand, tuple(AFTER_A))
    self.assertEqual(h.corrector.expected_hand, AFTER_A)
    self.assertIsNone(res["fatal"])
    self.assertIsNone(h.coord.prepare_frame("img-x", 99))                    # inert again

  def test_unplaced_play_fails_closed_and_invalidates_the_cycle(self):
    h = Harness()
    h.register("A", 2, PRE_A, t_dec=100.0, start=100.5, end=101.0, cost=4)
    sims = {"A": [1.0, 0.25, 1.0, 1.0]}
    for t in (101.3, 101.9, 102.5, 103.1, 103.7, 104.3, 104.9):
      _c, _r, _u, res = h.tick(t, sims, info(PRE_A, elixir=7))
      self.assertIsNone(res["fatal"])
    _c, _r, _u, res = h.tick(105.2, sims, info(PRE_A, elixir=8))
    self.assertEqual(res["fatal"]["reason"], "settle_deadline")
    self.assertFalse(h.cycle.snapshot()["valid"])
    with self.assertRaises(CoordinatorRefused):
      h.register("B", 1, PRE_A, t_dec=106.0, start=106.5, end=107.0, cost=1)

  def test_cycle_refusal_sends_nothing(self):
    h = Harness()
    with self.assertRaises(CoordinatorRefused):
      h.register("A", 2, ["musketeer", *HAND], t_dec=100.0, start=100.5, end=101.0, cost=4)
    self.assertFalse(h.coord.tracker.plays)

  def test_overlapping_plays_settle_together_and_confirm_both(self):
    h = Harness()
    h.register("A", 2, PRE_A, t_dec=100.0, start=100.5, end=101.0, cost=4)
    sims_a = {"A": [1.0, 0.0, 1.0, 1.0]}
    h.tick(101.26, sims_a, info(PRE_A, empty_slots=(2,)))
    _c, _r, _u, res = h.tick(101.5, sims_a, info(PRE_A, empty_slots=(2,), elixir=3))
    self.assertEqual([e["event"] for e in res["events"]], ["play_accepted"])
    self.assertEqual(h.coord.tracker.may_send(101.6, early_proof=True, pipelined=False), (True, None))
    h.register("B", 4, PRE_B, t_dec=101.5, start=101.7, end=102.0, cost=4)
    self.assertEqual(h.cycle.pending_overlap["action_id"], "B")
    sims = {"A": [1.0, 0.0, 1.0, 0.0], "B": [1.0, 0.0, 1.0, 0.0]}
    context, _r, _u, _res = h.tick(102.1, sims, info(PRE_A, empty_slots=(2, 4)))
    self.assertEqual(context["blocked_slots"], (2, 4))
    self.assertEqual(context["projected_cards"], ["the-log", *AFTER_B])
    sims = {"A": [1.0, 0.05, 1.0, 0.0], "B": [1.0, 0.05, 1.0, 0.0]}
    h.tick(102.4, sims, info(["the-log", "skeletons", "cannon", "ice-golem", "fireball"], empty_slots=(4,)))
    h.tick(102.8, sims, info(["the-log", "skeletons", "cannon", "ice-golem", "fireball"], empty_slots=(4,)))
    self.assertIsNotNone(h.coord.tracker.get("A").slot_rotated)
    both = ["the-log", *AFTER_B]
    sims = {"A": [1.0, 0.05, 1.0, 0.05], "B": [1.0, 0.9, 1.0, 0.05]}
    h.tick(103.4, sims, info(both))
    _c, _r, _u, res = h.tick(103.9, sims, info(both))
    self.assertEqual([(e["event"], e["action_id"]) for e in res["events"]], [("play_settled", "A"), ("play_settled", "B")])
    self.assertEqual(res["cycle"][0]["action_ids"], ["A", "B"])
    self.assertEqual(h.cycle.hand, tuple(AFTER_B))
    self.assertIsNone(h.cycle.pending)
    self.assertIsNone(res["fatal"])

  def test_end_battle_with_unsettled_play_is_fatal(self):
    h = Harness()
    h.register("A", 2, PRE_A, t_dec=100.0, start=100.5, end=101.0, cost=4)
    res = h.coord.end_battle()
    self.assertEqual(res["fatal"]["kind"], "battle_ended_with_unsettled_play")
    self.assertEqual([e["event"] for e in res["events"]], ["play_failed"])
    self.assertFalse(h.cycle.snapshot()["valid"])

  def test_third_play_is_refused(self):
    h = Harness()
    h.register("A", 2, PRE_A, t_dec=100.0, start=100.5, end=101.0, cost=4)
    h.register("B", 4, PRE_B, t_dec=101.0, start=101.6, end=101.9, cost=4)
    with self.assertRaises(CoordinatorRefused):
      h.register("C", 1, ["the-log", *AFTER_B], t_dec=102.0, start=102.5, end=102.8, cost=1)


if __name__ == "__main__":
  unittest.main()
