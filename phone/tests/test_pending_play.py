"""Unit tests for ios/pending_play.py (pure logic; synthetic read sequences modelled on recorded plays)."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ios"))
import pending_play as pp
from pending_play import EvidenceRead, PendingPlay, PendingPlayTracker

PRE = ("the-log", "cannon", "musketeer", "fireball", "skeletons")       # next, h1..h4
ROT = ["ice-spirit", "the-log", "musketeer", "fireball", "skeletons"]   # after playing slot 1


def play(action_id="a1", slot=1, cost=3, pre_elixir=7, t_dec=100.0, game_time=30, start=100.6, end=101.4,
         pre=PRE, frame=10, new_cost=2, lag=0.0):
  # An out-of-range slot must reach the tracker's own check (register), not fail in this helper.
  card = pre[slot] if 0 <= slot < len(pre) else "out-of-range-slot"
  return PendingPlay(action_id=action_id, slot=slot, card=card, cost=cost, pre_cards=tuple(pre),
                     pre_elixir=pre_elixir, decision_frame_id=frame, decision_captured=t_dec,
                     decision_game_time=game_time, gesture_start=start, gesture_end=end, expected_new_cost=new_cost,
                     lag_margin=lag)


class Seq:
  """Builds reads relative to the end of a play's gesture."""

  def __init__(self, tracker, target):
    self.tracker, self.play, self.frame = tracker, target, target.decision_frame_id
    self.events = []

  def read(self, dt, *, state="empty", elixir=None, others=(1.0, 1.0, 1.0), rotation=None, hand=True,
           other_empty=0.0, action_id=None, played_similarity=None, costs=(2, 4, 4, 1), frame_step=4):
    self.frame += frame_step
    slot = self.play.slot
    empty = [0.0] * 5
    similarity = [1.0] * 4
    it = iter(others)
    for k in (1, 2, 3, 4):
      if k != slot:
        similarity[k - 1] = next(it)
        empty[k] = other_empty
    if state == "empty":
      empty[slot], similarity[slot - 1] = 1.0, 0.0
    elif state == "card":            # the decision-frame card, unselected
      empty[slot], similarity[slot - 1] = 0.0, 0.99
    elif state == "selected":        # raised card: not empty, looks different
      empty[slot], similarity[slot - 1] = 0.0, 0.22
    elif state == "new":             # refilled with the former Next
      empty[slot], similarity[slot - 1] = 0.0, 0.05
    if played_similarity is not None:
      similarity[slot - 1] = played_similarity
    key = action_id or self.play.action_id
    value = EvidenceRead(
      frame_id=self.frame, captured=self.play.gesture_end + dt,
      empty_probability=empty if hand else None, similarity={key: similarity},
      hand_costs=list(costs), hand_cost_confidence=[0.99] * 4, elixir=elixir,
      rotation=({key: {"accepted": True, "cards": list(rotation), "checks": {"exact_hand_rotation": True}}}
                if rotation else {}))
    out = self.tracker.observe(value)
    self.events += out
    return out

  def names(self):
    return [event["event"] for event in self.events]


class TestElixirModel(unittest.TestCase):
  def test_gain_matches_event_policy_tdata(self):
    root = Path(__file__).resolve().parents[2] / "event_policy"
    sys.path.insert(0, str(root))
    try:
      import tdata
    except Exception as exc:      # the policy package needs torch; the formula is still pinned below
      self.skipTest(f"event_policy.tdata not importable here: {type(exc).__name__}")
    finally:
      sys.path.remove(str(root))
    for a, b in ((0, 2.8), (10, 12.5), (118, 123), (119.5, 120.5), (200, 245), (239, 243), (250, 251), (0, 300)):
      self.assertAlmostEqual(pp.elixir_gain(a, b), tdata.gain(a, b), places=9)

  def test_gain_formula(self):
    self.assertAlmostEqual(pp.elixir_gain(0, 2.8), 1.0)
    self.assertAlmostEqual(pp.elixir_gain(120, 122.8), 2.0)
    self.assertAlmostEqual(pp.elixir_gain(240, 242.8), 3.0)
    self.assertAlmostEqual(pp.elixir_gain(118.6, 121.4), (1.4 + 2.8) / 2.8)
    self.assertEqual(pp.elixir_gain(5, 5), 0.0)

  def test_interval_by_cost_and_phase(self):
    p = play(cost=4, pre_elixir=8)
    self.assertEqual(pp.elixir_interval(p, p.decision_captured), (4, 5))
    self.assertEqual(pp.elixir_interval(p, p.decision_captured + 2.9), (4, 6))
    one = play(cost=1, pre_elixir=7)
    self.assertEqual(pp.elixir_interval(one, one.decision_captured + 1.0), (6, 7))
    full = play(cost=2, pre_elixir=10)
    self.assertEqual(pp.elixir_interval(full, full.decision_captured + 1.0), (8, 9))
    capped = play(cost=1, pre_elixir=10)
    self.assertEqual(pp.elixir_interval(capped, capped.decision_captured + 3.0), (9, 10))
    triple = play(cost=2, pre_elixir=5, game_time=250)
    self.assertEqual(pp.elixir_interval(triple, triple.decision_captured + 2.0), (3, 6))
    # the integer timer may lag: 119 s on the decision frame can already be double elixir
    edge = play(cost=2, pre_elixir=5, game_time=119)
    self.assertEqual(pp.elixir_interval(edge, edge.decision_captured + 1.5), (3, 5))


class TestSinglePlay(unittest.TestCase):
  def setUp(self):
    self.tracker = PendingPlayTracker()
    self.play = self.tracker.register(play())
    self.seq = Seq(self.tracker, self.play)

  def test_normal_play_accepts_then_settles(self):
    s = self.seq
    self.assertEqual(s.read(0.30, elixir=None), [])                 # flash: digit hidden (after the lag margin)
    out = s.read(0.55, elixir=4)
    self.assertEqual([e["event"] for e in out], ["play_accepted"])
    self.assertEqual(self.play.state, pp.STATE_ACCEPTED)
    self.assertEqual(self.tracker.unsettled_slots(), (1,))          # accepted is not selectable
    self.assertEqual(s.read(1.10, state="new", elixir=4), [])       # card flying in: solver not ready yet
    self.assertEqual(s.read(1.65, state="new", elixir=5, rotation=ROT), [])
    out = s.read(2.20, state="new", elixir=5, rotation=ROT)
    self.assertEqual([e["event"] for e in out], ["play_settled"])
    self.assertTrue(out[0]["proof"]["accepted_early"])
    self.assertFalse(self.tracker.has_unsettled())
    self.assertEqual(self.tracker.unsettled_slots(), ())

  def test_one_cost_card_is_accepted_without_a_strict_drop(self):
    tracker = PendingPlayTracker()
    target = tracker.register(play(slot=4, cost=1, pre_elixir=7, new_cost=2))
    s = Seq(tracker, target)
    s.read(0.3, elixir=None)
    out = s.read(0.55, elixir=7)                                    # regenerated back to the pre value
    self.assertEqual([e["event"] for e in out], ["play_accepted"])

  def test_elixir_above_interval_after_flash_blocks_early_acceptance_only(self):
    s = self.seq
    s.read(0.05, elixir=7)                                          # old value still shown: flash period, ignored
    self.assertIsNone(self.play.elixir_veto)
    s.read(0.60, elixir=7)                                          # cost 3 from 7: 7 is above [4, 5]
    self.assertIsNotNone(self.play.elixir_veto)
    s.read(1.00, elixir=4)
    self.assertEqual(s.names(), [])
    s.read(1.6, state="new", elixir=4, rotation=ROT)
    s.read(2.1, state="new", elixir=4, rotation=ROT)
    self.assertEqual(s.names(), ["play_settled"])                   # the rotation proof is unaffected
    self.assertFalse(self.play.settled["accepted_early"])

  def test_flash_garbage_below_interval_is_ignored(self):
    s = self.seq
    s.read(0.27, elixir=2)
    s.read(0.32, elixir=1)
    self.assertEqual(s.names(), [])
    self.assertIsNone(self.play.elixir_veto)
    s.read(0.6, elixir=4)
    self.assertEqual(s.names(), ["play_accepted"])

  def test_unreadable_elixir_on_both_reads_does_not_accept(self):
    s = self.seq
    s.read(0.0, elixir=None)
    s.read(0.3, elixir="?")
    self.assertEqual(s.names(), [])
    s.read(0.6, elixir=True)                                        # bool is not a reading
    self.assertEqual(s.names(), [])

  def test_selected_but_not_placed_is_never_accepted_and_fails_at_deadline(self):
    s = self.seq
    for dt in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 3.99):
      s.read(dt, state="selected", elixir=7)
    self.assertEqual(s.names(), [])
    out = s.read(4.01, state="selected", elixir=8)
    self.assertEqual([e["event"] for e in out], ["play_failed"])
    self.assertEqual(out[0]["reason"], "settle_deadline")
    self.assertEqual(out[0]["detail"], "never_accepted")
    self.assertFalse(out[0]["seen_empty"])
    self.assertEqual(self.play.state, pp.STATE_FAILED)

  def test_low_empty_probability_is_not_empty(self):
    s = self.seq
    value = EvidenceRead(frame_id=20, captured=self.play.gesture_end + 0.5, empty_probability=[0, 0.89, 0, 0, 0],
                         similarity={"a1": [0.0, 1, 1, 1]}, elixir=4)
    self.tracker.observe(value)
    value = EvidenceRead(frame_id=24, captured=self.play.gesture_end + 1.0, empty_probability=[0, 0.89, 0, 0, 0],
                         similarity={"a1": [0.0, 1, 1, 1]}, elixir=4)
    self.assertEqual(self.tracker.observe(value), [])
    self.assertFalse(self.play.seen_empty)

  def test_phantom_play_is_accepted_then_stops_when_the_old_card_returns(self):
    # night_20261114/b5_r1_looks/action_009: elixir 4,4,4 with the slot gone, then the Log back in hand, elixir 7
    tracker = PendingPlayTracker()
    target = tracker.register(play(cost=2, pre_elixir=6, new_cost=4))
    s = Seq(tracker, target)
    s.read(0.3, elixir=None)
    s.read(0.6, elixir=4)
    self.assertEqual(s.names(), ["play_accepted"])
    s.read(1.2, elixir=4)
    s.read(1.8, state="card", elixir=5)
    self.assertEqual(s.names(), ["play_accepted"])
    out = s.read(2.4, state="card", elixir=7)
    self.assertEqual([e["event"] for e in out], ["play_failed"])
    self.assertEqual(out[0]["reason"], "slot_shows_old_card_again")
    self.assertEqual(out[0]["detail"], "reverted_after_empty")
    self.assertTrue(out[0]["accepted_early"])
    self.assertEqual(tracker.unsettled_slots(), ())
    self.assertEqual(target.state, pp.STATE_FAILED)

  def test_old_card_before_any_empty_read_is_not_a_revert(self):
    s = self.seq
    s.read(0.0, state="card", elixir=7)
    s.read(0.5, state="card", elixir=7)
    s.read(1.0, state="card", elixir=7)
    self.assertEqual(s.names(), [])                                  # falls to the settle deadline instead

  def test_accepted_but_never_rotated_fails_at_deadline(self):
    s = self.seq
    s.read(0.3, elixir=None)
    s.read(0.55, elixir=4)
    for dt in (1.1, 1.7, 2.3, 2.9, 3.5):
      s.read(dt, state="new", elixir=5)                              # something arrived, never the proven rotation
    out = s.read(4.2, state="new", elixir=5)
    self.assertEqual(out[0]["reason"], "settle_deadline")
    self.assertEqual(out[0]["detail"], "accepted_but_never_rotated")

  def test_greyed_neighbours_still_count_as_unchanged(self):
    s = self.seq
    s.read(0.3, elixir=None, others=(0.72, 0.74, 0.81))
    s.read(0.55, elixir=4, others=(0.72, 0.74, 0.81))
    self.assertEqual(s.names(), ["play_accepted"])

  def test_changed_or_empty_neighbour_is_not_slot_evidence(self):
    s = self.seq
    s.read(0.3, elixir=4, others=(1.0, 0.33, 1.0))                   # a different card in an unaffected slot
    s.read(0.8, elixir=4, others=(1.0, 0.33, 1.0))
    self.assertEqual(s.names(), [])
    s.read(1.0, elixir=4, other_empty=0.25)
    self.assertEqual(s.names(), [])

  def test_fly_in_frame_breaks_the_streak(self):
    s = self.seq
    s.read(0.45, elixir=4)
    s.read(1.08, elixir=4, others=(0.38, -0.16, 0.8))                # new card passing over the other slots
    self.assertEqual(s.names(), [])
    self.assertEqual(self.play.slot_streak, [])

  def test_unreadable_hand_frame_breaks_both_streaks(self):
    s = self.seq
    s.read(0.45, elixir=4)
    s.read(0.8, hand=False, elixir=4)
    s.read(1.0, elixir=4)
    self.assertEqual(s.names(), [])
    s.read(1.6, state="new", rotation=ROT)
    s.read(2.0, state="new", hand=False)
    s.read(2.4, state="new", rotation=ROT)
    self.assertEqual(s.names(), [])
    s.read(2.9, state="new", rotation=ROT)
    self.assertEqual(s.names(), ["play_settled"])

  def test_settle_needs_the_same_hand_on_two_consecutive_reads(self):
    s = self.seq
    other = ["ice-spirit", "the-log", "musketeer", "fireball", "ice-golem"]
    s.read(0.5)                                                      # slot EMPTY after the gesture (settle guard)
    s.read(1.5, state="new", rotation=ROT)
    s.read(2.0, state="new", rotation=other)
    self.assertEqual(s.names(), [])
    s.read(2.5, state="new", rotation=other)
    self.assertEqual(s.names(), ["play_settled"])

  def test_rotation_proof_alone_settles_without_early_acceptance(self):
    s = self.seq
    s.read(0.6, elixir=None)                                         # one EMPTY read: no ACCEPT, unlocks the settle
    s.read(1.5, state="new", elixir=4, rotation=ROT)
    s.read(2.0, state="new", elixir=4, rotation=ROT)
    self.assertEqual(s.names(), ["play_settled"])
    self.assertFalse(self.play.settled["accepted_early"])

  def test_rotation_reads_before_the_gesture_ended_are_not_proof(self):
    # between the touches a selected card can read as the exact rotation (replay: 69/1,461 between frames)
    s = self.seq
    s.read(-0.5, state="selected", rotation=ROT)
    s.read(-0.3, state="selected", rotation=ROT)
    s.read(0.0, state="selected", rotation=ROT)                      # captured exactly at the gesture end
    self.assertEqual(s.names(), [])
    self.assertEqual(self.play.settle_streak, [])
    s.read(0.2)                                                      # slot EMPTY after the gesture (settle guard)
    s.read(0.4, state="new", rotation=ROT)
    s.read(0.9, state="new", rotation=ROT)
    self.assertEqual(s.names(), ["play_settled"])
    self.assertTrue(all(r["captured"] > self.play.gesture_end for r in self.play.settled["reads"]))

  def test_settle_guard_rotation_without_an_empty_slot_never_settles(self):
    # replay 2026-11-16: a stuck selected card passes the unchanged validator on 69 of 1,461 between frames
    s = self.seq
    for dt in (0.3, 0.8, 1.3, 1.8, 2.3, 2.8, 3.3, 3.8):
      s.read(dt, state="selected", rotation=ROT)
    self.assertEqual(s.names(), [])
    self.assertFalse(self.play.seen_empty_after_gesture)
    self.assertEqual(self.play.settle_blocked_reads, 8)
    out = s.read(4.1, state="selected", rotation=ROT)
    self.assertEqual([(e["event"], e["reason"], e["detail"]) for e in out],
                     [("play_failed", "settle_deadline", "never_accepted")])
    self.assertFalse(out[0]["seen_empty_after_gesture"])

  def test_settle_guard_empty_read_before_the_gesture_ended_does_not_count(self):
    s = self.seq
    s.read(-0.3)                                                     # between the touches (after gesture start)
    self.assertTrue(self.play.seen_empty)
    self.assertFalse(self.play.seen_empty_after_gesture)
    s.read(0.5, state="new", rotation=ROT)
    s.read(1.0, state="new", rotation=ROT)
    self.assertEqual(s.names(), [])
    s.read(1.4)                                                      # EMPTY after the gesture: proof may count now
    self.assertTrue(self.play.seen_empty_after_gesture)
    s.read(1.9, state="new", rotation=ROT)
    self.assertEqual(s.names(), [])                                  # the streak restarts after the EMPTY read
    s.read(2.4, state="new", rotation=ROT)
    self.assertEqual(s.names(), ["play_settled"])
    self.assertTrue(all(r["captured"] > self.play.first_empty["captured"] for r in self.play.settled["reads"]))

  def test_deadline_uses_capture_time_and_window_from_gesture_end(self):
    s = self.seq
    s.read(0.5)
    s.read(3.4, state="new", rotation=ROT)
    out = s.read(pp.SETTLE_WINDOW_SECONDS, state="new", rotation=ROT)       # captured exactly at the limit
    self.assertEqual([e["event"] for e in out], ["play_settled"])
    tracker = PendingPlayTracker()
    target = tracker.register(play())
    s = Seq(tracker, target)
    s.read(0.5)
    s.read(3.6, state="new", rotation=ROT)
    out = s.read(pp.SETTLE_WINDOW_SECONDS + 0.001, state="new", rotation=ROT)
    self.assertEqual(out[0]["event"], "play_failed")

  def test_replayed_pre_gesture_and_same_instant_frames_are_not_evidence(self):
    tracker, target = self.tracker, self.play
    pre = EvidenceRead(frame_id=11, captured=target.gesture_start - 0.01, empty_probability=[0, 1, 0, 0, 0],
                       similarity={"a1": [0, 1, 1, 1]}, elixir=4)
    self.assertEqual(tracker.observe(pre), [])
    self.assertEqual(target.reads, 0)
    old_frame = EvidenceRead(frame_id=10, captured=target.gesture_end + 0.5, empty_probability=[0, 1, 0, 0, 0],
                             similarity={"a1": [0, 1, 1, 1]}, elixir=4)
    self.assertEqual(tracker.observe(old_frame), [])
    first = EvidenceRead(frame_id=20, captured=target.gesture_end + 0.5, empty_probability=[0, 1, 0, 0, 0],
                         similarity={"a1": [0, 1, 1, 1]}, elixir=4)
    self.assertEqual(tracker.observe(first), [])
    self.assertEqual(tracker.observe(first), [])                             # same frame id again
    twin = EvidenceRead(frame_id=21, captured=target.gesture_end + 0.52, empty_probability=[0, 1, 0, 0, 0],
                        similarity={"a1": [0, 1, 1, 1]}, elixir=4)
    self.assertEqual(tracker.observe(twin), [])                              # 20 ms later: not independent
    third = EvidenceRead(frame_id=30, captured=target.gesture_end + 0.9, empty_probability=[0, 1, 0, 0, 0],
                         similarity={"a1": [0, 1, 1, 1]}, elixir=4)
    self.assertEqual([e["event"] for e in tracker.observe(third)], ["play_accepted"])

  def test_malformed_reads_never_count(self):
    target = self.play
    for kwargs in (
      dict(empty_probability=[1, 1, 1, 1]), dict(empty_probability="1" * 5), dict(similarity={"a1": [1, 1, 1]}),
      dict(similarity={}), dict(empty_probability=[0, float("nan"), 0, 0, 0]),
    ):
      base = dict(frame_id=target.decision_frame_id + 5 + target.reads * 3, captured=target.gesture_end + 0.4 + 0.3 * target.reads,
                  empty_probability=[0, 1, 0, 0, 0], similarity={"a1": [0, 1, 1, 1]}, elixir=4)
      base.update(kwargs)
      self.assertEqual(self.tracker.observe(EvidenceRead(**base)), [])
      self.assertEqual(target.slot_streak, [])
    self.assertEqual(self.tracker.observe(EvidenceRead(frame_id="x", captured=target.gesture_end + 3)), [])
    self.assertEqual(self.tracker.observe(EvidenceRead(frame_id=99, captured=float("nan"))), [])

  def test_fail_all_marks_every_unsettled_play(self):
    out = self.tracker.fail_all("battle_ended", frame_id=5)
    self.assertEqual([(e["event"], e["reason"]) for e in out], [("play_failed", "battle_ended")])
    self.assertFalse(self.tracker.has_unsettled())


class TestSendGate(unittest.TestCase):
  def test_registration_rules(self):
    tracker = PendingPlayTracker()
    tracker.register(play("a1", slot=1))
    with self.assertRaises(ValueError):
      tracker.register(play("a1", slot=2))
    with self.assertRaises(ValueError):
      tracker.register(play("a2", slot=1))
    tracker.register(play("a2", slot=2, start=101.9, end=102.3, t_dec=101.5))
    with self.assertRaises(ValueError):
      tracker.register(play("a3", slot=3, start=103, end=103.3, t_dec=102.5))
    for bad in (dict(slot=0), dict(slot=5), dict(cost=0), dict(pre_elixir=None), dict(end=float("inf")),
                dict(start=101.5, end=101.4), dict(t_dec=100.7)):
      with self.subTest(bad=bad), self.assertRaises(ValueError):
        PendingPlayTracker().register(play(**bad))
    with self.assertRaises(ValueError):
      PendingPlayTracker().register(play(pre=PRE[:4]))

  def test_may_send_by_mode(self):
    tracker = PendingPlayTracker()
    self.assertEqual(tracker.may_send(50.0, early_proof=False, pipelined=False), (True, None))
    target = tracker.register(play())
    end = target.gesture_end
    self.assertEqual(tracker.may_send(end + 0.2, early_proof=True, pipelined=True), (False, "minimum_action_interval"))
    self.assertEqual(tracker.may_send(end + 0.2, early_proof=True, pipelined=True, min_interval=0.1), (True, None))
    self.assertEqual(tracker.may_send(end + 0.6, early_proof=False, pipelined=False), (False, "play_unsettled"))
    self.assertEqual(tracker.may_send(end + 0.6, early_proof=True, pipelined=False), (False, "play_not_accepted"))
    self.assertEqual(tracker.may_send(end + 0.6, early_proof=False, pipelined=True), (True, None))
    s = Seq(tracker, target)
    s.read(0.3)
    s.read(0.55, elixir=4)
    self.assertEqual(target.state, pp.STATE_ACCEPTED)
    self.assertEqual(tracker.may_send(end + 0.6, early_proof=True, pipelined=False), (True, None))
    self.assertEqual(tracker.may_send(end + 0.6, early_proof=False, pipelined=False), (False, "play_unsettled"))
    self.assertEqual(tracker.may_send(end + 3.1, early_proof=True, pipelined=True), (False, "pending_settle_overdue"))
    tracker.register(play("a2", slot=2, t_dec=end + 0.5, start=end + 1.0, end=end + 1.4))
    self.assertEqual(tracker.may_send(end + 2.2, early_proof=True, pipelined=True), (False, "two_plays_unsettled"))

  def test_tick_elixir_plausibility(self):
    tracker = PendingPlayTracker()
    self.assertTrue(tracker.tick_elixir_plausible(EvidenceRead(frame_id=1, captured=1.0, elixir=None))[0])
    target = tracker.register(play(cost=3, pre_elixir=7))
    end = target.gesture_end
    cases = ((0.1, 4, "elixir_flash_period"), (0.6, None, "elixir_unreadable"), (0.6, 7, "elixir_outside_expected_interval"),
             (0.6, 2, "elixir_outside_expected_interval"), (0.6, 4, "plausible"), (0.6, 5, "plausible"), (0.6, 4.5, "elixir_unreadable"))
    for dt, elixir, reason in cases:
      ok, proof = tracker.tick_elixir_plausible(EvidenceRead(frame_id=50, captured=end + dt, elixir=elixir))
      self.assertEqual(proof["reason"], reason, (dt, elixir))
      self.assertEqual(ok, reason == "plausible")


class TestPipelinedSentRule(unittest.TestCase):
  """--pipelined-plays: a second play while the first is SENT needs, on the same read, the played slot EMPTY and the
  elixir strictly below every value possible had the first play not happened (review 2026-11-16)."""

  @staticmethod
  def read(target, value, *, empty=True, dt=0.6, frame=50):
    empties = [0.0] * 5
    empties[target.slot] = 0.99 if empty else 0.05
    return EvidenceRead(frame_id=frame, captured=target.gesture_end + dt, elixir=value, empty_probability=empties)

  def check(self, cost, pre, *, empty=True, lag=0.0):
    tracker = PendingPlayTracker()
    target = tracker.register(play(cost=cost, pre_elixir=pre, lag=lag))
    out = {}
    for value in range(0, 11):
      ok, proof = tracker.sent_plays_evidence(self.read(target, value, empty=empty))
      out[value] = (ok, proof["reason"])
    return tracker, target, out

  def test_one_cost_at_every_elixir_value(self):
    for pre in range(1, 11):
      with self.subTest(pre=pre):
        _tracker, _target, out = self.check(1, pre)
        self.assertEqual([value for value, (ok, _r) in out.items() if ok], list(range(0, pre)))
        self.assertEqual(out[pre], (False, "elixir_not_below_unplayed_values"))   # e.g. cost 1 at 5 shows 5: wait

  def test_costs_two_to_four(self):
    for cost in (2, 3, 4):
      for pre in range(cost, 11):
        with self.subTest(cost=cost, pre=pre):
          _tracker, _target, out = self.check(cost, pre)
          self.assertTrue(all(out[value][0] for value in range(pre - cost, pre)))
          self.assertFalse(any(out[value][0] for value in range(pre, 11)))

  def test_misread_digit_alone_no_longer_passes(self):
    # pre 7, cost 3, NOT placed (slot shows the card, not EMPTY); OCR misreads 7 as 5 on one frame
    for cost in (1, 2, 3, 4):
      with self.subTest(cost=cost):
        _tracker, _target, out = self.check(cost, 7, empty=False)
        self.assertFalse(any(ok for ok, _r in out.values()))
        self.assertEqual(out[5], (False, "played_slot_not_empty"))

  def test_empty_slot_without_the_elixir_drop_does_not_pass(self):
    _tracker, target, out = self.check(2, 6)
    for value in (6, 7, 8):
      self.assertEqual(out[value], (False, "elixir_not_below_unplayed_values"))
    self.assertTrue(out[4][0] and out[5][0])                               # both together pass

  def test_unreadable_flash_counting_rules_and_accepted(self):
    tracker, target, _out = self.check(2, 6)
    ok, proof = tracker.sent_plays_evidence(self.read(target, None))
    self.assertFalse(ok)                                                    # unreadable never authorises
    self.assertEqual(proof["reason"], "elixir_unreadable")
    for bad in (4.5, True, "x", float("nan")):
      self.assertFalse(tracker.sent_plays_evidence(self.read(target, bad))[0], bad)
    ok, proof = tracker.sent_plays_evidence(self.read(target, 3, dt=0.2))
    self.assertEqual((ok, proof["reason"]), (False, "elixir_flash_period"))
    ok, proof = tracker.sent_plays_evidence(self.read(target, 3, dt=0.0))  # exactly at the gesture end
    self.assertEqual((ok, proof["reason"]), (False, "read_not_after_gesture"))
    # drag play: an EMPTY read inside the lag margin does not count either
    tracker2, drag, _out = self.check(2, 6, lag=pp.STREAM_LAG_MARGIN_SECONDS)
    ok, proof = tracker2.sent_plays_evidence(self.read(drag, 3, dt=0.2))
    self.assertEqual((ok, proof["reason"]), (False, "read_not_after_gesture"))
    self.assertTrue(tracker2.sent_plays_evidence(self.read(drag, 3, dt=0.6))[0])
    s = Seq(tracker, target)
    s.read(0.3)
    s.read(0.6, elixir=4)
    self.assertEqual(target.state, pp.STATE_ACCEPTED)
    self.assertEqual(tracker.sent_plays_evidence(self.read(target, 9, dt=0.9, frame=99)), (True, {"reason": "no_sent_play"}))


class TestStreamLagMargin(unittest.TestCase):
  """Review 2026-11-16 (demo_settle_on_stale_empty.py): ``captured`` is the Mac's decode time.  A frame decoded
  20 ms after the gesture request returned showed the slot EMPTY (stale content from mid-gesture); the drop was
  rejected and two reads of the raised card passed the rotation validator -> SETTLED with nothing placed."""

  lag = pp.STREAM_LAG_MARGIN_SECONDS      # the demo is a drag play (only a drag can show the slot EMPTY mid-gesture)

  def test_reviewer_demo_now_ends_failed(self):
    pre = ("the-log", "cannon", "hog-rider", "ice-golem", "fireball")
    rotated = ["skeletons", "cannon", "the-log", "ice-golem", "fireball"]
    tracker = PendingPlayTracker()
    target = tracker.register(PendingPlay(action_id="a1", slot=2, card="hog-rider", cost=4, pre_cards=pre, pre_elixir=8,
                                          decision_frame_id=10, decision_captured=99.5, decision_game_time=30,
                                          gesture_start=99.8, gesture_end=100.0, lag_margin=self.lag))

    def read(fid, captured, slot_empty, rotation_ok, sim_own):
      empties = [0.001] * 5
      empties[2] = slot_empty
      sims = [0.95, sim_own, 0.95, 0.95]
      rotation = {"a1": {"accepted": True, "cards": rotated, "checks": {"exact_hand_rotation": True}}} if rotation_ok else {}
      return EvidenceRead(frame_id=fid, captured=captured, empty_probability=empties, similarity={"a1": sims},
                          elixir=None, rotation=rotation)
    events = []
    events += tracker.observe(read(11, 100.02, 0.95, False, 0.0))   # stale content: slot looks empty (mid-drag)
    events += tracker.observe(read(12, 100.40, 0.10, True, 0.40))   # card back, raised; validator false positive
    events += tracker.observe(read(13, 100.70, 0.10, True, 0.40))
    self.assertEqual(events, [])
    self.assertFalse(target.seen_empty_after_gesture)
    self.assertEqual(target.settle_blocked_reads, 2)
    out = tracker.observe(read(14, 104.01, 0.10, True, 0.40))
    self.assertEqual([(e["event"], e["reason"]) for e in out], [("play_failed", "settle_deadline")])
    self.assertEqual(target.state, pp.STATE_FAILED)

  def test_reads_inside_the_margin_never_count_as_accept_reads(self):
    tracker = PendingPlayTracker()
    target = tracker.register(play(lag=pp.STREAM_LAG_MARGIN_SECONDS))
    s = Seq(tracker, target)
    s.read(0.05, elixir=4)
    s.read(0.20, elixir=4)                                          # both EMPTY with a plausible value, inside margin
    self.assertEqual(s.names(), [])
    self.assertEqual(target.slot_streak, [])
    s.read(pp.STREAM_LAG_MARGIN_SECONDS, elixir=4)                  # exactly at the margin: counts
    s.read(0.55, elixir=4)
    self.assertEqual(s.names(), ["play_accepted"])

  def test_two_touch_counterpart_selected_frames_never_read_empty(self):
    # Two taps / two_touch: between the touches the card is only SELECTED (raised), and selected frames never read
    # EMPTY (0 of 1,461 recorded between frames at p >= 0.2).  The same lagging frame therefore shows the raised card:
    # no EMPTY sighting, the validator's false positives cannot count, the play fails at the deadline (margin 0).
    pre = ("the-log", "cannon", "hog-rider", "ice-golem", "fireball")
    rotated = ["skeletons", "cannon", "the-log", "ice-golem", "fireball"]
    tracker = PendingPlayTracker()
    target = tracker.register(PendingPlay(action_id="a1", slot=2, card="hog-rider", cost=4, pre_cards=pre, pre_elixir=8,
                                          decision_frame_id=10, decision_captured=99.5, decision_game_time=30,
                                          gesture_start=99.8, gesture_end=100.0))
    self.assertEqual(target.lag_margin, 0.0)
    events = []
    for fid, captured, rotation_ok in ((11, 100.02, False), (12, 100.40, True), (13, 100.70, True)):
      empties = [0.001] * 5
      empties[2] = 0.10                                             # selected (raised) card: not EMPTY
      events += tracker.observe(EvidenceRead(
        frame_id=fid, captured=captured, empty_probability=empties, similarity={"a1": [0.95, 0.40, 0.95, 0.95]},
        rotation={"a1": {"accepted": True, "cards": rotated, "checks": {"exact_hand_rotation": True}}} if rotation_ok else {}))
    self.assertEqual(events, [])
    self.assertFalse(target.seen_empty_after_gesture)
    out = tracker.observe(EvidenceRead(frame_id=14, captured=104.01, empty_probability=[0.001, 0.001, 0.1, 0.001, 0.001],
                                       similarity={"a1": [0.95, 0.40, 0.95, 0.95]}))
    self.assertEqual([(e["event"], e["reason"]) for e in out], [("play_failed", "settle_deadline")])

  def test_without_the_margin_a_stale_empty_frame_would_settle(self):
    # Documents why drag plays get the margin: the reviewer's sequence with margin 0 settles (needs an EMPTY frame
    # mid-gesture, which only a drag can produce).
    tracker = PendingPlayTracker()
    target = tracker.register(play(slot=2, lag=0.0))
    s = Seq(tracker, target)
    s.read(0.02)
    s.read(0.40, state="selected", rotation=["ice-spirit", "cannon", "the-log", "fireball", "skeletons"])
    s.read(0.70, state="selected", rotation=["ice-spirit", "cannon", "the-log", "fireball", "skeletons"])
    self.assertEqual(s.names(), ["play_settled"])
    tracker = PendingPlayTracker()
    target = tracker.register(play(slot=2, lag=pp.STREAM_LAG_MARGIN_SECONDS))
    s = Seq(tracker, target)
    s.read(0.02)
    s.read(0.40, state="selected", rotation=["ice-spirit", "cannon", "the-log", "fireball", "skeletons"])
    s.read(0.70, state="selected", rotation=["ice-spirit", "cannon", "the-log", "fireball", "skeletons"])
    self.assertEqual(s.names(), [])

  def test_bad_lag_margin_is_refused(self):
    for bad in (-0.1, float("nan"), 3.0):
      with self.subTest(bad=bad), self.assertRaises(ValueError):
        PendingPlayTracker().register(play(lag=bad))

  def test_settle_needs_a_non_empty_played_slot_at_the_proof_reads(self):
    tracker = PendingPlayTracker()
    target = tracker.register(play())
    s = Seq(tracker, target)
    s.read(0.3)
    s.read(1.5, state="empty", rotation=ROT)                         # validator verdict while the slot reads EMPTY
    s.read(2.0, state="empty", rotation=ROT)
    self.assertNotIn("play_settled", s.names())
    self.assertEqual(target.settle_blocked_slot_content, 2)


class TestRefillRespectsTheLagMargin(unittest.TestCase):
  def test_drag_play_empty_only_inside_the_margin_is_not_a_slot_refill(self):
    for lag, expect_refill in ((pp.STREAM_LAG_MARGIN_SECONDS, False), (0.0, True)):
      with self.subTest(lag=lag):
        tracker = PendingPlayTracker()
        p1 = tracker.register(play("a1", slot=1, cost=3, pre_elixir=7, new_cost=2, lag=lag))
        end = p1.gesture_end
        tracker.register(play("a2", slot=2, cost=4, pre_elixir=5, pre=("ice-spirit", "the-log", "musketeer", "fireball",
                                                                          "skeletons"),
                              t_dec=end + 0.02, start=end + 0.03, end=end + 0.04, frame=11))
        for frame, dt, e1, s1 in ((12, 0.10, 1.0, 0.0), (13, 0.20, 1.0, 0.0),        # EMPTY only inside the margin
                                  (14, 0.60, 0.0, 0.05), (15, 0.90, 0.0, 0.05)):     # then a different card, badge 2
          tracker.observe(EvidenceRead(frame_id=frame, captured=end + dt, empty_probability=[0, e1, 0, 0, 0],
                                       similarity={"a1": [s1, 1, 1, 1], "a2": [s1, 1, 1, 1]},
                                       hand_costs=[2, 4, 4, 1], hand_cost_confidence=[0.99] * 4))
        self.assertEqual(p1.slot_rotated is not None, expect_refill)


class TestProofAfterGesture(unittest.TestCase):
  """Review 2026-11-16, mutation 'proof_after_gesture_off': a rotation read of a LATER play captured before (or
  inside the lag margin after) that later play's gesture end must not settle the earlier play."""

  def test_later_plays_proof_before_its_gesture_end_is_not_proof(self):
    for lag in (0.0, pp.STREAM_LAG_MARGIN_SECONDS):
      with self.subTest(lag=lag):
        self.check(lag)

  def check(self, lag):
    tracker = PendingPlayTracker()
    p1 = tracker.register(play("a1", slot=1, cost=3, pre_elixir=7, new_cost=2))
    end = p1.gesture_end
    after1 = ("ice-spirit", "the-log", "musketeer", "fireball", "skeletons")
    both = ["hog-rider", "the-log", "ice-spirit", "fireball", "skeletons"]
    for frame, dt in ((12, 0.3), (14, 0.6)):                        # a1's slot EMPTY after its gesture
      tracker.observe(EvidenceRead(frame_id=frame, captured=end + dt, empty_probability=[0, 1, 0, 0, 0],
                                   similarity={"a1": [0.0, 1, 1, 1]}, elixir=4))
    p2 = tracker.register(play("a2", slot=2, cost=4, pre_elixir=5, pre=after1, t_dec=end + 0.7, start=end + 1.0,
                               end=end + 1.6, frame=20, new_cost=1, lag=lag))
    self.assertTrue(p1.seen_empty_after_gesture)
    # between a2's touches and inside its lag margin: hand reads as the joint rotation (a1 refilled, slot 2 too)
    reads = [(24, 1.2), (26, 1.45), (27, 1.6)]                     # up to exactly a2's gesture end
    if lag:
      reads.append((28, 1.6 + lag - 0.01))                         # drag: also inside a2's lag margin
    for frame, dt in reads:
      out = tracker.observe(EvidenceRead(
        frame_id=frame, captured=end + dt, empty_probability=[0.0] * 5,
        similarity={"a1": [0.05, 0.3, 1.0, 1.0], "a2": [0.2, 0.22, 1.0, 1.0]}, hand_costs=[2, 1, 4, 1],
        hand_cost_confidence=[0.99] * 4, rotation={"a2": {"accepted": True, "cards": both}}))
      self.assertEqual(out, [], dt)
    self.assertEqual((p1.state, p2.state), (pp.STATE_ACCEPTED, pp.STATE_SENT))   # never SETTLED
    self.assertEqual(p1.settle_streak, [])


class TestOverlappingPlays(unittest.TestCase):
  """Two plays in flight (2026-11-07 demo: refills follow play order, each about 1.2-1.5 s after its play)."""

  def setUp(self):
    self.tracker = PendingPlayTracker()
    self.p1 = self.tracker.register(play("a1", slot=1, cost=3, pre_elixir=7, new_cost=2))
    end = self.p1.gesture_end
    self.after1 = ("ice-spirit", "the-log", "musketeer", "fireball", "skeletons")
    self.both = ["hog-rider", "the-log", "ice-spirit", "fireball", "skeletons"]
    self.p2 = self.tracker.register(play("a2", slot=2, cost=4, pre_elixir=5, pre=self.after1, t_dec=end + 0.55,
                                         start=end + 1.2, end=end + 1.9, frame=20, new_cost=1))
    self.end1, self.end2 = end, end + 1.9

  def read(self, t, *, e1, e2, s1, s2, frame, elixir=None, rot1=None, rot2=None, costs=(2, 1, 4, 1)):
    empty = [0.0, e1, e2, 0.0, 0.0]
    value = EvidenceRead(
      frame_id=frame, captured=self.end1 + t, empty_probability=empty,
      similarity={"a1": [s1, 0.3, 1.0, 1.0], "a2": [0.2, s2, 1.0, 1.0]}, hand_costs=list(costs),
      hand_cost_confidence=[0.99] * 4, elixir=elixir,
      rotation={k: {"accepted": True, "cards": v} for k, v in (("a1", rot1), ("a2", rot2)) if v})
    return self.tracker.observe(value)

  def test_exempt_slots_and_extended_window(self):
    self.assertEqual(self.p2.exempt_slots, (1,))
    self.assertAlmostEqual(self.p1.own_deadline, self.end1 + 4.0)
    self.assertAlmostEqual(self.p1.full_deadline, self.end2 + 4.0)
    self.assertAlmostEqual(self.p2.full_deadline, self.end2 + 4.0)

  def test_joint_hand_settles_both_in_play_order(self):
    # a1's own empty phase, before a2's decision frame (frame 20 at +0.55 s): a slot-level refill
    # needs "seen EMPTY, then non-empty" (handoff (a), overlap rule), so the empty reads must exist.
    out = self.read(0.26, e1=1.0, e2=0.0, s1=0.0, s2=1.0, frame=12) + \
        self.read(0.45, e1=1.0, e2=0.0, s1=0.0, s2=1.0, frame=14, elixir=4)
    self.assertEqual([(e["event"], e["action_id"]) for e in out], [("play_accepted", "a1")])
    self.assertEqual(self.read(2.2, e1=0.0, e2=1.0, s1=0.05, s2=0.0, frame=30), [])     # slot 1 refilled, slot 2 empty
    out = self.read(2.55, e1=0.0, e2=1.0, s1=0.05, s2=0.0, frame=34, elixir=1)
    self.assertEqual([(e["event"], e["action_id"]) for e in out], [("play_accepted", "a2")])  # empty x2, elixir 1 in [1, 2]
    self.assertIsNotNone(self.p1.slot_rotated)
    self.assertEqual(self.p2.state, pp.STATE_ACCEPTED)
    self.assertEqual(self.read(3.4, e1=0.0, e2=0.0, s1=0.05, s2=0.1, frame=40, rot2=self.both), [])
    out = self.read(3.95, e1=0.0, e2=0.0, s1=0.05, s2=0.1, frame=44, rot2=self.both)
    self.assertEqual([(e["event"], e["action_id"]) for e in out], [("play_settled", "a1"), ("play_settled", "a2")])
    self.assertEqual(out[0]["proof"]["reads"][0]["proof_of"], "a2")
    self.assertFalse(self.tracker.has_unsettled())

  def test_first_play_can_settle_alone_before_the_second_slot_empties(self):
    tracker = PendingPlayTracker()
    p1 = tracker.register(play("a1"))
    end = p1.gesture_end
    empty = EvidenceRead(frame_id=15, captured=end + 0.5, empty_probability=[0, 1, 0, 0, 0],
                         similarity={"a1": [0.0, 1, 1, 1]})
    self.assertEqual(tracker.observe(empty), [])
    one = EvidenceRead(frame_id=20, captured=end + 1.5, empty_probability=[0] * 5, similarity={"a1": [0.05, 1, 1, 1]},
                       rotation={"a1": {"accepted": True, "cards": ROT}})
    self.assertEqual(tracker.observe(one), [])
    tracker.register(play("a2", slot=2, cost=4, pre_elixir=5, pre=tuple(ROT), t_dec=end + 1.5, start=end + 1.8, end=end + 2.4, frame=20))
    two = EvidenceRead(frame_id=30, captured=end + 2.45, empty_probability=[0] * 5, similarity={"a1": [0.05, 1, 1, 1], "a2": [1, 1, 1, 1]},
                       rotation={"a1": {"accepted": True, "cards": ROT}})
    out = tracker.observe(two)
    self.assertEqual([(e["event"], e["action_id"]) for e in out], [("play_settled", "a1")])
    self.assertEqual(tracker.unsettled_slots(), (2,))

  def test_first_slot_never_refilled_fails_in_its_own_window(self):
    for t, frame in ((2.0, 30), (2.6, 34), (3.2, 38), (3.8, 42)):
      self.assertEqual(self.read(t, e1=1.0, e2=1.0, s1=0.0, s2=0.0, frame=frame), [])
    out = self.read(4.05, e1=1.0, e2=1.0, s1=0.0, s2=0.0, frame=46)
    self.assertEqual([(e["event"], e["action_id"], e["reason"]) for e in out],
                     [("play_failed", "a1", "slot_not_refilled_in_own_window")])

  def test_refill_with_wrong_cost_badge_is_not_slot_rotation(self):
    self.read(2.0, e1=1.0, e2=1.0, s1=0.0, s2=0.0, frame=30)
    self.read(2.5, e1=0.0, e2=1.0, s1=0.05, s2=0.0, frame=34, costs=(4, 1, 4, 1))
    self.read(3.0, e1=0.0, e2=1.0, s1=0.05, s2=0.0, frame=38, costs=(4, 1, 4, 1))
    self.assertIsNone(self.p1.slot_rotated)

  def test_first_play_refilled_but_joint_proof_missing_fails_at_extended_deadline(self):
    self.read(2.0, e1=1.0, e2=1.0, s1=0.0, s2=0.0, frame=30)
    self.read(2.5, e1=0.0, e2=1.0, s1=0.05, s2=0.0, frame=34)
    self.read(3.0, e1=0.0, e2=1.0, s1=0.05, s2=0.0, frame=38)
    self.assertIsNotNone(self.p1.slot_rotated)
    self.assertEqual(self.read(4.5, e1=0.0, e2=0.0, s1=0.05, s2=0.1, frame=42), [])     # past a1's own window: allowed
    out = self.read(1.9 + 4.01, e1=0.0, e2=0.0, s1=0.05, s2=0.1, frame=46)
    self.assertEqual([(e["event"], e["action_id"], e["reason"]) for e in out], [("play_failed", "a1", "settle_deadline")])

  def test_refill_without_an_earlier_empty_read_is_not_slot_rotation(self):
    self.read(2.0, e1=0.0, e2=1.0, s1=0.05, s2=0.0, frame=30)
    self.read(2.5, e1=0.0, e2=1.0, s1=0.05, s2=0.0, frame=34)
    self.assertIsNone(self.p1.slot_rotated)
    out = self.read(4.05, e1=0.0, e2=1.0, s1=0.05, s2=0.0, frame=38)
    self.assertEqual([(e["event"], e["action_id"], e["reason"]) for e in out],
                     [("play_failed", "a1", "slot_not_refilled_in_own_window")])

  def test_elixir_after_second_gesture_is_not_attributed_to_the_first_play(self):
    out = self.read(1.95, e1=1.0, e2=1.0, s1=0.0, s2=0.0, frame=30, elixir=7)
    self.assertEqual(out, [])
    self.assertIsNone(self.p1.elixir_veto)


class TestGameEnd(unittest.TestCase):
  """Battle end with an unsettled play: the caller calls ``fail_all`` and stops (raise, not a clean finish)."""

  def test_game_end_fails_accepted_and_sent_plays_but_not_settled_ones(self):
    tracker = PendingPlayTracker()
    first = tracker.register(play("a1", slot=1))
    s = Seq(tracker, first)
    s.read(0.5)
    s.read(1.5, state="new", rotation=ROT)
    s.read(2.0, state="new", rotation=ROT)
    self.assertEqual(first.state, pp.STATE_SETTLED)
    second = tracker.register(play("a2", slot=2, pre=tuple(ROT), t_dec=first.gesture_end + 2.0,
                                   start=first.gesture_end + 2.3, end=first.gesture_end + 2.6, frame=40))
    s2 = Seq(tracker, second)
    s2.read(0.3, elixir=None)
    s2.read(0.55, elixir=4)
    self.assertEqual(second.state, pp.STATE_ACCEPTED)
    out = tracker.fail_all("battle_ended_with_unsettled_play", frame_id=99)
    self.assertEqual([(e["event"], e["action_id"], e["reason"]) for e in out],
                     [("play_failed", "a2", "battle_ended_with_unsettled_play")])
    self.assertEqual(second.state, pp.STATE_FAILED)
    self.assertEqual(first.state, pp.STATE_SETTLED)                # a settled play is never re-opened
    self.assertFalse(tracker.has_unsettled())
    # nothing after the end can settle the failed play
    self.assertEqual(s2.read(1.5, state="new", rotation=["hog-rider", "the-log", "ice-spirit", "fireball", "skeletons"]), [])
    self.assertEqual(second.state, pp.STATE_FAILED)
    self.assertEqual(tracker.fail_all("battle_ended_with_unsettled_play"), [])

  def test_game_end_with_two_unsettled_plays_fails_both(self):
    tracker = PendingPlayTracker()
    first = tracker.register(play("a1", slot=1))
    tracker.register(play("a2", slot=2, t_dec=first.gesture_end + 0.5, start=first.gesture_end + 0.8,
                          end=first.gesture_end + 1.1, frame=20))
    out = tracker.fail_all("battle_ended_with_unsettled_play")
    self.assertEqual(sorted(e["action_id"] for e in out), ["a1", "a2"])
    self.assertEqual(tracker.unsettled_slots(), ())


if __name__ == "__main__":
  unittest.main()
