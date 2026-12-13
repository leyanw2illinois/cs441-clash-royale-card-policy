"""Unit tests for the play-pipeline flags: blocked slots (live_policy / event backend), argument checks,
loop construction, the merged gesture payload and the WDA client's /actions surface."""
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import live_e2e_support as e2e  # noqa: E402
import pending_play_live as ppl  # noqa: E402

live = e2e.live_module("new")
epb = e2e.backend_module("new")
HAND = ["cannon", "hog-rider", "ice-golem", "fireball"]


class RecordingPolicy:
  """Accepts ``blocked`` only as a keyword so a call without it is visible."""

  def __init__(self, slot_index=1, play=True):
    self.slot_index, self.play, self.calls = slot_index, play, []

  def reset(self):
    pass

  def own_play(self, *args):
    pass

  def decide(self, t, hand, next_card, elixir=None, legal=None, affordable_only=True, **kwargs):
    self.calls.append(kwargs)
    blocked = set(kwargs.get("blocked") or ())
    index = next(k for k in [self.slot_index, 0, 1, 2, 3] if k not in blocked)
    return {"t": t, "p_play": 0.9, "tau": 0.5, "play": self.play, "card": hand[index], "slot_index": index,
            "x": 9, "y": 24, "card_probs": {c: 0.25 for c in hand}, "top_card": hand[self.slot_index],
            "e_opp": 5.0, "history": 0, "reason": "play",
            "x_probabilities": [1 / 18] * 18, "y_probabilities": [1 / 32] * 32}


def backend_with(policy, shield=None):
  backend = epb.EventPolicyBackend(policy, threat_shield=shield)
  backend.observe_tick({"time": 30, "elixir": 7, "cards": ["the-log", *HAND]}, {"unit_infos": []}, 100.0)
  return backend


class TestBackendBlockedSlots(unittest.TestCase):
  def test_no_blocked_slots_means_the_unchanged_call_and_log(self):
    policy = RecordingPolicy()
    backend = backend_with(policy)
    suggestion = backend.suggest()
    self.assertEqual(policy.calls, [{}])                        # no ``blocked`` keyword at all
    self.assertNotIn("blocked_slots", backend.last_decision)
    self.assertEqual(suggestion["slot"], 2)
    backend.blocked_slots = ()
    backend.suggest()
    self.assertEqual(policy.calls[-1], {})

  def test_blocked_slots_are_passed_as_hand_indices_and_logged(self):
    policy = RecordingPolicy(slot_index=1)
    backend = backend_with(policy)
    backend.blocked_slots = (2,)
    suggestion = backend.suggest()
    self.assertEqual(policy.calls[-1], {"blocked": [1]})
    self.assertEqual(backend.last_decision["blocked_slots"], [2])
    self.assertNotEqual(suggestion["slot"], 2)

  def test_threat_shield_play_on_a_blocked_slot_becomes_pass(self):
    shield = SimpleNamespace(decide=lambda hand, elixir, probs, t: {"kind": "play", "card": "hog-rider", "x": 9, "y": 24,
                                                                     "reason": "threat"},
                             reset=lambda: None, observe=lambda *a: None)
    policy = RecordingPolicy(slot_index=0)
    backend = backend_with(policy, shield)
    self.assertEqual(backend.suggest()["slot"], 2)                     # unblocked: the shield's card
    backend.blocked_slots = (2,)
    suggestion = backend.suggest()
    self.assertEqual(backend.last_decision["threat_shield"]["kind"], "pass")
    self.assertTrue(backend.last_decision["threat_shield"]["reason"].startswith("blocked_slot_"))
    self.assertEqual(suggestion["slot"], 1)                            # the model's own (unblocked) card


class TestLivePolicyBlocked(unittest.TestCase):
  def setUp(self):
    root = ROOT.parent / "event_policy"
    if str(root) not in sys.path:
      sys.path.insert(0, str(root))
    try:
      import torch
      import live_policy
    except Exception as exc:                                     # pragma: no cover - environment dependent
      self.skipTest(f"event_policy not importable: {type(exc).__name__}")
    self.torch, self.lp = torch, live_policy
    pol = live_policy.EventPolicyLive.__new__(live_policy.EventPolicyLive)
    pol.tau = 0.5
    probs = [0.1, 0.6, 0.2, 0.1]                               # hog-rider is the favourite
    cells = live_policy.H * live_policy.W
    pol.sample = lambda t, hand, next_card, elixir: {"e_own": 7.0, "e_opp": 5.0, "hist": []}
    pol.forward = lambda d: (0.9, __import__("numpy").array(probs),
                             torch.log_softmax(torch.zeros(4, cells), dim=-1))
    self.pol = pol

  def test_unblocked_call_is_unchanged(self):
    out = self.pol.decide(30.0, HAND, "the-log", elixir=7)
    self.assertEqual((out["card"], out["slot_index"], out["reason"]), ("hog-rider", 1, "play"))
    self.assertNotIn("blocked", out)
    self.assertEqual(self.pol.decide(30.0, HAND, "the-log", elixir=7, blocked=None), out)
    self.assertEqual(self.pol.decide(30.0, HAND, "the-log", elixir=7, blocked=[]), out)

  def test_blocked_index_is_skipped(self):
    out = self.pol.decide(30.0, HAND, "the-log", elixir=7, blocked=[1])
    self.assertEqual((out["card"], out["slot_index"]), ("ice-golem", 2))
    self.assertEqual(out["blocked"], [1])
    self.assertEqual(out["top_card"], "hog-rider")                   # the model's view is logged unchanged

  def test_everything_affordable_blocked(self):
    out = self.pol.decide(30.0, HAND, "the-log", elixir=2, blocked=[2])   # only ice-golem (2) is affordable
    self.assertFalse(out["play"])
    self.assertEqual(out["reason"], "no_affordable_unblocked_card")


class TestArguments(unittest.TestCase):
  BASE = ["--output-dir", "/tmp/x"]

  def event_args(self):
    if not (live.DEFAULT_EVENT_CARD_CKPT.is_file() and live.DEFAULT_EVENT_TIMING_CKPT.is_file()):
      self.skipTest("event checkpoints not present")
    return self.BASE + ["--policy-backend", "event", "--fast-hand-confirmation"]

  def test_new_flags_need_event_backend_and_fast_confirmation(self):
    for flags in (["--nonblocking-confirmation"], ["--early-play-proof"], ["--pipelined-plays"],
                  ["--pending-min-interval", "0.6"], ["--merged-play-gesture", "drag"]):
      with self.subTest(flags=flags), self.assertRaises(ValueError):
        live.parse_args(self.BASE + flags)
      with self.subTest(flags=flags, fast=True), self.assertRaises(ValueError):
        live.parse_args(self.BASE + ["--fast-hand-confirmation"] + flags)

  def test_dependent_flags_need_nonblocking(self):
    base = self.event_args()
    for flags in (["--early-play-proof"], ["--pipelined-plays"], ["--pending-min-interval", "0.6"],
                  ["--merged-play-gesture", "two_touch"]):
      with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "need --nonblocking-confirmation"):
        live.parse_args(base + flags)
    args = live.parse_args(base + ["--nonblocking-confirmation", "--early-play-proof", "--pipelined-plays",
                                   "--pending-min-interval", "0.7", "--merged-play-gesture", "drag"])
    self.assertTrue(args.nonblocking_confirmation and args.early_play_proof and args.pipelined_plays)
    self.assertEqual((args.pending_min_interval, args.merged_play_gesture), (0.7, "drag"))

  def test_arena_looks_and_bad_interval_are_rejected(self):
    base = self.event_args() + ["--nonblocking-confirmation"]
    with self.assertRaisesRegex(ValueError, "event-arena-looks"):
      live.parse_args(base + ["--event-arena-looks"])
    for value in ("0.4", "5.5", "nan", "inf"):
      with self.subTest(value=value), self.assertRaises(ValueError):
        live.parse_args(base + ["--pending-min-interval", value])
    with self.assertRaises(SystemExit):
      with mock.patch("sys.stderr"):
        live.parse_args(base + ["--merged-play-gesture", "swipe"])
    live.parse_args(base + ["--pending-min-interval", "0.5"])

  def test_max_actions_cap_is_unchanged(self):
    with self.assertRaises(ValueError):
      live.parse_args(self.BASE + ["--max-actions", "51"])


class TestLoopConstruction(unittest.TestCase):
  def make(self, **kwargs):
    return live.ResidentBattleLoop(
      client=None, source=None, runtime=None, feedback=None, guard=None, modal_receipt_sha256="a" * 64,
      episode_receipt_sha256="b" * 64, output_dir=Path("/tmp/none"), max_actions=1, max_seconds=5,
      decision_stride=1, allow_full_arena=False, **kwargs)

  def test_default_has_no_pipeline_and_keeps_the_interval(self):
    loop = self.make()
    self.assertIsNone(loop.pipeline)
    self.assertEqual(loop.minimum_action_interval, 0.80)

  def test_pipeline_interval_counts_from_gesture_end(self):
    loop = self.make(nonblocking_confirmation=True)
    self.assertEqual(loop.minimum_action_interval, 0.5)
    self.assertEqual(loop.pipeline.min_interval, 0.5)
    loop = self.make(nonblocking_confirmation=True, pending_min_interval=1.0, early_play_proof=True)
    self.assertEqual((loop.minimum_action_interval, loop.pipeline.early_play_proof), (1.0, True))

  def test_dependent_options_without_nonblocking_are_refused(self):
    for kwargs in (dict(early_play_proof=True), dict(pipelined_plays=True), dict(pending_min_interval=0.6),
                   dict(merged_play_gesture="drag"), dict(pending_coordinator_factory=lambda loop: None)):
      with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
        self.make(**kwargs)
    for value in (0.49, 5.1, math.nan):
      with self.subTest(value=value), self.assertRaises(ValueError):
        self.make(nonblocking_confirmation=True, pending_min_interval=value)
    with self.assertRaises(ValueError):
      self.make(nonblocking_confirmation=True, merged_play_gesture="swipe")


def points_for(slot, x, y, ratio="2.16", width=393, height=852):
  card, arena = live.ResidentBattleLoop._centered_action_points(live.one_action.SafeAction(slot, x, y, 0), ratio)
  return (card[0] * (width - 1), card[1] * (height - 1)), (arena[0] * (width - 1), arena[1] * (height - 1))


def limits_for(slot, min_y=17):
  return ppl.gesture_limits(live.one_action, slot, "2.16", min_y, 393, 852)


def move(x, y, duration=0):
  return {"type": "pointerMove", "duration": duration, "origin": "viewport", "x": x, "y": y}


DOWN, UP = {"type": "pointerDown", "button": 0}, {"type": "pointerUp", "button": 0}


def pause(ms):
  return {"type": "pause", "duration": ms}


def source(actions, ident="f1"):
  return {"type": "pointer", "id": ident, "parameters": {"pointerType": "touch"}, "actions": actions}


class TestMergedGesturePayload(unittest.TestCase):
  def setUp(self):
    self.card, self.arena = points_for(2, 9, 24)
    self.limits = limits_for(2)

  def validate(self, payload, limits=None):
    return ppl.validate_gesture_actions(payload, 393, 852, self.limits if limits is None else limits)

  def test_two_touch_is_two_tick_synchronised_touch_sources(self):
    payload = ppl.merged_gesture_actions("two_touch", self.card, self.arena)
    self.assertEqual([s["id"] for s in payload], ["finger1", "finger2"])
    self.assertTrue(all(s["type"] == "pointer" and s["parameters"] == {"pointerType": "touch"} for s in payload))
    first, second = (s["actions"] for s in payload)
    self.assertEqual(len(first), len(second))
    self.assertEqual([a["type"] for a in first if a["type"] != "pause"], ["pointerMove", "pointerDown", "pointerUp"])
    self.assertEqual([a["type"] for a in second if a["type"] != "pause"], ["pointerMove", "pointerDown", "pointerUp"])
    self.assertEqual((first[0]["x"], first[0]["y"]), self.card)
    self.assertEqual((second[5]["x"], second[5]["y"]), self.arena)
    self.assertEqual(self.validate(payload), {"presses": 2, "total_ms": 250, "gap_ms": ppl.TWO_TOUCH_GAP_MS})

  def test_drag_is_one_source_press_move_release(self):
    payload = ppl.merged_gesture_actions("drag", self.card, self.arena)
    self.assertEqual(len(payload), 1)
    kinds = [a["type"] for a in payload[0]["actions"]]
    self.assertEqual(kinds, ["pointerMove", "pointerDown", "pause", "pointerMove", "pointerUp"])
    self.assertEqual(payload[0]["actions"][3]["duration"], ppl.DRAG_MOVE_MS)
    self.assertEqual(self.validate(payload)["presses"], 1)

  def test_limits_follow_the_two_tap_rules(self):
    for slot in (1, 2, 3, 4):
      for x, y in ((0, 17), (17, 31), (9, 24)):
        card, arena = points_for(slot, x, y)
        for kind in ("two_touch", "drag"):
          with self.subTest(slot=slot, cell=(x, y), kind=kind):
            self.validate(ppl.merged_gesture_actions(kind, card, arena), limits_for(slot))
    card, arena = points_for(2, 9, 16)                                  # row 16: below the live own-half rule
    with self.assertRaisesRegex(ValueError, "arena"):
      self.validate(ppl.merged_gesture_actions("two_touch", card, arena))
    card, arena = points_for(2, 9, 5)                                    # enemy half: only with the full-arena limit
    self.validate(ppl.merged_gesture_actions("two_touch", card, arena), limits_for(2, min_y=0))
    with self.assertRaises(ValueError):
      ppl.gesture_limits(live.one_action, 5, "2.16", 17, 393, 852)

  def test_each_rejection(self):
    good = ppl.merged_gesture_actions("two_touch", self.card, self.arena)
    f1, f2 = good[0]["actions"], good[1]["actions"]
    other_card, _ = points_for(3, 9, 24)
    cases = {
      "no sources": [],
      "three sources": good + [source([pause(0)] * 9, "f3")],
      "mouse source": [{**good[0], "parameters": {"pointerType": "mouse"}}, good[1]],
      "key source": [{"type": "key", "id": "k", "actions": [{"type": "keyDown", "value": "a"}]}],
      "point outside the screen": ppl.merged_gesture_actions("two_touch", (500.0, self.card[1]), self.arena),
      "unequal length": [source(f1[:-1], "f1"), source(f2, "f2")],
      "left pressed": [source([a for a in f1 if a["type"] != "pointerUp"] + [pause(0)], "f1"), source(f2, "f2")],
      "too long": [source([pause(1000)] * 3 + f1[:6], "f1"), source([pause(1000)] * 3 + f2[:6], "f2")],
      "bad duration": [source([move(*self.card, duration=-5)] + f1[1:], "f1"), source(f2, "f2")],
      "press without a move": [source([DOWN, pause(50), UP], "f1")],
      "second press without its own move": [source([move(*self.card), DOWN, pause(50), UP, pause(150), DOWN, pause(50), UP])],
      "card press in another slot": ppl.merged_gesture_actions("two_touch", other_card, self.arena),
      "card press in the arena": ppl.merged_gesture_actions("two_touch", self.arena, self.arena),
      "placement in the hand": ppl.merged_gesture_actions("two_touch", self.card, self.card),
      "placement at the top-left corner": ppl.merged_gesture_actions("two_touch", self.card, (5.0, 5.0)),
      "overlapping presses": [source([move(*self.card), DOWN, pause(100), UP], "f1"),
                              source([move(*self.arena), DOWN, pause(100), UP], "f2")],
      "gap too short": [source([move(*self.card), DOWN, pause(50), UP, pause(100), pause(0), pause(0), pause(50), pause(0)], "f1"),
                        source([pause(0), pause(0), pause(50), pause(0), pause(100), move(*self.arena), DOWN, pause(50), UP], "f2")],
      "two taps on one source": [source([move(*self.card), DOWN, pause(50), UP, pause(150), move(*self.arena), DOWN, pause(50), UP])],
      "tap that moves while pressed": [source([move(*self.card), DOWN, move(*self.card), pause(50), UP, pause(150), pause(0), pause(0), pause(50), pause(0)], "f1"),
                                       source([pause(0), pause(0), pause(0), pause(50), pause(0), pause(150), move(*self.arena), DOWN, pause(0), UP], "f2")],
      "single tap, no drag": [source([move(*self.card), DOWN, pause(50), UP])],
      "drag with two moves": [source([move(*self.card), DOWN, move(*self.arena, 100), move(*self.arena, 100), UP])],
      "drag ending in the hand": [source([move(*self.card), DOWN, pause(50), move(*other_card, 200), UP])],
      "drag starting in the arena": [source([move(*self.arena), DOWN, pause(50), move(*self.arena, 200), UP])],
      "release without press": [source([move(*self.card), UP])],
    }
    expected = {
      "no sources": "one or two pointer sources", "three sources": "one or two pointer sources",
      "mouse source": "only touch", "key source": "only touch", "point outside the screen": "outside the screen",
      "unequal length": "equal length", "left pressed": "leaves a pointer pressed", "too long": "at most 2 s", "bad duration": "durations",
      "press without a move": "preceding pointerMove", "second press without its own move": "preceding pointerMove",
      "card press in another slot": "card press outside", "card press in the arena": "card press outside",
      "placement in the hand": "placement press outside", "placement at the top-left corner": "placement press outside",
      "overlapping presses": "overlap", "gap too short": "gap", "two taps on one source": "two touch sources",
      "tap that moves while pressed": "must not move while pressed", "single tap, no drag": "drag with exactly one move",
      "drag with two moves": "drag with exactly one move", "drag ending in the hand": "drag ends outside",
      "drag starting in the arena": "drag starts outside", "release without press": "released without a press",
    }
    self.assertEqual(set(expected), set(cases))
    for name, payload in cases.items():
      with self.subTest(case=name), self.assertRaisesRegex(ValueError, expected[name]):
        self.validate(payload)
    with self.assertRaisesRegex(ValueError, "limits are required"):
      ppl.validate_gesture_actions(good, 393, 852, None)
    with self.assertRaises(ValueError):
      ppl.merged_gesture_actions("swipe", self.card, self.arena)
    with self.assertRaises(ValueError):
      ppl.merged_gesture_actions("drag", (math.nan, 1.0), self.arena)


class TestClientActionsSurface(unittest.TestCase):
  def setUp(self):
    self.fake = e2e.FakeWDA(n_frames=0)
    self.client = live.RestrictedWDAClient()
    self.client.url = self.fake.api_url
    self.addCleanup(self.close)
    self.card, self.arena = points_for(2, 9, 24)

  def close(self):
    self.client.http.close()
    self.fake.stop()
    self.fake.api.server_close()
    self.fake.mjpeg.server_close()

  def test_actions_request_shape(self):
    payload = ppl.merged_gesture_actions("two_touch", self.card, self.arena)
    with self.assertRaises(live.LiveGateRejected):                    # no session yet
      self.client.perform_actions(payload, limits_for(2))
    self.client.session()
    self.client.perform_actions(payload, limits_for(2))
    self.assertEqual(self.fake.calls[-1], ("POST", "/session/S1/actions", {"actions": payload}))

  def test_invalid_payload_is_refused_before_any_request(self):
    self.client.session()
    before = len(self.fake.calls)
    for payload, limits in (([{"type": "key", "id": "k", "actions": []}], limits_for(2)),
                            (ppl.merged_gesture_actions("two_touch", self.card, self.arena), limits_for(3)),
                            (ppl.merged_gesture_actions("two_touch", self.card, self.arena), None)):
      with self.assertRaisesRegex(live.LiveGateRejected, "refused gesture payload"):
        self.client.perform_actions(payload, limits)
    self.assertEqual([c for c in self.fake.calls[before:] if c[0] == "POST"], [])

  def test_caller_limits_can_only_narrow_the_built_in_ones(self):
    self.client.session()
    before = len(self.fake.calls)
    good = limits_for(2)
    payload = ppl.merged_gesture_actions("two_touch", self.card, self.arena)
    enemy_card, enemy_arena = points_for(2, 9, 5)
    whole = (0.0, 0.0, 392.0, 851.0)
    widened = {
      "arena rows from 0": (ppl.merged_gesture_actions("two_touch", enemy_card, enemy_arena), limits_for(2, min_y=0)),
      "whole-screen card box": (payload, {**good, "card_box": whole}),
      "whole-screen arena box": (payload, {**good, "arena_box": whole}),
      "gap below the minimum": (payload, {**good, "min_gap_ms": 50}),
      "malformed box": (payload, {**good, "card_box": "all"}),
    }
    for name, (gesture, limits) in widened.items():
      with self.subTest(case=name), self.assertRaisesRegex(live.LiveGateRejected, "refused gesture payload"):
        self.client.perform_actions(gesture, limits)
    self.assertEqual([c for c in self.fake.calls[before:] if c[0] == "POST"], [])
    narrower = {**good, "min_gap_ms": 200}                               # stricter than built in: allowed, and applied
    with self.assertRaisesRegex(live.LiveGateRejected, "gap"):
      self.client.perform_actions(payload, narrower)
    self.client.perform_actions(payload, good)
    self.assertEqual(self.fake.calls[-1][1], "/session/S1/actions")

  def test_fake_wda_rejects_a_malformed_body(self):
    self.client.session()
    with self.assertRaises(live.LiveGateRejected):
      self.client._request("POST", "/session/S1/actions", {"actions": "x"})


class TestExecuteRechecks(unittest.TestCase):
  """The send gate is checked again inside ``execute`` (review 2026-11-16, mutation 'execute_may_send_off')."""

  def make(self, **config):
    import time
    import pending_play as pp
    tracker = pp.PendingPlayTracker()
    now = time.monotonic()
    pre = ("the-log", "cannon", "hog-rider", "ice-golem", "fireball")
    self.sent = tracker.register(pp.PendingPlay(
      action_id="a1", slot=2, card="hog-rider", cost=4, pre_cards=pre, pre_elixir=8, decision_frame_id=1,
      decision_captured=now - 1.6, decision_game_time=30, gesture_start=now - 1.4, gesture_end=now - 1.0))
    self.begin = mock.Mock()
    self.fail_play = mock.Mock()
    coordinator = SimpleNamespace(tracker=tracker, begin_cycle=self.begin,
                                  cycle=SimpleNamespace(invalid_reason=None, fail_play=self.fail_play))
    self.client = mock.Mock()
    loop = SimpleNamespace(allow_full_arena=False, last_action_monotonic=now - 1.0, minimum_action_interval=0.5,
                           client=self.client, source=mock.Mock(), guard=mock.Mock(), output_dir=Path("/nonexistent"),
                           actions=1, runtime=SimpleNamespace())
    pipe = ppl.LivePendingPlays(loop, live, ppl.PipelineConfig(**config), mock.Mock(), coordinator)
    tick = SimpleNamespace(info={"cards": ["skeletons", "cannon", "the-log", "ice-golem", "fireball"], "elixir": 6,
                                 "time": 31},
                           captured=SimpleNamespace(frame_id=9, captured_monotonic=now - 0.1, image=None))
    pending = live.PendingAction(action={"slot": 3, "x": 9, "y": 24, "delay": 0}, card="ice-golem", cost=2,
                                 suggestion_id="s" * 64)
    return pipe, pending, tick

  def assert_refused_without_input(self, pipe, pending, tick, fragment):
    with self.assertRaisesRegex(live.LiveGateRejected, fragment):
      pipe.execute(pending, tick, {"ratio": "2.16"})
    self.begin.assert_not_called()
    self.assertEqual(self.client.mock_calls, [])

  def test_early_proof_play_not_accepted_is_refused_inside_execute(self):
    pipe, pending, tick = self.make(early_play_proof=True)
    self.assert_refused_without_input(pipe, pending, tick, "send gate refused after the decision gate: play_not_accepted")

  def test_nonblocking_alone_unsettled_is_refused_inside_execute(self):
    pipe, pending, tick = self.make()
    self.assert_refused_without_input(pipe, pending, tick, "play_unsettled")

  def test_pipelined_send_needs_the_authorised_tick_itself(self):
    import pending_play as pp
    pipe, pending, tick = self.make(pipelined_plays=True)
    empties = [0.0] * 5
    empties[2] = 0.99                                                   # the SENT play's slot (2) reads EMPTY
    pipe.last_read = pp.EvidenceRead(frame_id=9, captured=tick.captured.captured_monotonic, elixir=6,
                                     empty_probability=empties)        # 6 < pre 8: spent on this very tick
    self.assertTrue(pipe._sent_plays_spent(pipe.last_read)[0])
    pipe.authorised_frame = 8                                           # the decision gate authorised another tick
    self.assert_refused_without_input(pipe, pending, tick, "pipelined send refused")
    pipe.authorised_frame = 9                                           # control: the same tick passes this check
    with self.assertRaises(live.LiveGateRejected) as caught:
      pipe.execute(pending, tick, {"ratio": "2.16"})
    self.assertNotIn("pipelined send refused", str(caught.exception))   # it got past the check (stops later: mock app)

  def test_pipelined_without_an_authorised_spent_reading_is_refused_inside_execute(self):
    pipe, pending, tick = self.make(pipelined_plays=True)
    self.assert_refused_without_input(pipe, pending, tick, "pipelined send refused")


if __name__ == "__main__":
  unittest.main()
