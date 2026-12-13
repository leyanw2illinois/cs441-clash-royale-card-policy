"""Opt-in event-policy backend of the live runner (ios/event_policy_backend.py, --policy-backend event).

The backend must (a) keep the suggestion contract of the StARformer backend so every existing gate still applies,
(b) answer "wait" as None, (c) never touch the device, and (d) stay off unless explicitly selected."""
import ast
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ios"))
import event_policy_backend as epb  # noqa: E402

SCRIPT = ROOT / "ios/training_camp_live.py"
SPEC = importlib.util.spec_from_file_location("training_camp_live_for_event_backend", SCRIPT)
live = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = live
SPEC.loader.exec_module(live)

HAND = ["cannon", "hog-rider", "ice-golem", "fireball"]


class FakePolicy:
  def __init__(self, play=True, card="hog-rider", x=3, y=20):
    self.play, self.card, self.x, self.y = play, card, x, y
    self.own, self.opp, self.calls, self.resets = [], [], [], 0

  def reset(self):
    self.own, self.opp = [], []
    self.resets += 1

  def own_play(self, t, card, x, y):
    self.own.append((t, card, x, y))

  def opp_play(self, t, card, x, y):
    self.opp.append((t, card, x, y))

  def decide(self, t, hand, next_card, elixir=None, legal=None, affordable_only=True):
    self.calls.append({"t": t, "hand": list(hand), "next": next_card, "elixir": elixir,
                       "mask": None if legal is None else legal(self.card)})
    probs = {c: (0.7 if c == self.card else 0.1) for c in hand}
    return {"t": t, "p_play": 0.4 if self.play else 0.05, "tau": 0.1256, "play": self.play, "card": self.card,
            "slot_index": list(hand).index(self.card), "x": self.x, "y": self.y, "card_probs": probs,
            "top_card": self.card, "e_own": float(elixir), "e_opp": 5.0, "history": 0,
            "reason": "play" if self.play else "timing_below_threshold",
            "x_probabilities": [1.0 / 18] * 18, "y_probabilities": [1.0 / 32] * 32}


class FakeDetector:
  def __init__(self, plays):
    self.plays, self.seen = list(plays), []

  def update(self, t, cls, bel, xy=None):
    self.seen.append((t, list(cls), list(bel)))
    out, self.plays = self.plays, []
    return out


def info(time_s=30, elixir=7, cards=("the-log",) + tuple(HAND)):
  return {"time": time_s, "elixir": elixir, "cards": list(cards)}


class TestGameClock(unittest.TestCase):
  def test_running_minimum_gives_subsecond_time(self):
    clock = epb.GameClock()
    self.assertAlmostEqual(clock.observe(100.9, 30), 30.0)      # first frame: nothing better is known
    self.assertAlmostEqual(clock.observe(101.05, 31), 31.0)     # timer just ticked: offset tightens to 70.05
    self.assertAlmostEqual(clock.game_time(101.55), 31.5)
    self.assertAlmostEqual(clock.observe(101.9, 31), 31.85)     # later frames of the same second keep the offset

  def test_requires_a_frame(self):
    with self.assertRaises(RuntimeError):
      epb.GameClock().game_time(1.0)


class TestBackendContract(unittest.TestCase):
  def test_play_maps_hand_index_to_slot_and_keeps_contract(self):
    backend = epb.EventPolicyBackend(FakePolicy(card="hog-rider", x=3, y=20))
    backend.add_observation({}, None, 0.0); backend.add_observation({}, None, 0.0)
    self.assertEqual(backend.history_steps, 2)
    backend.observe_tick(info(), {"unit_infos": []}, 500.0)
    s = backend.suggest()
    self.assertEqual((s["slot"], s["x"], s["y"], s["delay"]), (2, 3, 20, 0))   # info["cards"][2] == "hog-rider"
    self.assertEqual(info()["cards"][s["slot"]], "hog-rider")
    self.assertTrue(s["safe_own_half"])
    self.assertEqual(len(s["spatial_statistics"]["x_probabilities"]), 18)
    self.assertEqual(len(s["spatial_statistics"]["y_probabilities"]), 32)
    self.assertEqual(len(s["spatial_statistics"]["slot_probabilities"]), 4)
    call = backend.policy.calls[-1]
    self.assertEqual((call["hand"], call["next"], call["elixir"]), (HAND, "the-log", 7))

  def test_wait_is_none_but_logged(self):
    backend = epb.EventPolicyBackend(FakePolicy(play=False))
    backend.observe_tick(info(), {"unit_infos": []}, 500.0)
    self.assertIsNone(backend.suggest())
    self.assertEqual(backend.last_decision["reason"], "timing_below_threshold")
    self.assertFalse(backend.last_decision["play"])

  def test_no_tick_no_suggestion(self):
    self.assertIsNone(epb.EventPolicyBackend(FakePolicy()).suggest())

  def test_legal_mask_matches_the_own_half_gate(self):
    backend = epb.EventPolicyBackend(FakePolicy(), min_own_y=17, enemy_half_cards=("fireball",))
    troop, spell = backend._legal("hog-rider"), backend._legal("fireball")
    self.assertFalse(troop[:17].any()); self.assertTrue(troop[17:].all())
    self.assertTrue(spell.all())
    self.assertTrue(epb.EventPolicyBackend(FakePolicy(), allow_full_arena=True)._legal("hog-rider").all())

  def test_own_and_opponent_plays_reach_the_policy_with_match_time(self):
    det = FakeDetector([(29.2, "giant", (8.6, 1.2)), (29.4, "goblin-barrel", None), (29.5, "balloon", (40.0, -3.0))])
    backend = epb.EventPolicyBackend(FakePolicy(), opp_detector=det)
    units = [{"cls": 5, "bel": 1, "xy": [8.6, 1.2]}, {"cls": 7, "bel": 0, "xy": [3.0, 20.0]},
             {"cls": None, "bel": 1, "xy": [1, 1]}, {"cls": 9, "bel": 1, "xy": None}]
    backend.observe_tick(info(time_s=30), {"unit_infos": units}, 500.0)
    self.assertEqual(det.seen[0][1:], ([5, 7], [1, 0]))                 # malformed units are dropped
    self.assertEqual(backend.policy.opp, [(29.2, "giant", 8, 1), (29.4, "goblin-barrel", 8, 8), (29.5, "balloon", 17, 0)])
    backend.note_own_play("hog-rider", (3, 20), 502.5)                   # 2.5 s after the frame that read 30 s
    self.assertEqual(backend.policy.own, [(32.5, "hog-rider", 3, 20)])

  def test_without_detector_only_own_plays_are_known(self):
    backend = epb.EventPolicyBackend(FakePolicy(), opp_detector=None)
    backend.observe_tick(info(time_s=30), {"unit_infos": [{"cls": 5, "bel": 1, "xy": [8.0, 1.0]}]}, 500.0)
    self.assertEqual(backend.policy.opp, [])
    self.assertEqual(live.parse_args([]).event_opp_plays, "detector")
    self.assertEqual(live.parse_args(["--event-opp-plays", "detector+presence"]).event_opp_plays, "detector+presence")

  def test_reset_episode_clears_everything(self):
    backend = epb.EventPolicyBackend(FakePolicy())
    backend.add_observation({}, None, 0.0)
    backend.observe_tick(info(), {"unit_infos": []}, 500.0)
    backend.suggest()
    backend.reset_episode()
    self.assertEqual(backend.history_steps, 0)
    self.assertIsNone(backend.last_decision)
    self.assertIsNone(backend.suggest())
    self.assertEqual(backend.policy.resets, 1)
    with self.assertRaises(RuntimeError):
      backend.note_own_play("cannon", (8, 21), 1.0)                      # no clock before the first frame

  def test_prewarm_runs_one_forward_pass(self):
    backend = epb.EventPolicyBackend(FakePolicy(play=False))
    self.assertTrue(backend.event_prewarm())
    self.assertEqual(len(backend.policy.calls), 1)

  def test_source_contains_no_device_control_call_path(self):
    tree = ast.parse((ROOT / "ios/event_policy_backend.py").read_text())
    forbidden = {"tap", "tap_rel", "tap_px", "tap_points", "drag", "launch", "activate", "home", "session", "_req"}
    found = {n.func.attr for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in forbidden}
    self.assertEqual(found, set())
    imports = {alias.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for alias in n.names}
    self.assertFalse({"WDAClient", "WDAController", "RestrictedWDAClient", "requests", "urllib"} & imports)


class TestOppDetectorWithPositions(unittest.TestCase):
  def test_reports_where_the_unit_was_first_seen(self):
    sys.path.insert(0, str(ROOT / "ios/server_training"))
    import opp_features as of
    names = sorted(of.U)
    det = epb.make_opp_detector(names)
    giant = names.index("giant")
    plays = []
    det.update(0.0, np.array([], np.int64), np.array([], np.int64), np.zeros((0, 2), np.float32))
    for k in range(6):                                            # the giant walks down from (8, 1)
      plays += det.update(1.0 + 0.4 * k, np.array([giant]), np.array([1]), np.array([[8.0, 1.0 + 0.3 * k]], np.float32))
    self.assertEqual(len(plays), 1)
    t0, card, pos = plays[0]
    self.assertEqual(card, "giant")
    self.assertAlmostEqual(t0, 1.0)
    self.assertEqual(pos, (8.0, 1.0))                             # first sighting, not where it is when confirmed


class TestArenaOnlyLooks(unittest.TestCase):
  NAMES = ["king-tower", "giant", "skeleton", "bar", "hog-rider"]

  def test_raw_boxes_feed_only_the_opponent_feed(self):
    det = FakeDetector([])
    backend = epb.EventPolicyBackend(FakePolicy(), opp_detector=det)
    self.assertEqual(backend.observe_boxes(np.zeros((0, 8)), self.NAMES, 500.0), 0)   # no clock yet: ignored
    backend.observe_tick(info(time_s=30), {"unit_infos": []}, 500.0)
    det.plays = [(31.0, "giant", (8.0, 3.0))]                      # what the feed will report on the next look
    boxes = np.array([
      [240, 150, 280, 200, 1, 0.9, 1, 1],      # enemy giant
      [100, 500, 120, 530, 2, 0.9, 2, 1],      # "enemy" skeleton: our own deck card -> ignored in raw looks
      [300, 600, 330, 640, 3, 0.9, 4, 0],      # our hog rider
      [240, 140, 280, 150, 4, 0.9, 3, 1],      # a bar (kept, the feed itself skips non-units)
      [400, 300, 420, 330, 5, 0.3, 1, 1],      # low confidence
    ], np.float32)
    n = backend.observe_boxes(boxes, self.NAMES, 501.0, own_cards=("skeletons", "hog-rider"))
    self.assertEqual(n, 1)
    t, cls, bel = det.seen[-1]
    self.assertAlmostEqual(t, 31.0)
    self.assertEqual((cls, bel), ([1, 4, 3], [1, 0, 1]))
    self.assertEqual(backend.policy.opp, [(31.0, "giant", 8, 3)])
    self.assertEqual(backend.arena_only_looks, 1)
    self.assertEqual(backend.history_steps, 0)                     # not a policy observation

  def test_runtime_hook_is_off_by_default_and_never_raises(self):
    runtime = object.__new__(live.LiveModelRuntime)
    runtime.policy = epb.EventPolicyBackend(FakePolicy())
    captured = type("C", (), {"image": np.zeros((10, 10, 3), np.uint8), "captured_monotonic": 1.0})()
    self.assertIsNone(runtime.observe_arena_only(captured))        # flag not set
    runtime.event_arena_looks = True
    runtime.sar = None                                             # perception missing: must be swallowed
    out = runtime.observe_arena_only(captured)
    self.assertIn("error", out)
    self.assertEqual(runtime.arena_look_errors, 1)
    runtime.policy = object()                                      # StARformer backend: nothing to do
    self.assertIsNone(runtime.observe_arena_only(captured))

  def test_flag_needs_the_event_backend(self):
    with self.assertRaises(ValueError):
      live.parse_args(["--event-arena-looks"])
    self.assertFalse(live.parse_args([]).event_arena_looks)


class TestPresenceFallback(unittest.TestCase):
  def setUp(self):
    sys.path.insert(0, str(ROOT / "ios/server_training"))
    import opp_features as of
    self.names = sorted(of.U)
    self.giant, self.hog = self.names.index("giant"), self.names.index("hog-rider")

  def look(self, feed, t, units):
    cls = np.array([u[0] for u in units], np.int64); bel = np.array([u[1] for u in units], np.int64)
    xy = np.array([u[2] for u in units], np.float32).reshape(-1, 2)
    return feed.update(t, cls, bel, xy)

  def test_unit_first_seen_on_our_half_is_reported_only_with_the_fallback(self):
    for presence, expected in ((False, 0), (True, 1)):
      feed = epb.OppFeed(self.names, presence=presence)
      self.look(feed, 0.0, [])
      plays = []
      for k in range(6):                                  # a giant that is already across the bridge when first seen
        plays += self.look(feed, 10.0 + 0.7 * k, [(self.giant, 1, [3.0, 19.0 + 0.4 * k])])
      self.assertEqual(len(plays), expected)
      if presence:
        t0, card, pos = plays[0]
        self.assertEqual((card, pos), ("giant", (3.0, 19.0)))
        self.assertAlmostEqual(t0, 10.0)                  # time and cell of the first sighting
        self.assertEqual(feed.sources["presence"], 1)

  def test_no_duplicate_when_the_detector_confirms_the_same_play_later(self):
    feed = epb.OppFeed(self.names, presence=True)
    self.look(feed, 0.0, [])
    plays = []
    for k in range(8):                                    # seen on the enemy half: fallback at look 3, detector at look 3+
      plays += self.look(feed, 5.0 + 0.4 * k, [(self.giant, 1, [8.0, 2.0 + 0.3 * k])])
    self.assertEqual([p[1] for p in plays], ["giant"])
    self.assertEqual(feed.sources["detector"] + feed.sources["presence"], 1)

  def test_rare_classes_own_units_and_short_glimpses_are_ignored(self):
    feed = epb.OppFeed(self.names, presence=True)
    self.look(feed, 0.0, [])
    plays = self.look(feed, 1.0, [(self.giant, 1, [3.0, 20.0])])             # a single look is not enough
    plays += self.look(feed, 9.0, [(self.giant, 1, [3.0, 20.0])])            # new episode, again a single look
    plays += self.look(feed, 9.7, [(self.hog, 0, [15.0, 18.0])])             # our own unit
    self.assertEqual(plays, [])
    self.assertEqual(feed.total.get("giant"), 2)                             # below min_frames: still not trusted

  def test_a_card_reappearing_after_the_gap_is_a_new_play(self):
    feed = epb.OppFeed(self.names, presence=True)
    self.look(feed, 0.0, [])
    plays = []
    for t in (10.0, 10.7, 11.4, 12.1):
      plays += self.look(feed, t, [(self.giant, 1, [3.0, 20.0])])
    for t in (30.0, 30.7, 31.4):
      plays += self.look(feed, t, [(self.giant, 1, [14.0, 21.0])])
    self.assertEqual([(round(p[0], 1), p[1]) for p in plays], [(10.0, "giant"), (30.0, "giant")])


class TestLiveRunnerSwitch(unittest.TestCase):
  def test_default_backend_is_unchanged(self):
    self.assertEqual(live.parse_args([]).policy_backend, "starformer")
    self.assertEqual(live.POLICY_BACKEND_CHOICES[0], "starformer")

  def test_event_backend_requires_checkpoints(self):
    with tempfile.TemporaryDirectory() as tmp:
      with self.assertRaises(FileNotFoundError):
        live.parse_args(["--policy-backend", "event", "--event-card-ckpt", str(Path(tmp) / "missing.pt"),
                         "--event-timing-ckpt", str(Path(tmp) / "missing2.pt")])

  def test_event_backend_refuses_unvalidated_combinations(self):
    with tempfile.TemporaryDirectory() as tmp:
      card, timing = Path(tmp) / "c.pt", Path(tmp) / "t.pt"
      card.write_bytes(b"x"); timing.write_bytes(b"y")
      base = ["--policy-backend", "event", "--event-card-ckpt", str(card), "--event-timing-ckpt", str(timing)]
      args = live.parse_args(base)
      self.assertEqual((args.policy_backend, args.event_tau), ("event", live.DEFAULT_EVENT_TAU))
      for extra in (["--position-decode", "window1_legal"], ["--author-full-elixir-release"], ["--threat-release", "timing"],
                    ["--spell-targeting", "fireball"], ["--policy-prefix-buckets"], ["--policy-frame-cache"]):
        with self.assertRaises(ValueError, msg=str(extra)):
          live.parse_args(base + extra)
      for bad in ("0", "1", "nan"):
        with self.assertRaises(ValueError):
          live.parse_args(base + ["--event-tau", bad])

  def test_runtime_rejects_unknown_backend(self):
    with self.assertRaises(ValueError):
      live.LiveModelRuntime(source_root=Path("."), checkpoint_root=Path("."), paddleocr_root=Path("."),
                            policy_dir=Path("."), policy_epoch=1, rtg=3.0, torch_device="cpu", decision_stride=1,
                            policy_backend="other")

  def test_runtime_forwards_own_plays_only_when_the_backend_wants_them(self):
    runtime = object.__new__(live.LiveModelRuntime)
    backend = epb.EventPolicyBackend(FakePolicy())
    backend.observe_tick(info(time_s=10), {"unit_infos": []}, 100.0)
    runtime.policy = backend
    runtime.note_own_play("cannon", (8, 21), 101.0)
    self.assertEqual(backend.policy.own, [(11.0, "cannon", 8, 21)])
    runtime.policy = object()                                      # the StARformer runtime has no such hook
    runtime.note_own_play("cannon", (8, 21), 101.0)


if __name__ == "__main__":
  unittest.main()
