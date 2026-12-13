"""End-to-end tests of the opt-in play pipeline against the fake WDA (``live_e2e_support``).

Real runner loop, real WDA client over loopback HTTP, real guard / cycle / tracker / coordinator /
rotation validator / corrector pending branch / event backend; simulated game, perception and clock.
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_e2e_support as e2e  # noqa: E402
import pending_play_live as ppl  # noqa: E402

NONBLOCKING = dict(nonblocking_confirmation=True)
EARLY = dict(nonblocking_confirmation=True, early_play_proof=True)
PIPELINED = dict(nonblocking_confirmation=True, pipelined_plays=True)


class PipelineCase(unittest.TestCase):
  maxDiff = None

  def go(self, *, max_actions=2, max_seconds=20.0, harness=None, world=None, **loop_kwargs):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.out = Path(tmp.name) / "run"
    kwargs = dict(seed_full_queue=True, **(harness or {}))
    world_kwargs = dict(elixir=10.0)
    world_kwargs.update(world or {})
    self.h = e2e.Harness(world_kwargs=world_kwargs, **kwargs)
    self.outcome = self.h.run(self.out, max_actions=max_actions, max_seconds=max_seconds, **loop_kwargs)
    self.ev = self.h.events(self.out)
    return self.outcome

  # ------------------------------------------------------------------ helpers
  def pipeline_events(self):
    names = ("play_sent", "play_accepted", "play_settled", "play_failed")
    return [(e["event"], e["action_dir"]) for e in self.ev if e["event"] in names]

  def index(self, name, action_dir):
    return self.pipeline_events().index((name, action_dir))

  def result(self, action_dir):
    import json
    return json.loads((self.out / action_dir / "result.json").read_text())

  def assert_stopped(self, fragment):
    self.assertIsNone(self.outcome["result"])
    self.assertIsNotNone(self.outcome["error"], "the run must stop")
    self.assertEqual(self.outcome["error"][0], "LiveGateRejected")
    self.assertIn(fragment, self.outcome["error"][1])
    self.assertFalse(self.h.runtime.corrector.verified_cycle.snapshot()["valid"])

  def failed(self):
    return [e for e in self.ev if e["event"] == "play_failed"]


class TestNormalPlays(PipelineCase):
  def test_sent_accepted_settled_and_next_play_after_accept(self):
    self.go(**EARLY)
    self.assertIsNone(self.outcome["error"])
    self.assertEqual(self.outcome["result"]["stop_reason"], "max_actions")
    order = self.pipeline_events()
    self.assertLess(self.index("play_sent", "action_001"), self.index("play_accepted", "action_001"))
    self.assertLess(self.index("play_accepted", "action_001"), self.index("play_sent", "action_002"))
    self.assertLess(self.index("play_sent", "action_002"), self.index("play_settled", "action_001"))
    settles = [d for name, d in order if name == "play_settled"]
    self.assertEqual(settles, ["action_001", "action_002"])                       # in play order
    for action in ("action_001", "action_002"):
      result = self.result(action)
      self.assertEqual(result["event"], "action_executed")
      self.assertTrue(result["placement_confirmed"])
      self.assertEqual(result["pending"]["state"], "settled")
      self.assertTrue(result["verified_deck_cycle"]["confirmation"]["accepted"])
      for name in ("before.png", "between.png", "settle_1.png", "settle_2.png", "after.png", "accept_1.png"):
        self.assertTrue((self.out / action / name).exists(), (action, name))
    cycle = self.h.runtime.corrector.verified_cycle.snapshot()
    self.assertTrue(cycle["valid"])
    self.assertEqual(cycle["hand"], self.h.world.state(self.h.clock.t)["true_hand"])
    self.assertEqual(cycle["confirmed_plays"], 2)
    self.assertEqual(len(self.h.input_calls()), 4)
    # bookkeeping at gesture end: both plays reached the event policy and the history aligner
    self.assertEqual([p[1] for p in self.h.inner.own], ["hog-rider", "ice-golem"])
    self.assertEqual(len(self.h.runtime.aligner.executed), 2)
    ticks = [e for e in self.ev if e["event"] == "decision_tick"]
    self.assertTrue(all("pending_plays" in row for row in ticks))
    summary = self.outcome["result"]["play_pipeline"]
    self.assertEqual((summary["plays_sent"], summary["settled"], summary["failed"]), (2, 2, 0))

  def test_nonblocking_alone_waits_for_settle(self):
    self.go(**NONBLOCKING)
    self.assertIsNone(self.outcome["error"])
    self.assertLess(self.index("play_settled", "action_001"), self.index("play_sent", "action_002"))
    reasons = {e["pending_gate"]["reason"] for e in self.ev if e.get("pending_gate")}
    self.assertTrue(reasons & {"play_unsettled", "projected_next_unknown_observation_only", "elixir_flash_period"})

  def test_stale_and_not_ready_frames_while_pending_are_guarded_evidence(self):
    self.go(max_actions=1, world=dict(slow_frames={4: 1.1, 5: 1.2}), **NONBLOCKING)
    self.assertIsNone(self.outcome["error"])
    stale = [e for e in self.ev if e.get("reason") == "decision_frame_stale_after_perception"]
    skipped = [e for e in self.ev if e.get("reason") == "perception_not_ready" and "pending_evidence" in e]
    self.assertTrue(stale and skipped)
    for row in stale + skipped:
      self.assertFalse(row["evidence_gate"]["freshness_required"])        # validate_evidence ran on it
      self.assertIn("pending_evidence", row)
    self.assertIn(("play_settled", "action_001"), self.pipeline_events())

  def test_max_actions_reached_keeps_ticking_until_settled_and_sends_nothing_more(self):
    self.go(max_actions=1, **EARLY)
    self.assertIsNone(self.outcome["error"])
    self.assertEqual(self.outcome["result"]["stop_reason"], "max_actions")
    self.assertEqual([n for n, _ in self.pipeline_events()], ["play_sent", "play_accepted", "play_settled"])
    self.assertEqual(len(self.h.input_calls()), 2)
    sent_at = next(i for i, e in enumerate(self.ev) if "execution" in e)          # the tick that sent it
    later = [e for e in self.ev[sent_at + 1:] if e["event"] == "decision_tick"]
    self.assertTrue(later)
    self.assertTrue(all(e["pending_gate"]["reason"] == "max_actions_reached_waiting_for_settle" for e in later))
    self.assertTrue(all("event_policy_decision" not in e and "execution" not in e for e in later))


class TestFailuresStopTheRun(PipelineCase):
  def test_never_accepted_stops(self):
    self.go(world=dict(behaviours=[{"kind": "never_placed"}]), **EARLY)
    self.assert_stopped("settle_deadline")
    self.assertEqual([(e["action_dir"], e["reason"], e["detail"]) for e in self.failed()],
                     [("action_001", "settle_deadline", "never_accepted")])
    self.assertEqual(len(self.h.input_calls()), 2)                       # no second play
    self.assertEqual(self.result("action_001")["event"], "action_rejected_by_game")

  def test_accepted_but_never_rotated_stops(self):
    self.go(world=dict(behaviours=[{"kind": "never_rotated"}]), **NONBLOCKING)
    self.assert_stopped("settle_deadline")
    self.assertEqual([(e["action_dir"], e["detail"]) for e in self.failed()], [("action_001", "accepted_but_never_rotated")])
    self.assertIn(("play_accepted", "action_001"), self.pipeline_events())
    self.assertEqual(len(self.h.input_calls()), 2)

  def test_slot_shows_the_old_card_again_stops(self):
    self.go(world=dict(behaviours=[{"kind": "revert"}]), **NONBLOCKING)
    self.assert_stopped("slot_shows_old_card_again")
    self.assertEqual([(e["action_dir"], e["reason"]) for e in self.failed()], [("action_001", "slot_shows_old_card_again")])

  def test_selected_card_that_passes_the_rotation_validator_never_settles(self):
    # settle guard: the played slot never read EMPTY after the gesture
    self.go(world=dict(behaviours=[{"kind": "stuck_rotation"}]), **NONBLOCKING)
    self.assert_stopped("settle_deadline")
    failure = self.failed()[0]
    self.assertFalse(failure["seen_empty_after_gesture"])
    self.assertGreater(failure["settle_blocked_reads"], 0)                 # the validator did accept reads
    self.assertNotIn("play_settled", [n for n, _ in self.pipeline_events()])

  def test_overlap_earlier_slot_not_refilled_in_its_own_window_stops(self):
    self.go(world=dict(behaviours=[{"kind": "normal", "refill": 4.6}]), **EARLY)
    self.assert_stopped("slot_not_refilled_in_own_window")
    reasons = {e["action_dir"]: e["reason"] for e in self.failed()}
    self.assertEqual(reasons["action_001"], "slot_not_refilled_in_own_window")
    self.assertTrue(reasons["action_002"].startswith("run_stopped_after_"))
    self.assertEqual(len(self.h.input_calls()), 4)

  def test_guard_stop_with_an_unsettled_play(self):
    self.go(world=dict(anchor_lost_after_play={"play": 1, "after": 0.5}), **NONBLOCKING)
    self.assert_stopped("battle anchor disappeared")
    self.assertEqual([(e["action_dir"], e["reason"]) for e in self.failed()],
                     [("action_001", "run_stopped_with_unsettled_play")])
    self.assertEqual(self.result("action_001")["event"], "action_rejected_by_game")

  def test_battle_end_with_an_unsettled_play_is_not_a_clean_finish(self):
    self.go(world=dict(overlay_after_play={"play": 1, "after": 0.6}), **EARLY)
    self.assert_stopped("result overlay with an unsettled play")
    self.assertEqual([(e["action_dir"], e["reason"]) for e in self.failed()],
                     [("action_001", "battle_ended_with_unsettled_play")])
    self.assertNotIn("battle_finished", [e["event"] for e in self.ev])

  def test_time_budget_ending_with_an_unsettled_play_stops(self):
    self.go(max_seconds=1.5, max_actions=1, **NONBLOCKING)
    self.assert_stopped("time budget ended with an unsettled play")


class TestDecisionGates(PipelineCase):
  def test_implausible_or_unreadable_elixir_never_authorises_input(self):
    world = {}

    def display(t, shown):
      plays = self.h.world.plays
      if plays and shown is not None and plays[0]["t"] + 0.35 < t < plays[0]["t"] + 3.0:
        return None if int(t * 10) % 3 == 0 else 10                      # unreadable or far above the interval
      return shown
    world["elixir_display"] = display
    self.go(world=world, **EARLY)
    self.assertIsNone(self.outcome["error"])
    first_settle = self.index("play_settled", "action_001")
    self.assertLess(first_settle, self.index("play_sent", "action_002"))  # nothing sent while a1 was pending
    sent = next(i for i, e in enumerate(self.ev) if "execution" in e) + 1        # after the tick that sent a1
    settled = next(i for i, e in enumerate(self.ev) if e["event"] == "play_settled")
    pending_rows = [e for e in self.ev[sent:settled] if e["event"] in ("decision_tick", "frame_skipped")]
    gates = [e["pending_gate"]["reason"] for e in pending_rows if e.get("pending_gate")]
    self.assertIn("elixir_outside_expected_interval", gates)
    self.assertTrue(any(e["event"] == "frame_skipped" for e in pending_rows))   # unreadable digit: not even a tick
    self.assertTrue(all("event_policy_decision" not in e and "execution" not in e for e in pending_rows))
    # the backend was never asked while a play was pending
    self.assertFalse([call for call in self.h.inner.calls if call["blocked"]])

  def test_blocked_slot_is_never_chosen_by_the_backend(self):
    # the projected card in the played slot (the-log, former Next) is the policy's favourite
    self.go(harness=dict(prefs=("hog-rider", "the-log", "ice-golem", "skeletons", "cannon", "musketeer",
                                "ice-spirit", "fireball")), **EARLY)
    self.assertIsNone(self.outcome["error"])
    blocked_calls = [call for call in self.h.inner.calls if call["blocked"]]
    self.assertTrue(blocked_calls)
    for call in blocked_calls:
      self.assertNotIn(call["pick"], call["blocked"])
      self.assertEqual(call["hand"][call["blocked"][0]], "the-log")
    sent = [e for e in self.ev if e["event"] == "play_sent"]
    self.assertEqual([e["slot"] for e in sent], [2, 3])

  def test_runner_refuses_a_blocked_slot_even_if_the_policy_ignores_it(self):
    self.go(max_actions=2, max_seconds=4.0,
            harness=dict(ignore_blocked=True, prefs=("hog-rider", "the-log", "ice-golem", "skeletons", "cannon",
                                                     "musketeer", "ice-spirit", "fireball")), **EARLY)
    rejected = [e for e in self.ev if e.get("candidate_rejected") == "slot_unsettled"]
    self.assertTrue(rejected)
    for row in rejected:
      self.assertNotIn("execution", row)
      self.assertIn(row["raw_candidate"]["slot"], [p["slot"] for p in row["pending_plays"]])
    for row in (e for e in self.ev if e["event"] == "play_sent"):        # never onto a slot still unsettled
      others = [p["slot"] for p in row["pending_plays"] if p["action_id"] != row["action_id"]]
      self.assertNotIn(row["slot"], others)


class TestMergedGesture(PipelineCase):
  """Step 2: one POST /actions per play; the foreground check right before it stays."""

  def check(self, kind):
    self.go(merged_play_gesture=kind, **EARLY)
    self.assertIsNone(self.outcome["error"])
    calls = self.h.fake.calls
    actions = [i for i, call in enumerate(calls) if call[1].endswith("/actions")]
    self.assertEqual(len(actions), 2)
    self.assertFalse([call for call in calls if call[1].endswith("/wda/tap")])
    for i in actions:
      self.assertEqual(calls[i - 1][:2], ("GET", "/wda/activeAppInfo"))
    for action in ("action_001", "action_002"):
      limits = self.result(action)["gesture"]["limits"]
      self.assertEqual(limits["min_y"], self.h.live.MIN_LIVE_OWN_Y)       # own-half rows, as in the two-tap path
    for action, i in zip(("action_001", "action_002"), actions):
      result = self.result(action)
      expected = ppl.merged_gesture_actions(kind, result["card_points"], result["arena_points"])
      self.assertEqual(calls[i][2], {"actions": expected})
      self.assertEqual(result["event"], "action_executed")
      # only a drag can show the slot EMPTY mid-gesture: stream-lag margin for drag plays only
      self.assertEqual(result["pending"]["lag_margin_s"], ppl.pp.STREAM_LAG_MARGIN_SECONDS if kind == "drag" else 0.0)
      self.assertFalse((self.out / action / "between.png").exists())
      self.assertIsNone(result["between_gate"])
    self.assertEqual([n for n, d in self.pipeline_events() if n == "play_settled"], ["play_settled"] * 2)

  def test_two_touch(self):
    self.check("two_touch")

  def test_drag_stale_empty_frame_inside_the_margin_never_counts(self):
    # review round 2: a lagging frame shows the slot EMPTY right after the drag request returned, the drop is
    # rejected and the raised card then passes the rotation validator.  The margin the tracker really holds for
    # drag plays must keep that EMPTY read out: no settle, the run stops.
    self.go(merged_play_gesture="drag", world=dict(behaviours=[{"kind": "stale_empty_stuck"}]), **NONBLOCKING)
    self.assert_stopped("settle_deadline")
    failure = self.failed()[0]
    self.assertFalse(failure["seen_empty_after_gesture"])
    self.assertGreater(failure["settle_blocked_reads"], 0)
    self.assertNotIn("play_settled", [n for n, _ in self.pipeline_events()])
    empty_inside = [e for e in self.ev if (e.get("pending_evidence") or {}).get("empty_probability") and
                    e["pending_evidence"]["empty_probability"][2] >= 0.9]
    self.assertTrue(empty_inside)                                          # the stale EMPTY frame was really read
    self.assertEqual(self.result("action_001")["pending"]["lag_margin_s"], ppl.pp.STREAM_LAG_MARGIN_SECONDS)

  def test_enemy_half_target_keeps_the_two_tap_path(self):
    # Fireball into the enemy half: the client's built-in limits allow own-half cells only, so that play uses taps
    self.go(max_actions=1, merged_play_gesture="drag",
            harness=dict(prefs=("fireball", "hog-rider", "ice-golem", "the-log", "skeletons", "cannon", "musketeer",
                                "ice-spirit"), cells={"fireball": (9, 6)}), **NONBLOCKING)
    self.assertIsNone(self.outcome["error"])
    result = self.result("action_001")
    self.assertEqual((result["recognized_card"], result["gesture"]["kind"]), ("fireball", "two_taps"))
    self.assertEqual(result["pending"]["lag_margin_s"], 0.0)
    self.assertFalse([c for c in self.h.fake.calls if c[1].endswith("/actions")])

  def test_drag(self):
    self.check("drag")


class TestPipelinedPlays(PipelineCase):
  """Step 3: a second play while the first is only SENT."""

  def slow_empty_world(self):
    # the first card is still flying out of the hand (not EMPTY) for 0.65 s: no ACCEPT before ~1.2 s
    return dict(behaviours=[{"kind": "normal", "empty_delay": 0.65, "refill": 1.8}])

  def test_second_play_sent_while_first_is_sent(self):
    self.go(world=self.slow_empty_world(), **PIPELINED)
    self.assertIsNone(self.outcome["error"])
    # a1 was only SENT when a2 went out; after a2's gesture the elixir no longer belongs to a1 alone, so a1
    # is never ACCEPTED: it settles on the rotation proof only (mandatory either way)
    self.assertNotIn(("play_accepted", "action_001"), self.pipeline_events()[:self.index("play_sent", "action_002")])
    self.assertLess(self.index("play_sent", "action_002"), self.index("play_settled", "action_001"))
    sent2 = next(e for e in self.ev if e["event"] == "play_sent" and e["action_dir"] == "action_002")
    self.assertEqual([p["state"] for p in sent2["pending_plays"] if p["slot"] != sent2["slot"]], ["sent"])
    self.assertEqual([d for n, d in self.pipeline_events() if n == "play_settled"], ["action_001", "action_002"])
    self.assertTrue(self.h.runtime.corrector.verified_cycle.snapshot()["valid"])

  def test_unplaced_one_cost_play_does_not_authorise_a_pipelined_second_play(self):
    # Skeletons (cost 1) at elixir 5 is never placed: the reading stays at 5 (plausible for "placed" too)
    self.go(max_seconds=8.0, harness=dict(prefs=("skeletons", "hog-rider", "ice-golem", "the-log", "cannon",
                                                 "musketeer", "ice-spirit", "fireball")),
            world=dict(elixir=5.0, hand=("skeletons", "hog-rider", "ice-golem", "fireball"),
                       queue=("the-log", "cannon", "musketeer", "ice-spirit"), behaviours=[{"kind": "never_placed"}]),
            **PIPELINED)
    self.assert_stopped("settle_deadline")
    self.assertEqual(len(self.h.input_calls()), 2)                       # no second play
    reasons = [e["pending_gate"]["reason"] for e in self.ev if e.get("pending_gate")]
    self.assertIn("played_slot_not_empty", reasons)                      # the unplaced slot never reads EMPTY

  def test_placed_one_cost_play_with_a_spent_reading_may_pipeline(self):
    self.go(harness=dict(prefs=("skeletons", "hog-rider", "ice-golem", "the-log", "cannon", "musketeer",
                                "ice-spirit", "fireball")),
            world=dict(elixir=5.0, hand=("skeletons", "hog-rider", "ice-golem", "fireball"),
                       queue=("the-log", "cannon", "musketeer", "ice-spirit"),
                       behaviours=[{"kind": "normal", "empty_delay": 0.65, "refill": 1.8}]), **PIPELINED)
    self.assertIsNone(self.outcome["error"])
    sent2 = next(e for e in self.ev if e["event"] == "play_sent" and e["action_dir"] == "action_002")
    tick = next(e for e in self.ev[self.ev.index(sent2):] if "execution" in e)      # the tick that sent a2
    self.assertEqual([p["state"] for p in sent2["pending_plays"] if p["slot"] != sent2["slot"]], ["sent"])
    self.assertEqual(tick["pending_gate"]["sent_play_evidence"]["reason"], "slot_empty_and_elixir_spent")
    first = self.result("action_001")
    self.assertEqual(first["recognized_elixir_cost"], 1)
    self.assertLess(tick["elixir"], first["pre_elixir"])               # below every value had a1 not happened

  def test_early_proof_alone_waits_when_the_first_play_is_not_accepted(self):
    self.go(world=self.slow_empty_world(), **EARLY)
    self.assertIsNone(self.outcome["error"])
    self.assertLess(self.index("play_accepted", "action_001"), self.index("play_sent", "action_002"))
    self.assertIn("play_not_accepted", {e["pending_gate"]["reason"] for e in self.ev if e.get("pending_gate")})


if __name__ == "__main__":
  unittest.main()
