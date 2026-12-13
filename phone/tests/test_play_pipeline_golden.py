"""Flags-off golden comparison: the backed-up runner (and event backend) vs the current ones.

Each scenario drives ``ResidentBattleLoop.run`` end to end against the in-process fake WDA with a
deterministic simulated game and clock (``live_e2e_support``), once with
``_backups/training_camp_live.before_play_pipeline_20261115.py`` + ``_backups/event_policy_backend.before_...``
and once with the current modules, every new flag off.  Compared: every byte of every file the run
writes (``events.jsonl`` rows and every ``action_*/result.json`` verbatim, images by sha256), the
exact list of HTTP requests sent to the fake WDA (method, path, JSON body, order), ``run()``'s return
value or exception, every call the event backend made to the inner policy (arguments and answer), the
actions fed to the history aligner, and the verified deck cycle's final snapshot.
Not covered: navigation / startup (``run(args)``), real perception / OCR / models, the real MJPEG
reader, ``LiveModelRuntime`` internals other than the bound cycle / history methods, threat shield,
unit post-processing, spell targeting, timing on real hardware.
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_e2e_support as e2e  # noqa: E402


def run_once(which, out_dir, *, max_actions=3, max_seconds=30.0, world_kwargs=None, harness_kwargs=None, **loop_kwargs):
  harness = e2e.Harness(which=which, world_kwargs=world_kwargs, **(harness_kwargs or {}))
  outcome = harness.run(out_dir, max_actions=max_actions, max_seconds=max_seconds, **loop_kwargs)
  result = outcome["result"]
  if result is not None:
    result = {key: (str(value).replace(str(out_dir), "<OUT>") if key == "events_jsonl" else value)
              for key, value in result.items()}
  error = outcome["error"]
  if error is not None:
    error = (error[0], error[1].replace(str(out_dir), "<OUT>"))
  return {
    "files": e2e.snapshot_dir(out_dir),
    "wda_calls": list(harness.fake.calls),
    "result": result,
    "error": error,
    "policy_calls": list(harness.inner.calls),
    "aligner": list(harness.runtime.aligner.executed),
    "cycle": harness.runtime.corrector.verified_cycle.snapshot(),
    "own_plays": list(harness.inner.own),
  }


def flaky_elixir(t, shown):
  """Deterministic unreadable elixir digit on some frames (perception not ready)."""
  return None if int(t * 10) % 7 == 0 else shown


SCENARIOS = {
  # three plays confirmed by the blocking fast verifier; slow (stale) frames; unreadable elixir frames;
  # an own-half rejection (skeletons cell y=12)
  "three_plays": dict(max_actions=3, max_seconds=12.0,
                      harness_kwargs=dict(cells={"skeletons": (9, 12)},
                                          prefs=("skeletons", "hog-rider", "ice-golem", "the-log", "cannon",
                                                 "musketeer", "ice-spirit", "fireball")),
                      world_kwargs=dict(elixir=9.0, slow_frames={3: 1.0, 7: 1.2}, elixir_display=flaky_elixir)),
  # the game never places the first play: blocking verifier fails closed after 4 s + 6 full reads
  "never_placed": dict(max_actions=3, world_kwargs=dict(behaviours=[{"kind": "never_placed"}])),
  # result overlay 3.5 s after the first play, during the second play's verification: guard stop
  "battle_end": dict(max_actions=5, world_kwargs=dict(overlay_after_play={"play": 1, "after": 3.5})),
  # one play, then the policy waits; result overlay while idle: clean battle_finished
  "battle_end_idle": dict(max_actions=5, harness_kwargs=dict(p_play=lambda t: 0.9 if t < 21.0 else 0.0),
                          world_kwargs=dict(overlay_after_play={"play": 1, "after": 4.0})),
  # stale frames appended to history (existing opt-in flag) while playing
  "stale_history": dict(max_actions=2, history_include_stale_frames=True,
                        world_kwargs=dict(slow_frames={2: 1.1, 4: 1.3, 6: 1.1})),
  # the stream ends (TimeoutError) before max_actions
  "stream_ends": dict(max_actions=10, world_kwargs=dict(end_after=6.0, elixir=10.0)),
}


class TestFlagsOffGolden(unittest.TestCase):
  maxDiff = None

  def test_every_scenario_is_identical_to_the_backed_up_runner(self):
    for name, kwargs in SCENARIOS.items():
      with self.subTest(scenario=name), tempfile.TemporaryDirectory() as tmp:
        old = run_once("old", Path(tmp) / "old" / "run", **kwargs)
        new = run_once("new", Path(tmp) / "new" / "run", **kwargs)
        for key in old:
          self.assertEqual(old[key], new[key], f"{name}: {key} differs")
        # the scenario really exercised the loop
        self.assertTrue(old["files"].get("events.jsonl"))
        self.assertTrue(any(call[1].endswith("/wda/tap") for call in old["wda_calls"]))

  def test_the_comparison_detects_a_small_behaviour_change(self):
    # negative control: the same scenario with the default 0.8 s interval changed to 2.0 s must differ
    kwargs = dict(SCENARIOS["stream_ends"])
    with tempfile.TemporaryDirectory() as tmp:
      old = run_once("old", Path(tmp) / "old" / "run", **kwargs)
      new = run_once("new", Path(tmp) / "new" / "run", minimum_action_interval=2.0, **kwargs)
    self.assertNotEqual(old["files"]["events.jsonl"], new["files"]["events.jsonl"])

  def test_the_pipeline_flag_really_changes_the_run(self):
    # and the nonblocking flag is not silently ignored by the harness
    kwargs = dict(SCENARIOS["stream_ends"])
    with tempfile.TemporaryDirectory() as tmp:
      old = run_once("new", Path(tmp) / "a" / "run", **kwargs)
      new = run_once("new", Path(tmp) / "b" / "run", nonblocking_confirmation=True, **kwargs)
    self.assertIn("play_pipeline_config", new["files"]["events.jsonl"])
    self.assertNotIn("play_pipeline_config", old["files"]["events.jsonl"])


class TestFlagsOffArguments(unittest.TestCase):
  def test_default_namespaces_match_and_new_flags_default_off(self):
    old, new = e2e.live_module("old"), e2e.live_module("new")
    argvs = [
      ["--output-dir", "/tmp/x"],
      ["--output-dir", "/tmp/x", "--live", "--max-actions", "20", "--fast-hand-confirmation"],
      ["--output-dir", "/tmp/x", "--timer-ocr-schedule", "--history-include-stale-frames", "--hand-art-veto"],
    ]
    if new.DEFAULT_EVENT_CARD_CKPT.is_file() and new.DEFAULT_EVENT_TIMING_CKPT.is_file():
      argvs.append(["--output-dir", "/tmp/x", "--policy-backend", "event", "--fast-hand-confirmation"])
    for argv in argvs:
      with self.subTest(argv=argv):
        # the backed-up module lives in _backups/, so its file-relative default paths point there
        a = {key: (Path(str(value).replace("/_backups/", "/ios/")) if isinstance(value, Path) else value)
             for key, value in vars(old.parse_args(argv)).items()}
        b = vars(new.parse_args(argv))
        self.assertEqual(a, {key: b[key] for key in a})
        extra = {key: b[key] for key in b if key not in a}
        self.assertEqual(extra, {"nonblocking_confirmation": False, "early_play_proof": False,
                                 "pipelined_plays": False, "pending_min_interval": None,
                                 "merged_play_gesture": None,
                                 # opt-in raw-box tap / detector switch (2026-11-19), default = unchanged v2
                                 "event_opp_detector": "v2", "event_opp_raw_impl": None})


if __name__ == "__main__":
  unittest.main()
