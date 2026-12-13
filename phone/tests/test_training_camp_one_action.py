import ast
import hashlib
import importlib.util
import json
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ios/training_camp_one_action.py"
SPEC = importlib.util.spec_from_file_location("training_camp_one_action", SCRIPT)
one = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = one
SPEC.loader.exec_module(one)


def sha(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


class ReceiptFixture:
  def __init__(self, root: Path, action=None):
    self.root = root
    self.action = action or one.SafeAction(2, 3, 28, 0)
    self.modal_dir = root / "modal"
    self.modal_dir.mkdir()
    for index, name in enumerate(("proof.png", "before.png", "after.png"), 1):
      cv2.imwrite(str(self.modal_dir / name), np.full((20, 10, 3), index, np.uint8))
    self.created_at = datetime.now(timezone.utc).isoformat()
    self.modal_path = self.modal_dir / "receipt.json"
    modal = {
      "schema": one.MODAL_RECEIPT_SCHEMA,
      "operation": "fixed_training_camp_ok_once",
      "ok": True,
      "tapped": True,
      "created_at": self.created_at,
      "active_before": {"bundleId": one.CLASH_ROYALE},
      "active_after": {"bundleId": one.CLASH_ROYALE},
      "match_scores": {"training_text": .99, "ok_button": .99, "modal": .99},
      "tap_relative": [879.0 / 1290.0, 1642.0 / 2796.0],
    }
    for name in ("proof", "before", "after"):
      modal[f"{name}_file"] = f"{name}.png"
      modal[f"{name}_sha256"] = sha(self.modal_dir / f"{name}.png")
    self.modal_path.write_text(json.dumps(modal))
    self.modal_sha = sha(self.modal_path)

    self.shadow_dir = root / "shadow"
    self.shadow_dir.mkdir()
    trainer_evidence = self.shadow_dir / "trainer_confirmation.png"
    cv2.imwrite(str(trainer_evidence), np.full((30, 14, 3), 7, np.uint8))
    trainer_event = {
      "event_schema": "katacr.trainer_confirmation/v1",
      "event": "trainer_confirmation",
      "trainer_confirmation_id": "b" * 64,
      "training_receipt_sha256": self.modal_sha,
      "confirmation_frames": 2,
      "trainer_confidence": .95,
      "trainer_texts": ["Trainer Cheddar II"],
      "game_time": 9,
      "cards": ["musketeer", "cannon", "ice-spirit", "the-log", "skeletons"],
      "elixir": 10,
      "katacr_ratio_supported": "2.16",
      "evidence_path": trainer_evidence.name,
      "evidence_sha256": sha(trainer_evidence),
    }
    self.episode_dir = root / "episode"
    self.episode_path = one.produce_episode_receipt(
      modal_receipt_path=self.modal_path,
      trainer_event=trainer_event,
      trainer_event_base=self.shadow_dir,
      output_dir=self.episode_dir,
    )
    self.episode_sha = sha(self.episode_path)
    evidence = self.shadow_dir / "suggestion_000001.png"
    cv2.imwrite(str(evidence), np.full((20, 10, 3), 9, np.uint8))
    self.suggestion_id = "a" * 64
    self.row = {
      "event_schema": "katacr.shadow_suggestion/v1",
      "event": "shadow_suggestion",
      "suggestion_id": self.suggestion_id,
      "training_receipt_sha256": self.modal_sha,
      "episode_receipt_sha256": self.episode_sha,
      "evidence_path": evidence.name,
      "evidence_sha256": sha(evidence),
      "captured_at": datetime.now(timezone.utc).isoformat(),
      "decision_age_ms": 500.0,
      "game_time": 10,
      "elixir": 10,
      "status": "suggested",
      "mode": "shadow_only",
      "control": "none",
      "cards": ["musketeer", "cannon", "ice-spirit", "the-log", "skeletons"],
      "suggestion": {
        "slot": self.action.slot,
        "x": self.action.x,
        "y": self.action.y,
        "delay": self.action.delay,
        "card": "ice-spirit",
        "elixir_cost": 1,
        "safe_own_half": True,
        "eligible_for_future_live": True,
        "advisory_reasons": [],
      },
    }
    (self.shadow_dir / "steps.jsonl").write_text(json.dumps(self.row) + "\n")
    (self.shadow_dir / "summary.json").write_text(json.dumps({
      "status": "passed", "mode": "shadow_only", "control": "none",
      "source_kind": "wda_mjpeg_get_only",
    }))


class FakeClient:
  def __init__(self):
    self.session_args = []
    self.taps = []
    self.deleted = 0

  def status(self): return {"ready": True}
  def session(self, *args): self.session_args.append(args); return "session"
  def active_app(self): return {"bundleId": one.CLASH_ROYALE}
  def size_points(self): return 430.0, 932.0
  def tap(self, x, y): self.taps.append((x, y))
  def delete_session(self): self.deleted += 1


class Captured:
  def __init__(self, frame_id):
    self.frame_id = frame_id
    self.image = np.full((30, 14, 3), frame_id, np.uint8)
    self.captured_monotonic = time.monotonic()


class FakeFrameSource:
  def __init__(self): self.next_id = 1
  def read_fresh(self):
    value = Captured(self.next_id)
    self.next_id += 1
    return value


class FakeActionSink:
  def __init__(self): self.calls = []
  def record_executed_action(self, **action): self.calls.append(action)


class FakeGate:
  def __init__(self, fail_label=None):
    self.fail_label = fail_label
    self.calls = []
    self.closed = 0

  def __call__(self, _episode): return self

  def evaluate(self, label, captured):
    self.calls.append(label)
    if label == self.fail_label:
      raise one.GateRejected(f"rejected {label}")
    ordinal = len(self.calls)
    return one.LightGateEvidence(
      label=label,
      frame_id=captured.frame_id,
      captured_monotonic=captured.captured_monotonic,
      frame_age_ms=0.0,
      image_sha256=f"hash-{ordinal}",
      image_shape_hwc=list(captured.image.shape),
      ratio="2.16",
      trainer_anchor_score=.95,
      training_exit_anchor_score=.95,
    )


class TestActionParsing(unittest.TestCase):
  def test_strict_safe_action(self):
    self.assertEqual(one.SafeAction.parse("2,3,28,0").values(), (2, 3, 28, 0))
    for value in ("0,3,28,0", "5,3,28,0", "2,-1,28,0", "2,18,28,0",
                  "2,3,15,0", "2,3,32,0", "2,3,28,3", "2, 3,28,0"):
      with self.subTest(value=value), self.assertRaises(Exception):
        one.SafeAction.parse(value)

  def test_coordinates_match_katacr_mapping(self):
    card, arena = one.action_relative_points(one.SafeAction(2, 3, 28, 0), "2.16")
    self.assertAlmostEqual(card[0], .5025, places=6)
    self.assertAlmostEqual(card[1], .8657375, places=6)
    self.assertAlmostEqual(arena[0], .186, places=3)
    self.assertAlmostEqual(arena[1], .685, places=3)


class TestReceipts(unittest.TestCase):
  def test_modal_and_suggestion_hashes_are_recomputed(self):
    with tempfile.TemporaryDirectory() as directory:
      fixture = ReceiptFixture(Path(directory))
      modal = one.load_modal_receipt(fixture.modal_path)
      episode = one.load_episode_receipt(fixture.episode_path)
      suggestion = one.load_suggestion_receipt(
        fixture.shadow_dir,
        fixture.action,
        one._iso_to_timestamp(episode["created_at"]),
        episode["_receipt_sha256"],
        modal["_receipt_sha256"],
      )
      self.assertEqual(suggestion["suggestion_id"], fixture.suggestion_id)
      (fixture.modal_dir / "before.png").write_bytes(b"tampered")
      with self.assertRaisesRegex(one.GateRejected, "hash mismatch"):
        one.load_modal_receipt(fixture.modal_path)

  def test_action_must_match_receipt_and_slot_card(self):
    with tempfile.TemporaryDirectory() as directory:
      fixture = ReceiptFixture(Path(directory))
      modal = one.load_modal_receipt(fixture.modal_path)
      episode = one.load_episode_receipt(fixture.episode_path)
      with self.assertRaisesRegex(one.GateRejected, "not present"):
        one.load_suggestion_receipt(
          fixture.shadow_dir,
          one.SafeAction(2, 4, 28, 0),
          one._iso_to_timestamp(episode["created_at"]),
          episode["_receipt_sha256"],
          modal["_receipt_sha256"],
        )

  def test_receipts_expire_in_sixty_seconds(self):
    with tempfile.TemporaryDirectory() as directory:
      fixture = ReceiptFixture(Path(directory))
      created = one._iso_to_timestamp(fixture.created_at)
      with self.assertRaisesRegex(one.GateRejected, "not current"):
        one.load_modal_receipt(fixture.modal_path, now=created + 61)


class TestReusableExecutor(unittest.TestCase):
  def test_open_never_passes_bundle_and_one_action_is_two_taps(self):
    with tempfile.TemporaryDirectory() as directory, mock.patch.object(one.time, "sleep"):
      root = Path(directory)
      fixture = ReceiptFixture(root)
      client, gate = FakeClient(), FakeGate()
      sink = FakeActionSink()
      executor = one.SafeActionExecutor(
        client=client, frame_source=FakeFrameSource(), episode_receipt_path=fixture.episode_path,
        actual_action_sink=sink, guard_factory=gate,
      ).open()
      result = executor.execute_action(
        action=fixture.action,
        suggestion_receipt_path=fixture.shadow_dir,
        output_dir=root / "action-1",
      )
      self.assertEqual(client.session_args, [()])
      self.assertEqual(len(client.taps), 2)
      self.assertEqual(gate.calls, ["before_select", "before_place", "after_place"])
      self.assertEqual(result["status"], "passed")
      self.assertEqual(result["taps_sent"], 2)
      self.assertEqual(sink.calls, [{"card_id": 2, "xy": [3, 28], "offset": 0}])
      self.assertEqual(result["actual_action"]["source"], "known_executed_action")
      for name in ("before.png", "between.png", "after.png", "result.json"):
        self.assertTrue((root / "action-1" / name).is_file())
      executor.close()
      self.assertEqual(client.deleted, 1)

  def test_second_gate_failure_never_places_and_faults_runner(self):
    with tempfile.TemporaryDirectory() as directory, mock.patch.object(one.time, "sleep"):
      root = Path(directory)
      fixture = ReceiptFixture(root)
      client, gate = FakeClient(), FakeGate(fail_label="before_place")
      executor = one.SafeActionExecutor(
        client=client, frame_source=FakeFrameSource(), episode_receipt_path=fixture.episode_path,
        guard_factory=gate,
      ).open()
      with self.assertRaisesRegex(one.GateRejected, "before_place"):
        executor.execute_action(
          action=fixture.action,
          suggestion_receipt_path=fixture.shadow_dir,
          output_dir=root / "action-failed",
        )
      self.assertEqual(len(client.taps), 1)
      self.assertTrue(executor.faulted)
      with self.assertRaisesRegex(one.GateRejected, "faulted"):
        executor.execute_action(
          action=fixture.action,
          suggestion_receipt_path=fixture.shadow_dir,
          output_dir=root / "retry-forbidden",
        )
      executor.close()

  def test_suggestion_is_claimed_once_across_executors(self):
    with tempfile.TemporaryDirectory() as directory, mock.patch.object(one.time, "sleep"):
      root = Path(directory)
      fixture = ReceiptFixture(root)
      first = one.SafeActionExecutor(
        client=FakeClient(), frame_source=FakeFrameSource(),
        episode_receipt_path=fixture.episode_path, guard_factory=FakeGate(),
      ).open()
      first.execute_action(
        action=fixture.action, suggestion_receipt_path=fixture.shadow_dir,
        output_dir=root / "first",
      )
      first.close()
      second_client = FakeClient()
      second = one.SafeActionExecutor(
        client=second_client, frame_source=FakeFrameSource(),
        episode_receipt_path=fixture.episode_path, guard_factory=FakeGate(),
      ).open()
      with self.assertRaisesRegex(one.GateRejected, "already been consumed"):
        second.execute_action(
          action=fixture.action, suggestion_receipt_path=fixture.shadow_dir,
          output_dir=root / "second",
        )
      self.assertEqual(second_client.taps, [])
      second.close()


class TestNoGenericControlSurface(unittest.TestCase):
  def test_no_launch_home_drag_or_coordinate_cli(self):
    tree = ast.parse(SCRIPT.read_text())
    forbidden = {"launch", "activate", "home", "drag", "tap_rel", "tap_px"}
    calls = {
      node.func.attr for node in ast.walk(tree)
      if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    self.assertFalse(forbidden & calls)
    parser = one.build_parser()
    option_strings = {item for action in parser._actions for item in action.option_strings}
    self.assertFalse({"--rx", "--ry", "--x-points", "--y-points", "--bundle-id"} & option_strings)

  def test_exactly_two_internal_tap_sites(self):
    tree = ast.parse(SCRIPT.read_text())
    tap_calls = [
      node for node in ast.walk(tree)
      if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
      and node.func.attr == "tap"
    ]
    self.assertEqual(len(tap_calls), 2)


if __name__ == "__main__":
  unittest.main(verbosity=2)
