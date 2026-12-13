#!/usr/bin/env python3
"""Execute exactly one receipt-backed KataCR action in Training Camp.

This is deliberately *not* a general phone-control program.  The only input
operation is one ``slot,x,y,delay`` tuple.  It must match a fresh suggestion
written by :mod:`training_camp_shadow`, it must be for our half of the arena,
and it is translated into exactly two taps: select that hand slot, then place
at that KataCR grid cell.

Expensive Trainer OCR and VisualFusion happen once in the preloaded model
process and are bound into an episode receipt.  Each action reuses that
perception result, checks its timer/hand/elixir fields, then guards both taps
with fresh MJPEG frames, cheap episode anchors, and foreground-app checks.  A
successful receipt from ``tap_training_ok_once.py`` is part of the episode
chain.  There are no launch, activate, Home, drag, arbitrary tap, or retry
interfaces.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import cv2


CLASH_ROYALE = "com.supercell.scroll"
MODAL_RECEIPT_SCHEMA = "katacr.training_camp_modal_tap/v1"
ACTION_RESULT_SCHEMA = "katacr.training_camp_one_action/v1"
EPISODE_RECEIPT_SCHEMA = "katacr.training_camp_episode/v1"
MODAL_RECEIPT_MAX_AGE_SECONDS = 60
SUGGESTION_MAX_AGE_SECONDS = 60
SCREENSHOT_MAX_REQUEST_SECONDS = 8.0
GATE_MAX_AGE_SECONDS = 6.0
MIN_TRAINER_CONFIDENCE = 0.70
EPISODE_RECEIPT_MAX_AGE_SECONDS = 6 * 60
MAX_FRESH_FRAME_AGE_SECONDS = 1.0
MAX_GAME_TIME = 165  # leave at least ~15 seconds in a normal three-minute battle
MAX_TIMER_STEP = 12

DEFAULT_SOURCE_ROOT = Path("/Users/leyanwang/tools/KataCR")
DEFAULT_CHECKPOINT_ROOT = Path("~/tools/KataCR-mac-checkpoints").expanduser()
DEFAULT_PADDLEOCR_ROOT = Path("~/tools/KataCR-paddleocr/paddleocr").expanduser()

# Copied from KataCR's constants.  Keeping these fixed means the CLI cannot be
# repurposed into an arbitrary coordinate tap utility.
PART2 = {
  "2.16": (0.021, 0.073, 0.960, 0.700),
  "2.22": (0.020, 0.070, 0.960, 0.690),
  "2.13": (0.026, 0.048, 0.960, 0.710),
}
PART3 = {
  "2.16": (0.000, 0.808, 1.000, 0.155),
  "2.22": (0.000, 0.850, 1.000, 0.150),
  "2.13": (0.000, 0.845, 1.000, 0.160),
}
CARD_BOXES = (
  (0.047, 0.590, 0.100, 0.365),  # next card; never selectable here
  (0.222, 0.000, 0.185, 0.745),
  (0.410, 0.000, 0.185, 0.745),
  (0.600, 0.000, 0.185, 0.745),
  (0.785, 0.000, 0.185, 0.745),
)
GRID_PIXEL_ORIGIN = (4.0, 82.0)
GRID_PIXEL_END = (574.0, 884.0)
GRID_IMAGE_SIZE = (576.0, 896.0)
GRID_SIZE = (18.0, 32.0)
SUPPORTED_RATIOS = {"2.13": (2.13, 2.14), "2.16": (2.16, 2.17), "2.22": (2.22, 2.23)}


class GateRejected(RuntimeError):
  """The requested action did not satisfy a fail-closed safety gate."""


@dataclass(frozen=True)
class SafeAction:
  slot: int
  x: int
  y: int
  delay: int

  @classmethod
  def parse(cls, value: str) -> "SafeAction":
    pieces = value.split(",")
    if len(pieces) != 4 or any(piece.strip() != piece for piece in pieces):
      raise argparse.ArgumentTypeError("action must be exactly SLOT,X,Y,DELAY")
    try:
      action = cls(*(int(piece) for piece in pieces))
    except ValueError as exc:
      raise argparse.ArgumentTypeError("action values must be base-10 integers") from exc
    action.validate()
    return action

  def validate(self, allow_full_arena: bool = False) -> None:
    if not 1 <= self.slot <= 4:
      raise argparse.ArgumentTypeError("slot must be in [1, 4]")
    if not 0 <= self.x <= 17:
      raise argparse.ArgumentTypeError("x must be in [0, 17]")
    minimum_y = 0 if allow_full_arena else 16
    if not minimum_y <= self.y <= 31:
      label = "full Training Camp arena" if allow_full_arena else "our half"
      raise argparse.ArgumentTypeError(f"y must be in {label}: [{minimum_y}, 31]")
    if not 0 <= self.delay <= 2:
      raise argparse.ArgumentTypeError("delay must be in [0, 2]")

  def values(self) -> Tuple[int, int, int, int]:
    return self.slot, self.x, self.y, self.delay


@dataclass
class GateEvidence:
  label: str
  active_app: Dict[str, Any]
  screenshot_request_ms: float
  captured_monotonic: float
  image_sha256: str
  image_shape_hwc: Sequence[int]
  ratio: str
  trainer_texts: Sequence[str]
  trainer_confidence: float
  game_time: int
  cards: Sequence[str]
  elixir: int
  selected_card: str
  selected_card_cost: int
  detections: int


@dataclass
class LightGateEvidence:
  label: str
  frame_id: int
  captured_monotonic: float
  frame_age_ms: float
  image_sha256: str
  image_shape_hwc: Sequence[int]
  ratio: str
  trainer_anchor_score: float
  training_exit_anchor_score: float


class LightEpisodeGuard:
  """Cheap per-tap episode continuity check built from the start receipt.

  Trainer OCR and full VisualFusion are intentionally absent.  Two static UI
  anchors unique to the already-confirmed Training Camp battle (opponent name
  banner and the training exit button) must remain visually present.  Match
  end overlays, menus, purchases, and ladder screens remove at least one of
  these anchors and therefore fail closed.
  """
  TRAINER_BOX = (0.015, 0.035, 0.58, 0.105)
  EXIT_BOX = (0.000, 0.835, 0.185, 0.950)
  MIN_TRAINER_ANCHOR = 0.68
  MIN_EXIT_ANCHOR = 0.72

  def __init__(self, episode_receipt: Dict[str, Any]):
    baseline = cv2.imread(episode_receipt["_evidence_path"], cv2.IMREAD_COLOR)
    if baseline is None:
      raise GateRejected("could not decode episode evidence image")
    self.ratio = episode_receipt["katacr_ratio_supported"]
    self.baseline_trainer = self._crop_gray(baseline, self.TRAINER_BOX)
    self.baseline_exit = self._crop_gray(baseline, self.EXIT_BOX)
    self.last_frame_id: Optional[int] = None

  @staticmethod
  def _crop_gray(frame: Any, box: Tuple[float, float, float, float]) -> Any:
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = box
    crop = frame[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)]
    if crop.size == 0:
      raise GateRejected("episode anchor crop is empty")
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

  @staticmethod
  def _score(current: Any, baseline: Any) -> float:
    if current.shape != baseline.shape:
      current = cv2.resize(current, baseline.shape[::-1], interpolation=cv2.INTER_AREA)
    score = float(cv2.matchTemplate(current, baseline, cv2.TM_CCOEFF_NORMED)[0, 0])
    return score if math.isfinite(score) else -1.0

  def evaluate(self, label: str, captured: Any) -> LightGateEvidence:
    frame = captured.image
    age = max(0.0, time.monotonic() - float(captured.captured_monotonic))
    if age > MAX_FRESH_FRAME_AGE_SECONDS:
      raise GateRejected(f"{label}: MJPEG frame is stale ({age:.3f}s)")
    frame_id = int(captured.frame_id)
    if self.last_frame_id is not None and frame_id <= self.last_frame_id:
      raise GateRejected(f"{label}: MJPEG frame was replayed ({frame_id})")
    ratio = supported_ratio(frame)
    if ratio != self.ratio:
      raise GateRejected(f"{label}: screen ratio changed or became unsupported")
    trainer_score = self._score(self._crop_gray(frame, self.TRAINER_BOX), self.baseline_trainer)
    exit_score = self._score(self._crop_gray(frame, self.EXIT_BOX), self.baseline_exit)
    if trainer_score < self.MIN_TRAINER_ANCHOR:
      raise GateRejected(f"{label}: Training Camp opponent anchor was lost ({trainer_score:.3f})")
    if exit_score < self.MIN_EXIT_ANCHOR:
      raise GateRejected(f"{label}: Training Camp exit anchor was lost ({exit_score:.3f})")
    self.last_frame_id = frame_id
    return LightGateEvidence(
      label=label,
      frame_id=frame_id,
      captured_monotonic=float(captured.captured_monotonic),
      frame_age_ms=age * 1000.0,
      image_sha256=_image_sha256(frame),
      image_shape_hwc=list(frame.shape),
      ratio=ratio,
      trainer_anchor_score=trainer_score,
      training_exit_anchor_score=exit_score,
    )


def _iso_to_timestamp(value: str) -> float:
  try:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
  except (TypeError, ValueError) as exc:
    raise GateRejected(f"invalid receipt timestamp: {value!r}") from exc
  if parsed.tzinfo is None:
    raise GateRejected("receipt timestamp must include a timezone")
  return parsed.timestamp()


def _sha256_bytes(value: bytes) -> str:
  return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _image_sha256(image: Any) -> str:
  ok, encoded = cv2.imencode(".png", image)
  if not ok:
    raise GateRejected("could not encode screenshot for audit hash")
  return _sha256_bytes(encoded.tobytes())


def _atomic_json(path: Path, payload: Dict[str, Any]) -> None:
  temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
  temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
  os.replace(temp, path)


def _relative_evidence_path(receipt_path: Path, value: Any, field: str) -> Path:
  if not isinstance(value, str) or not value or Path(value).name != value:
    raise GateRejected(f"modal receipt {field} must be a local evidence filename")
  path = receipt_path.parent / value
  if not path.is_file():
    raise GateRejected(f"modal receipt evidence is missing: {path}")
  return path


def load_modal_receipt(path: Path, now: Optional[float] = None) -> Dict[str, Any]:
  """Validate the one-purpose Training Camp confirmation-tap receipt."""
  path = path.expanduser().resolve()
  try:
    receipt = json.loads(path.read_text(encoding="utf-8"))
  except (OSError, json.JSONDecodeError) as exc:
    raise GateRejected(f"could not read modal receipt: {exc}") from exc
  if receipt.get("schema") != MODAL_RECEIPT_SCHEMA:
    raise GateRejected("modal receipt schema mismatch")
  if receipt.get("operation") != "fixed_training_camp_ok_once":
    raise GateRejected("modal receipt operation mismatch")
  if receipt.get("ok") is not True or receipt.get("tapped") is not True:
    raise GateRejected("modal receipt does not prove a successful fixed OK tap")
  for field in ("active_before", "active_after"):
    if (receipt.get(field) or {}).get("bundleId") != CLASH_ROYALE:
      raise GateRejected(f"modal receipt {field} is not Clash Royale")
  scores = receipt.get("match_scores")
  if not isinstance(scores, dict) or set(scores) != {"training_text", "ok_button", "modal"}:
    raise GateRejected("modal receipt match-score fields are incomplete")
  if min(float(value) for value in scores.values()) < 0.985:
    raise GateRejected("modal receipt visual proof score is below threshold")
  tap = receipt.get("tap_relative")
  if not isinstance(tap, list) or len(tap) != 2:
    raise GateRejected("modal receipt fixed tap coordinate is missing")
  expected = (879.0 / 1290.0, 1642.0 / 2796.0)
  if any(abs(float(actual) - wanted) > 1e-6 for actual, wanted in zip(tap, expected)):
    raise GateRejected("modal receipt is not for the fixed Training Camp OK target")
  created = _iso_to_timestamp(receipt.get("created_at"))
  current = time.time() if now is None else now
  age = current - created
  if age < -5 or age > MODAL_RECEIPT_MAX_AGE_SECONDS:
    raise GateRejected(f"modal receipt is not current (age={age:.1f}s)")
  for name in ("before", "after", "proof"):
    evidence = _relative_evidence_path(path, receipt.get(f"{name}_file"), f"{name}_file")
    expected_hash = receipt.get(f"{name}_sha256")
    if not isinstance(expected_hash, str) or _sha256_file(evidence) != expected_hash:
      raise GateRejected(f"modal receipt {name} evidence hash mismatch")
  receipt["_receipt_path"] = str(path)
  receipt["_receipt_sha256"] = _sha256_file(path)
  return receipt


def produce_episode_receipt(
  *,
  modal_receipt_path: Path,
  trainer_event: Dict[str, Any],
  trainer_event_base: Path,
  output_dir: Path,
) -> Path:
  """Create the once-per-battle gate consumed by a resident action runner.

  The shadow/perception process performs expensive Trainer OCR only until it
  emits a two-frame ``trainer_confirmation`` event.  This producer binds that
  event and its image to the already-verified modal receipt.  Per-action code
  subsequently uses cheap visual anchors from this image and never reruns
  Trainer OCR or VisualFusion.
  """
  modal = load_modal_receipt(modal_receipt_path)
  if trainer_event.get("event_schema") != "katacr.trainer_confirmation/v1":
    raise GateRejected("trainer confirmation event schema mismatch")
  if trainer_event.get("event") != "trainer_confirmation":
    raise GateRejected("trainer confirmation event type mismatch")
  if trainer_event.get("training_receipt_sha256") != modal["_receipt_sha256"]:
    raise GateRejected("trainer confirmation is not bound to the modal receipt")
  if int(trainer_event.get("confirmation_frames", 0)) < 2:
    raise GateRejected("Trainer must be confirmed in at least two frames")
  confidence = float(trainer_event.get("trainer_confidence", 0.0))
  texts = trainer_event.get("trainer_texts")
  if not math.isfinite(confidence) or confidence < MIN_TRAINER_CONFIDENCE:
    raise GateRejected("trainer confirmation confidence is too low")
  if not isinstance(texts, list) or not any(
    "trainer" in re.sub(r"[^a-z]", "", str(text).casefold()) for text in texts
  ):
    raise GateRejected("trainer confirmation contains no Trainer text")
  game_time = int(trainer_event.get("game_time", -1))
  if not 0 <= game_time <= MAX_GAME_TIME:
    raise GateRejected("trainer confirmation timer is invalid")
  cards = trainer_event.get("cards")
  elixir = trainer_event.get("elixir")
  if not isinstance(cards, list) or len(cards) != 5 or any(card in {None, "", "empty"} for card in cards):
    raise GateRejected("trainer confirmation hand is incomplete")
  if elixir is None or not 0 <= int(elixir) <= 10:
    raise GateRejected("trainer confirmation elixir is invalid")
  ratio = trainer_event.get("katacr_ratio_supported")
  if ratio not in PART2:
    raise GateRejected("trainer confirmation screen ratio is unsupported")
  evidence_value = trainer_event.get("evidence_path")
  evidence_hash = trainer_event.get("evidence_sha256")
  if not isinstance(evidence_value, str) or not evidence_value:
    raise GateRejected("trainer confirmation evidence path is missing")
  source_evidence = Path(evidence_value).expanduser()
  if not source_evidence.is_absolute():
    source_evidence = trainer_event_base.expanduser().resolve() / source_evidence
  source_evidence = source_evidence.resolve()
  if not source_evidence.is_file() or _sha256_file(source_evidence) != evidence_hash:
    raise GateRejected("trainer confirmation evidence hash mismatch")

  output_dir = output_dir.expanduser().resolve()
  output_dir.mkdir(parents=True, exist_ok=False)
  evidence_copy = output_dir / "episode_start.png"
  shutil.copyfile(source_evidence, evidence_copy)
  created_at = datetime.now(timezone.utc).isoformat()
  identity_payload = {
    "modal_receipt_sha256": modal["_receipt_sha256"],
    "trainer_event_id": trainer_event.get("trainer_confirmation_id"),
    "evidence_sha256": _sha256_file(evidence_copy),
    "created_at": created_at,
  }
  episode_id = hashlib.sha256(
    json.dumps(identity_payload, sort_keys=True, separators=(",", ":")).encode()
  ).hexdigest()
  receipt = {
    "schema": EPISODE_RECEIPT_SCHEMA,
    "event": "training_camp_episode_started",
    "episode_id": episode_id,
    "created_at": created_at,
    "modal_receipt_sha256": modal["_receipt_sha256"],
    "trainer_confirmation_id": trainer_event.get("trainer_confirmation_id"),
    "trainer_texts": texts,
    "trainer_confidence": confidence,
    "confirmation_frames": int(trainer_event["confirmation_frames"]),
    "game_time": game_time,
    "cards": cards,
    "elixir": int(elixir),
    "katacr_ratio_supported": ratio,
    "evidence_file": evidence_copy.name,
    "evidence_sha256": _sha256_file(evidence_copy),
    # Initial deployment is troop-safe.  A future spell-enabled runner may
    # issue a different strongly reviewed receipt with this literal true.
    "allow_full_arena": False,
  }
  receipt_path = output_dir / "episode_receipt.json"
  _atomic_json(receipt_path, receipt)
  return receipt_path


def load_episode_receipt(path: Path, now: Optional[float] = None) -> Dict[str, Any]:
  path = path.expanduser().resolve()
  try:
    receipt = json.loads(path.read_text(encoding="utf-8"))
  except (OSError, json.JSONDecodeError) as exc:
    raise GateRejected(f"could not read episode receipt: {exc}") from exc
  if receipt.get("schema") != EPISODE_RECEIPT_SCHEMA:
    raise GateRejected("episode receipt schema mismatch")
  if receipt.get("event") != "training_camp_episode_started":
    raise GateRejected("episode receipt event mismatch")
  episode_id = receipt.get("episode_id")
  if not isinstance(episode_id, str) or re.fullmatch(r"[0-9a-f]{64}", episode_id) is None:
    raise GateRejected("episode receipt id is invalid")
  created = _iso_to_timestamp(receipt.get("created_at"))
  current = time.time() if now is None else now
  age = current - created
  if age < -5 or age > EPISODE_RECEIPT_MAX_AGE_SECONDS:
    raise GateRejected(f"episode receipt is not current (age={age:.1f}s)")
  if int(receipt.get("confirmation_frames", 0)) < 2:
    raise GateRejected("episode receipt has insufficient Trainer confirmation")
  confidence = float(receipt.get("trainer_confidence", 0.0))
  if not math.isfinite(confidence) or confidence < MIN_TRAINER_CONFIDENCE:
    raise GateRejected("episode receipt Trainer confidence is too low")
  if receipt.get("katacr_ratio_supported") not in PART2:
    raise GateRejected("episode receipt ratio is unsupported")
  modal_hash = receipt.get("modal_receipt_sha256")
  if not isinstance(modal_hash, str) or re.fullmatch(r"[0-9a-f]{64}", modal_hash) is None:
    raise GateRejected("episode receipt modal binding is invalid")
  texts = receipt.get("trainer_texts")
  if not isinstance(texts, list) or not any(
    "trainer" in re.sub(r"[^a-z]", "", str(text).casefold()) for text in texts
  ):
    raise GateRejected("episode receipt has no Trainer identity")
  raw_time = receipt.get("game_time")
  if raw_time is None or isinstance(raw_time, bool) or float(raw_time) != int(raw_time):
    raise GateRejected("episode receipt timer is invalid")
  if not 0 <= int(raw_time) <= MAX_GAME_TIME:
    raise GateRejected("episode receipt timer is outside the safe battle window")
  cards = receipt.get("cards")
  if not isinstance(cards, list) or len(cards) != 5 or any(card in {None, "", "empty"} for card in cards):
    raise GateRejected("episode receipt hand is incomplete")
  raw_elixir = receipt.get("elixir")
  if raw_elixir is None or isinstance(raw_elixir, bool) or float(raw_elixir) != int(raw_elixir):
    raise GateRejected("episode receipt elixir is invalid")
  if not 0 <= int(raw_elixir) <= 10:
    raise GateRejected("episode receipt elixir is invalid")
  allow_full = receipt.get("allow_full_arena")
  if allow_full not in (False, True):
    raise GateRejected("episode receipt arena scope must be a literal boolean")
  if allow_full is True and receipt.get("full_arena_gate") != "training_camp_strong/v1":
    raise GateRejected("full-arena actions require the future strong Training Camp gate")
  evidence = _relative_evidence_path(path, receipt.get("evidence_file"), "evidence_file")
  expected_hash = receipt.get("evidence_sha256")
  if not isinstance(expected_hash, str) or not secrets.compare_digest(_sha256_file(evidence), expected_hash):
    raise GateRejected("episode receipt evidence hash mismatch")
  receipt["_receipt_path"] = str(path)
  receipt["_receipt_sha256"] = _sha256_file(path)
  receipt["_evidence_path"] = str(evidence)
  return receipt


def _suggestion_files(path: Path) -> Tuple[Optional[Path], Path]:
  path = path.expanduser().resolve()
  if path.is_dir():
    return path / "summary.json", path / "steps.jsonl"
  if path.name == "summary.json":
    return path, path.with_name("steps.jsonl")
  if path.name == "steps.jsonl":
    summary = path.with_name("summary.json")
    return summary if summary.exists() else None, path
  raise GateRejected("suggestion receipt must be a shadow output directory, summary.json, or steps.jsonl")


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
  try:
    with path.open("r", encoding="utf-8") as stream:
      for line_number, line in enumerate(stream, 1):
        if not line.strip():
          continue
        try:
          value = json.loads(line)
        except json.JSONDecodeError as exc:
          raise GateRejected(f"invalid suggestion JSONL at line {line_number}") from exc
        if isinstance(value, dict):
          yield value
  except OSError as exc:
    raise GateRejected(f"could not read suggestion receipt: {exc}") from exc


def load_suggestion_receipt(
  path: Path,
  action: SafeAction,
  episode_created_timestamp: float,
  episode_receipt_sha256: str,
  modal_receipt_sha256: str,
  now: Optional[float] = None,
) -> Dict[str, Any]:
  """Require a current, read-only shadow suggestion matching the CLI tuple."""
  summary_path, steps_path = _suggestion_files(path)
  if summary_path is not None:
    try:
      summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
      raise GateRejected(f"could not read shadow summary: {exc}") from exc
    expected = {
      "status": "passed", "mode": "shadow_only", "control": "none",
      "source_kind": "wda_mjpeg_get_only",
    }
    for field, value in expected.items():
      if summary.get(field) != value:
        raise GateRejected(f"shadow summary {field} is not {value!r}")

  matches = []
  for row in _iter_jsonl(steps_path):
    suggestion = row.get("suggestion")
    if row.get("status") != "suggested" or not isinstance(suggestion, dict):
      continue
    values = tuple(suggestion.get(key) for key in ("slot", "x", "y", "delay"))
    if values == action.values():
      matches.append(row)
  if not matches:
    raise GateRejected("the action tuple is not present in the shadow suggestion receipt")
  row = matches[-1]
  suggestion = row["suggestion"]
  if row.get("event_schema") != "katacr.shadow_suggestion/v1":
    raise GateRejected("suggestion event schema mismatch")
  if row.get("event") != "shadow_suggestion":
    raise GateRejected("suggestion event type mismatch")
  suggestion_id = row.get("suggestion_id")
  if not isinstance(suggestion_id, str) or re.fullmatch(r"[0-9a-f]{64}", suggestion_id) is None:
    raise GateRejected("suggestion_id must be a lowercase SHA-256 digest")
  if row.get("training_receipt_sha256") != modal_receipt_sha256:
    raise GateRejected("suggestion is not bound to this Training Camp receipt")
  if row.get("episode_receipt_sha256") != episode_receipt_sha256:
    raise GateRejected("suggestion is not bound to the active Training Camp episode")
  if row.get("mode") != "shadow_only" or row.get("control") != "none":
    raise GateRejected("suggestion was not produced in read-only shadow mode")
  if suggestion.get("safe_own_half") is not True or suggestion.get("eligible_for_future_live") is not True:
    raise GateRejected("shadow suggestion was not marked live-eligible on our half")
  if suggestion.get("advisory_reasons") not in ([], None):
    raise GateRejected("shadow suggestion has advisory rejection reasons")
  cards = row.get("cards")
  if not isinstance(cards, list) or len(cards) != 5:
    raise GateRejected("suggestion receipt has no complete card hand")
  expected_card = suggestion.get("card")
  if not isinstance(expected_card, str) or expected_card in {"", "empty"}:
    raise GateRejected("suggestion receipt card is empty or unknown")
  if cards[action.slot] != expected_card:
    raise GateRejected("suggestion receipt card does not match its selected slot")
  raw_elixir = row.get("elixir")
  if raw_elixir is None or isinstance(raw_elixir, bool):
    raise GateRejected("suggestion receipt has no valid elixir")
  try:
    elixir = int(raw_elixir)
  except (TypeError, ValueError, OverflowError) as exc:
    raise GateRejected("suggestion receipt has no valid elixir") from exc
  if float(raw_elixir) != elixir or not 0 <= elixir <= 10:
    raise GateRejected("suggestion receipt has no valid elixir")
  cost = suggestion.get("elixir_cost")
  if isinstance(cost, bool) or not isinstance(cost, (int, float)) or int(cost) != float(cost):
    raise GateRejected("suggestion receipt card cost is invalid")
  if elixir < int(cost):
    raise GateRejected("suggestion receipt has insufficient elixir")
  captured = _iso_to_timestamp(row.get("captured_at"))
  current = time.time() if now is None else now
  age = current - captured
  if captured + 1 < episode_created_timestamp:
    raise GateRejected("suggestion predates this Training Camp episode receipt")
  if age < -5 or age > SUGGESTION_MAX_AGE_SECONDS:
    raise GateRejected(f"suggestion receipt is stale (age={age:.1f}s)")
  evidence_value = row.get("evidence_path")
  if not isinstance(evidence_value, str) or not evidence_value:
    raise GateRejected("suggestion has no dedicated evidence path")
  evidence_path = Path(evidence_value).expanduser()
  if not evidence_path.is_absolute():
    evidence_path = steps_path.parent / evidence_path
  evidence_path = evidence_path.resolve()
  evidence_sha256 = row.get("evidence_sha256")
  if not evidence_path.is_file() or not isinstance(evidence_sha256, str):
    raise GateRejected("suggestion evidence is missing")
  if _sha256_file(evidence_path) != evidence_sha256:
    raise GateRejected("suggestion evidence hash mismatch")
  raw_time = row.get("game_time")
  if raw_time is None or isinstance(raw_time, bool) or not math.isfinite(float(raw_time)):
    raise GateRejected("suggestion has no valid VisualFusion timer")
  game_time = int(raw_time)
  if float(raw_time) != game_time or not 0 <= game_time <= MAX_GAME_TIME:
    raise GateRejected("suggestion timer indicates an ended or unsafe episode")
  decision_age_ms = row.get("decision_age_ms")
  if (decision_age_ms is None or isinstance(decision_age_ms, bool) or
      not math.isfinite(float(decision_age_ms)) or float(decision_age_ms) > 1000.0):
    raise GateRejected("suggestion decision frame is stale")
  return {
    "row": row,
    "expected_card": expected_card,
    "captured_timestamp": captured,
    "steps_path": str(steps_path),
    "suggestion_id": suggestion_id,
    "evidence_path": str(evidence_path),
    "evidence_sha256": evidence_sha256,
    "game_time": game_time,
    "cards": cards,
    "elixir": elixir,
  }


def supported_ratio(image: Any) -> Optional[str]:
  if image is None or not hasattr(image, "shape") or len(image.shape) < 2:
    return None
  height, width = int(image.shape[0]), int(image.shape[1])
  if min(height, width) <= 0:
    return None
  value = max(height, width) / min(height, width)
  for name, (low, high) in SUPPORTED_RATIOS.items():
    if low <= value <= high:
      return name
  return None


def action_relative_points(action: SafeAction, ratio: str) -> Tuple[Tuple[float, float], Tuple[float, float]]:
  """Translate a safe action exactly as KataCR's InteractEnv._act does."""
  if ratio not in PART2:
    raise GateRejected(f"unsupported KataCR screen ratio: {ratio}")
  card = CARD_BOXES[action.slot]
  card_in_part = (card[0] + card[2] / 2.0, card[1] + card[3] / 2.0)
  p3 = PART3[ratio]
  card_relative = (p3[0] + p3[2] * card_in_part[0], p3[1] + p3[3] * card_in_part[1])

  cell_w = (GRID_PIXEL_END[0] - GRID_PIXEL_ORIGIN[0]) / GRID_SIZE[0]
  cell_h = (GRID_PIXEL_END[1] - GRID_PIXEL_ORIGIN[1]) / GRID_SIZE[1]
  arena_pixel = (
    GRID_PIXEL_ORIGIN[0] + action.x * cell_w,
    GRID_PIXEL_ORIGIN[1] + action.y * cell_h,
  )
  arena_in_part = (arena_pixel[0] / GRID_IMAGE_SIZE[0], arena_pixel[1] / GRID_IMAGE_SIZE[1])
  p2 = PART2[ratio]
  arena_relative = (p2[0] + p2[2] * arena_in_part[0], p2[1] + p2[3] * arena_in_part[1])
  if not all(0.0 <= value <= 1.0 for value in (*card_relative, *arena_relative)):
    raise GateRejected("derived KataCR tap coordinate escaped the screen")
  return card_relative, arena_relative


def _flatten_ocr(result: Any) -> Sequence[Tuple[str, float]]:
  values = []
  if not isinstance(result, list):
    return values
  pages = result if result and isinstance(result[0], list) else [result]
  for page in pages:
    if not isinstance(page, list):
      continue
    for item in page:
      try:
        text, confidence = item[1]
        values.append((str(text), float(confidence)))
      except (IndexError, TypeError, ValueError):
        continue
  return values


class BattleGateRuntime:
  """Heavy vision runtime shared across the two independent tap gates."""
  def __init__(self, source_root: Path, checkpoint_root: Path, paddleocr_root: Path):
    ios_dir = Path(__file__).resolve().parent
    if str(ios_dir) not in sys.path:
      sys.path.insert(0, str(ios_dir))
    import training_camp_shadow as shadow

    # The small phone-I/O adapter package exists beside this script and the
    # complete KataCR package exists under source_root.  Perception must load
    # the latter.  Move it to index zero even when a parent process already put
    # it later on sys.path; Python otherwise picks the local adapter package.
    source_text = str(source_root)
    filtered_path = []
    for entry in sys.path:
      if entry == source_text:
        continue
      candidate_root = Path(entry or os.getcwd()).resolve()
      # Full KataCR is a namespace package (no top-level __init__.py).  A
      # regular adapter package later on sys.path otherwise wins even though
      # source_root is inserted first, per Python's namespace resolution rules.
      if (candidate_root / "katacr/__init__.py").is_file() and candidate_root != source_root:
        continue
      filtered_path.append(entry)
    sys.path[:] = filtered_path
    sys.path.insert(0, source_text)
    shadow._load_target_checkout(source_root)  # checked import root; no phone control
    self.patches = shadow.KataCRRuntimePatches(checkpoint_root, paddleocr_root)
    self.patches.__enter__()
    try:
      from katacr.policy.perceptron.sar_builder import SARBuilder
      from katacr.constants.card_list import card2elixir
      self.sar = SARBuilder(verbose=False)
      self.card2elixir = card2elixir
    except BaseException:
      self.patches.__exit__(*sys.exc_info())
      raise

  def close(self) -> None:
    self.patches.__exit__(None, None, None)

  def evaluate(self, label: str, frame: Any, active_app: Dict[str, Any], request_ms: float,
               captured_monotonic: float, action: SafeAction, expected_card: str) -> GateEvidence:
    if active_app.get("bundleId") != CLASH_ROYALE:
      raise GateRejected(f"{label}: Clash Royale is not foreground")
    ratio = supported_ratio(frame)
    if ratio is None:
      raise GateRejected(f"{label}: unsupported screenshot ratio")
    if request_ms > SCREENSHOT_MAX_REQUEST_SECONDS * 1000.0:
      raise GateRejected(f"{label}: screenshot request was too slow ({request_ms:.0f}ms)")

    height, width = frame.shape[:2]
    trainer_crop = frame[int(0.035 * height):int(0.105 * height), 0:int(0.66 * width)]
    ocr_result = self.sar.visual_fusion.ocr(trainer_crop, pil=False)
    texts = _flatten_ocr(ocr_result)
    trainer_matches = [(text, conf) for text, conf in texts if "trainer" in re.sub(r"[^a-z]", "", text.lower())]
    if not trainer_matches:
      raise GateRejected(f"{label}: opponent OCR did not identify Trainer")
    trainer_confidence = max(conf for _, conf in trainer_matches)
    if trainer_confidence < MIN_TRAINER_CONFIDENCE:
      raise GateRejected(f"{label}: Trainer OCR confidence is too low ({trainer_confidence:.3f})")

    updated = self.sar.update(frame)
    if updated is None:
      raise GateRejected(f"{label}: perception did not produce tracked arena detections")
    info, _ = updated
    raw_time = info.get("time")
    if raw_time is None or not math.isfinite(float(raw_time)):
      raise GateRejected(f"{label}: battle timer was not recognized")
    game_time = int(raw_time)
    if not 0 <= game_time <= MAX_GAME_TIME:
      raise GateRejected(f"{label}: battle is ending, ended, or timer is invalid ({game_time})")
    cards = list(info.get("cards") or [])
    if len(cards) != 5 or any(not isinstance(card, str) or card in {"", "empty"} for card in cards):
      raise GateRejected(f"{label}: card hand is incomplete: {cards}")
    if len(set(cards)) != len(cards):
      raise GateRejected(f"{label}: duplicate card classification is unsafe: {cards}")
    if cards[action.slot] != expected_card:
      raise GateRejected(
        f"{label}: slot {action.slot} changed ({cards[action.slot]!r} != {expected_card!r})"
      )
    raw_elixir = info.get("elixir")
    if raw_elixir is None or int(raw_elixir) != float(raw_elixir) or not 0 <= int(raw_elixir) <= 10:
      raise GateRejected(f"{label}: elixir was not recognized safely: {raw_elixir!r}")
    elixir = int(raw_elixir)
    cost = self.card2elixir.get(expected_card)
    if not isinstance(cost, int):
      raise GateRejected(f"{label}: unknown elixir cost for {expected_card!r}")
    if elixir < cost:
      raise GateRejected(f"{label}: insufficient elixir ({elixir} < {cost})")
    detections = len(info["arena"].get_data())
    if detections <= 0:
      raise GateRejected(f"{label}: no arena detections")
    return GateEvidence(
      label=label,
      active_app=active_app,
      screenshot_request_ms=request_ms,
      captured_monotonic=captured_monotonic,
      image_sha256=_image_sha256(frame),
      image_shape_hwc=list(frame.shape),
      ratio=ratio,
      trainer_texts=[text for text, _ in texts],
      trainer_confidence=trainer_confidence,
      game_time=game_time,
      cards=cards,
      elixir=elixir,
      selected_card=expected_card,
      selected_card_cost=cost,
      detections=detections,
    )


def _capture(client: Any) -> Tuple[Any, Dict[str, Any], float, float]:
  active_before = client.active_app()
  if active_before.get("bundleId") != CLASH_ROYALE:
    raise GateRejected(f"Clash Royale is not foreground: {active_before}")
  started = time.perf_counter()
  frame = client.screenshot()
  request_ms = (time.perf_counter() - started) * 1000.0
  captured = time.monotonic()
  active_after = client.active_app()
  if active_after.get("bundleId") != CLASH_ROYALE:
    raise GateRejected(f"Clash Royale left foreground during screenshot: {active_after}")
  return frame, active_after, request_ms, captured


def _assert_gate_still_fresh(client: Any, evidence: GateEvidence) -> None:
  active = client.active_app()
  if active.get("bundleId") != CLASH_ROYALE:
    raise GateRejected(f"{evidence.label}: app changed before input: {active}")
  age = time.monotonic() - evidence.captured_monotonic
  if age > GATE_MAX_AGE_SECONDS:
    raise GateRejected(f"{evidence.label}: inspected screenshot became stale ({age:.2f}s)")


def _light_capture(client: Any, frame_source: Any, guard: LightEpisodeGuard,
                   label: str) -> Tuple[Any, LightGateEvidence]:
  active = client.active_app()
  if active.get("bundleId") != CLASH_ROYALE:
    raise GateRejected(f"{label}: Clash Royale is not foreground: {active}")
  captured = frame_source.read_fresh()
  evidence = guard.evaluate(label, captured)
  active_after = client.active_app()
  if active_after.get("bundleId") != CLASH_ROYALE:
    raise GateRejected(f"{label}: app changed while checking fresh frame: {active_after}")
  return captured.image, evidence


def _assert_light_gate_still_fresh(client: Any, evidence: LightGateEvidence) -> None:
  active = client.active_app()
  if active.get("bundleId") != CLASH_ROYALE:
    raise GateRejected(f"{evidence.label}: app changed before input: {active}")
  age = time.monotonic() - evidence.captured_monotonic
  if age > MAX_FRESH_FRAME_AGE_SECONDS:
    raise GateRejected(f"{evidence.label}: MJPEG gate became stale ({age:.3f}s)")


def _save_image(path: Path, image: Any) -> None:
  if not cv2.imwrite(str(path), image):
    raise GateRejected(f"could not save evidence image: {path}")


def _claim_suggestion_once(
  steps_path: Path, suggestion_id: str, action: SafeAction, output_dir: Path
) -> Path:
  """Atomically prevent replay of one model suggestion across runner restarts."""
  claim_dir = steps_path.parent / "consumed_actions"
  claim_dir.mkdir(mode=0o700, exist_ok=True)
  claim = claim_dir / f"{suggestion_id}.json"
  payload = {
    "schema": ACTION_RESULT_SCHEMA,
    "status": "claimed",
    "suggestion_id": suggestion_id,
    "action": list(action.values()),
    "output_dir": str(output_dir),
    "claimed_at": datetime.now(timezone.utc).isoformat(),
  }
  try:
    descriptor = os.open(claim, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
  except FileExistsError as exc:
    raise GateRejected(f"this model suggestion has already been consumed: {claim}") from exc
  with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
    json.dump(payload, stream, ensure_ascii=False, indent=2)
    stream.write("\n")
  return claim


class SafeActionExecutor:
  """Low-latency two-tap component for a preloaded resident runner.

  Full Trainer OCR and VisualFusion happen once upstream when the episode
  receipt is produced.  Per action, this component consumes the existing
  VisualFusion suggestion event and performs only fresh-MJPEG static-anchor
  checks plus foreground-app checks.  Any rejection faults the component;
  the enclosing runner must stop rather than retrying a partial action.
  """
  def __init__(
    self,
    *,
    client: Any,
    frame_source: Any,
    episode_receipt_path: Path,
    actual_action_sink: Optional[Any] = None,
    guard_factory: Any = LightEpisodeGuard,
  ):
    self.client = client
    self.frame_source = frame_source
    self.episode_receipt_path = episode_receipt_path.expanduser().resolve()
    self.actual_action_sink = actual_action_sink
    self.guard_factory = guard_factory
    self.episode: Optional[Dict[str, Any]] = None
    self.guard: Optional[LightEpisodeGuard] = None
    self.opened = False
    self.closed = False
    self.faulted = False
    self.last_game_time: Optional[int] = None

  def open(self) -> "SafeActionExecutor":
    if self.closed:
      raise GateRejected("executor is already closed")
    if self.opened:
      return self
    self.episode = load_episode_receipt(self.episode_receipt_path)
    self.guard = self.guard_factory(self.episode)
    self.client.status()
    # Deliberately no bundle id: attach to the already-foreground app and do
    # not expose launch/activate behavior through this component.
    self.client.session()
    active = self.client.active_app()
    if active.get("bundleId") != CLASH_ROYALE:
      raise GateRejected(f"Clash Royale is not foreground when opening executor: {active}")
    self.last_game_time = int(self.episode["game_time"])
    self.opened = True
    return self

  def execute_action(
    self, *, action: SafeAction, suggestion_receipt_path: Path, output_dir: Path
  ) -> Dict[str, Any]:
    if not self.opened or self.episode is None or self.guard is None:
      raise GateRejected("executor must be opened before executing an action")
    if self.closed or self.faulted:
      raise GateRejected("executor is closed or faulted; retries are forbidden")
    action.validate(allow_full_arena=self.episode.get("allow_full_arena") is True)
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    result_path = output_dir / "result.json"
    result: Dict[str, Any] = {
      "schema": ACTION_RESULT_SCHEMA,
      "status": "initializing",
      "action": list(action.values()),
      "taps_sent": 0,
      "started_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_json(result_path, result)
    try:
      episode_created = _iso_to_timestamp(self.episode["created_at"])
      suggestion = load_suggestion_receipt(
        suggestion_receipt_path,
        action,
        episode_created_timestamp=episode_created,
        episode_receipt_sha256=self.episode["_receipt_sha256"],
        modal_receipt_sha256=self.episode["modal_receipt_sha256"],
      )
      expected_card = suggestion["expected_card"]
      result.update(
        episode_receipt=str(self.episode_receipt_path),
        episode_receipt_sha256=self.episode["_receipt_sha256"],
        modal_receipt_sha256=self.episode["modal_receipt_sha256"],
        suggestion_receipt=suggestion["steps_path"],
        suggestion_id=suggestion["suggestion_id"],
        suggestion_evidence=suggestion["evidence_path"],
        suggestion_evidence_sha256=suggestion["evidence_sha256"],
        expected_card=expected_card,
      )

      game_time = suggestion["game_time"]
      if self.last_game_time is not None:
        delta = game_time - self.last_game_time
        if not 0 <= delta <= MAX_TIMER_STEP:
          raise GateRejected(
            f"VisualFusion timer discontinuity ({self.last_game_time} -> {game_time})"
          )
      before, before_gate = _light_capture(
        self.client, self.frame_source, self.guard, "before_select"
      )
      _save_image(output_dir / "before.png", before)
      card_relative, arena_relative = action_relative_points(action, before_gate.ratio)
      width, height = self.client.size_points()
      card_points = (card_relative[0] * (width - 1), card_relative[1] * (height - 1))
      arena_points = (arena_relative[0] * (width - 1), arena_relative[1] * (height - 1))
      result.update(
        before_gate=asdict(before_gate),
        derived_card_relative=list(card_relative),
        derived_arena_relative=list(arena_relative),
        derived_card_points=list(card_points),
        derived_arena_points=list(arena_points),
      )
      _atomic_json(result_path, result)

      claim = _claim_suggestion_once(
        Path(suggestion["steps_path"]), suggestion["suggestion_id"], action, output_dir
      )
      result["one_time_claim"] = str(claim)
      _assert_light_gate_still_fresh(self.client, before_gate)
      os.environ["KATACR_CONTROL"] = "wda"
      os.environ["KATACR_ENABLE_LIVE_TAPS"] = "YES"
      os.environ.pop("KATACR_TAP_MODE", None)
      self.client.tap(*card_points)
      result["taps_sent"] = 1
      result["status"] = "card_selected"
      _atomic_json(result_path, result)

      # Selection needs only a short UI settle.  The model's delay field is a
      # future-frame safety threshold, not a sleep duration.
      time.sleep(0.05)
      between, between_gate = _light_capture(
        self.client, self.frame_source, self.guard, "before_place"
      )
      _save_image(output_dir / "between.png", between)
      if between_gate.image_sha256 == before_gate.image_sha256:
        raise GateRejected("before_place screenshot is not a new visual frame")
      if between_gate.ratio != before_gate.ratio:
        raise GateRejected("screen ratio changed between taps")
      result["between_gate"] = asdict(between_gate)
      _atomic_json(result_path, result)

      _assert_light_gate_still_fresh(self.client, between_gate)
      self.client.tap(*arena_points)
      result["taps_sent"] = 2
      result["status"] = "placed_once"
      actual_action = {
        "card_id": action.slot,
        "xy": [action.x, action.y],
        "offset": 0,
        "source": "known_executed_action",
        "suggestion_id": suggestion["suggestion_id"],
      }
      if self.actual_action_sink is not None:
        recorder = getattr(self.actual_action_sink, "record_executed_action", None)
        if callable(recorder):
          recorder(card_id=action.slot, xy=[action.x, action.y], offset=0)
        elif callable(self.actual_action_sink):
          self.actual_action_sink(actual_action)
        else:
          raise GateRejected("actual_action_sink has no record_executed_action interface")
      result["actual_action"] = actual_action
      _atomic_json(result_path, result)

      after, after_gate = _light_capture(
        self.client, self.frame_source, self.guard, "after_place"
      )
      _save_image(output_dir / "after.png", after)
      self.last_game_time = game_time
      result.update(
        status="passed",
        after_gate=asdict(after_gate),
        finished_at=datetime.now(timezone.utc).isoformat(),
      )
      _atomic_json(result_path, result)
      return result
    except BaseException as exc:
      self.faulted = True
      result.update(
        status="failed_closed",
        error_type=type(exc).__name__,
        error=str(exc),
        finished_at=datetime.now(timezone.utc).isoformat(),
      )
      _atomic_json(result_path, result)
      raise
    finally:
      os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)
      os.environ["KATACR_CONTROL"] = "none"
      os.environ["KATACR_TAP_MODE"] = "dry"

  def close(self) -> None:
    if self.closed:
      return
    self.closed = True
    os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)
    os.environ["KATACR_CONTROL"] = "none"
    os.environ["KATACR_TAP_MODE"] = "dry"
    try:
      self.client.delete_session()
    except BaseException:
      pass


def execute_one(
  *,
  action: SafeAction,
  episode_receipt_path: Path,
  suggestion_receipt_path: Path,
  output_dir: Path,
  client: Any,
  frame_source: Any,
  actual_action_sink: Optional[Any] = None,
) -> Dict[str, Any]:
  """Compatibility wrapper for one action; resident runners use the class."""
  executor = SafeActionExecutor(
    client=client,
    frame_source=frame_source,
    episode_receipt_path=episode_receipt_path,
    actual_action_sink=actual_action_sink,
  )
  try:
    executor.open()
    return executor.execute_action(
      action=action,
      suggestion_receipt_path=suggestion_receipt_path,
      output_dir=output_dir,
    )
  finally:
    executor.close()


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--action", required=True, type=SafeAction.parse, metavar="SLOT,X,Y,DELAY")
  parser.add_argument("--episode-receipt", required=True, type=Path)
  parser.add_argument("--suggestion-receipt", required=True, type=Path)
  parser.add_argument("--output-dir", required=True, type=Path)
  return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
  args = build_parser().parse_args(argv)
  os.environ.setdefault("JAX_PLATFORMS", "cpu")
  os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
  os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
  os.environ.setdefault("MPLBACKEND", "Agg")
  os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/katacr-one-action-mpl")
  os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/katacr-one-action-cache")
  os.environ.setdefault("YOLO_CONFIG_DIR", "/private/tmp/katacr-one-action-yolo")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)
  os.environ["KATACR_CONTROL"] = "none"
  os.environ["KATACR_TAP_MODE"] = "dry"

  project_root = Path(__file__).resolve().parents[1]
  if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
  from katacr.policy.env.ios_io import WDAClient
  ios_dir = Path(__file__).resolve().parent
  if str(ios_dir) not in sys.path:
    sys.path.insert(0, str(ios_dir))
  from training_camp_shadow import ReadOnlyMjpegSource

  client = WDAClient(timeout=30)
  frame_source = ReadOnlyMjpegSource("http://127.0.0.1:9100", read_timeout=2.0)
  try:
    result = execute_one(
      action=args.action,
      episode_receipt_path=args.episode_receipt.expanduser().resolve(),
      suggestion_receipt_path=args.suggestion_receipt.expanduser().resolve(),
      output_dir=args.output_dir.expanduser().resolve(),
      client=client,
      frame_source=frame_source,
    )
  except BaseException as exc:
    print(json.dumps({"ok": False, "error_type": type(exc).__name__, "error": str(exc)}, ensure_ascii=False, indent=2))
    return 2
  finally:
    frame_source.close()
  print(json.dumps(result, ensure_ascii=False, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
