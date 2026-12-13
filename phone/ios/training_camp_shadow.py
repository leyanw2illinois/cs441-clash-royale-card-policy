#!/usr/bin/env python3
"""Safe, read-only KataCR policy shadow runner for iPhone screenshots.

This program deliberately has no control backend.  It can read either one
image (optionally repeated to exercise the stateful perception stack) or a
finite number of frames from WDA's MJPEG endpoint.  Its only output is a JSONL
stream of observations and policy suggestions plus first/last evidence images.

It does *not* create a WDA session and it never launches, activates, taps,
drags, presses Home, or otherwise changes phone state.  The original KataCR
checkout is imported read-only; Mac-specific checkpoint and OCR locations are
patched only in this process before SARBuilder is constructed.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import secrets
import sys
import threading
import time
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple
from urllib.parse import urlparse


DEFAULT_SOURCE_ROOT = Path("/Users/leyanwang/tools/KataCR")
DEFAULT_CHECKPOINT_ROOT = Path("~/tools/KataCR-mac-checkpoints").expanduser()
DEFAULT_PADDLEOCR_ROOT = Path("~/tools/KataCR-paddleocr/paddleocr").expanduser()
DEFAULT_POLICY_RELATIVE = Path(
  "Policy/StARformer_3L_v0.8_golem_ai_cnn_blocks__nbc128__ep30__step50__0__20240512_181646/ckpt"
)
IOS_ELIXIR_BBOX = (0.267, 0.855, 0.065, 0.145)
SUPPORTED_RATIOS = {"2.13": (2.13, 2.14), "2.16": (2.16, 2.17), "2.22": (2.22, 2.23)}
MAX_FRAMES = 600
MIN_WARMUP_FRAMES = 4
MAX_RECEIPT_AGE_SECONDS = 60.0
MIN_CONFIRMATION_MATCH = 0.985
TRAINER_CONFIRM_FRAMES = 2
TRAINER_OCR_MAX_FRAMES = 2
MAX_ACTION_OFFSET_FRAMES = 20
MAX_SOURCE_FRAME_GAP = 24
MAX_DECISION_AGE_MS = 1000.0
CLASH_ROYALE_BUNDLE = "com.supercell.scroll"
TRAINING_RECEIPT_SCHEMA = "katacr.training_camp_modal_tap/v1"
TRAINING_RECEIPT_OPERATION = "fixed_training_camp_ok_once"
SUGGESTION_EVENT_SCHEMA = "katacr.shadow_suggestion/v1"
CARD_CORRECTION_SCHEMA = "katacr.known_deck_card_correction/v1"
CARD_PROFILE_PATH = Path(__file__).resolve().parent / "card_db/hog_26_current.json"


def _load_card_profile(path: Path) -> Tuple[Dict[str, Any], Tuple[str, ...], Dict[str, int]]:
  """Load the audited live-deck mapping that overlays the stale checkpoint."""
  try:
    encoded = path.read_bytes()
    profile = json.loads(encoded)
  except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
    raise RuntimeError(f"card profile is unreadable: {path}") from exc
  if not isinstance(profile, dict) or profile.get("schema") != "katacr.card_profile/v1":
    raise RuntimeError("card profile schema is not supported")
  labels = profile.get("policy_labels")
  cards = profile.get("cards")
  if (not isinstance(labels, list) or len(labels) != 8 or
      not all(isinstance(label, str) and label for label in labels) or
      len(set(labels)) != len(labels)):
    raise RuntimeError("card profile must contain eight unique policy labels")
  if not isinstance(cards, list) or len(cards) != len(labels):
    raise RuntimeError("card profile cards must match the eight policy labels")
  costs: Dict[str, int] = {}
  variants = set()
  for card in cards:
    if not isinstance(card, dict):
      raise RuntimeError("card profile entries must be objects")
    label = card.get("policy_label")
    variant = card.get("live_variant")
    cost = card.get("elixir")
    if (label not in labels or label in costs or not isinstance(variant, str) or
        not variant or variant in variants or isinstance(cost, bool) or
        not isinstance(cost, int) or cost not in range(1, 5)):
      raise RuntimeError("card profile contains a duplicate or invalid card entry")
    costs[label] = cost
    variants.add(variant)
  if set(costs) != set(labels):
    raise RuntimeError("card profile entries do not cover every policy label")
  profile["sha256"] = hashlib.sha256(encoded).hexdigest()
  return profile, tuple(labels), costs

# The deck is pinned by the user's current RoyaleAPI replay export.  Hero and
# evolution art is deliberately collapsed to the base labels understood by
# the 2024 KataCR policy/checkpoint.  The audited JSON is the runtime source of
# truth, so an official-name/variant update cannot silently diverge from the
# live decoder.
CARD_PROFILE, HOG_26_DECK, HOG_26_COSTS = _load_card_profile(CARD_PROFILE_PATH)
CARD_CORRECTION_MIN_MARGIN = 2.0
CARD_COST_MIN_CONFIDENCE = 0.50
CARD_COST_THRESHOLD = 190
CARD_COST_CROP_Y = (0.70, 0.89)
# Keep enough horizontal badge background for a nearly square crop before
# the 32x32 checkpoint input, and preserve the thin antialiased white strokes.
# Audited on six stable saved frames (24 costs, minimum confidence .9162);
# the former 28x38/210 crop misread Ice Spirit's 1 as 2 with confidence .5616.
CARD_COST_CROP_HALF_WIDTH = 18.0 / 600.0
# Opt-in (live ``--hand-art-veto``).  Chosen on dev data only
# (perception_20261108): the highest *benign* disagreement -- the 2024 art
# model unsure of today's Musketeer portrait, cost-forced correctly -- was
# 0.906 on the October bot recordings and 0.924 on November live
# screenshots; cost-misread false accepts sit at ~1.0.
HAND_ART_CONTRADICTION_VETO = 0.98

_LIVE_ENV_KEYS = ("KATACR_ENABLE_LIVE_TAPS", "KATACR_ALLOW_FILE_LIVE_CONTROL")


def enforce_shadow_environment(env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
  """Force all KataCR control gates shut and return removed live settings.

  ``env`` exists for pure unit testing.  The real process always uses
  ``os.environ``.  Literal removal matters because the phone adapter requires
  an exact ``YES`` opt-in and we do not want a parent shell's opt-in inherited.
  """
  if env is None:
    env = os.environ
  removed = {key: env[key] for key in _LIVE_ENV_KEYS if key in env}
  for key in _LIVE_ENV_KEYS:
    env.pop(key, None)
  env["KATACR_CONTROL"] = "none"
  env["KATACR_TAP_MODE"] = "dry"
  env["JAX_PLATFORMS"] = "cpu"
  env["JAX_PLATFORM_NAME"] = "cpu"
  env["CUDA_VISIBLE_DEVICES"] = ""
  return removed


def assert_shadow_environment(env: Optional[Dict[str, str]] = None) -> None:
  """Fail closed if any code in the process re-arms device control."""
  if env is None:
    env = os.environ
  if env.get("KATACR_CONTROL") != "none":
    raise RuntimeError("shadow safety invariant failed: KATACR_CONTROL must be 'none'")
  if env.get("KATACR_TAP_MODE") != "dry":
    raise RuntimeError("shadow safety invariant failed: KATACR_TAP_MODE must be 'dry'")
  armed = [key for key in _LIVE_ENV_KEYS if key in env]
  if armed:
    raise RuntimeError(f"shadow safety invariant failed: live-control variables present: {armed}")


def _bounded_int(name: str, minimum: int, maximum: int):
  def parse(value: str) -> int:
    try:
      number = int(value)
    except ValueError as exc:
      raise argparse.ArgumentTypeError(f"{name} must be an integer") from exc
    if not minimum <= number <= maximum:
      raise argparse.ArgumentTypeError(f"{name} must be in [{minimum}, {maximum}]")
    return number
  return parse


def _http_url(value: str) -> str:
  parsed = urlparse(value)
  if parsed.scheme != "http" or not parsed.netloc:
    raise argparse.ArgumentTypeError("MJPEG URL must use plain HTTP on local port 9100")
  if parsed.username or parsed.password:
    raise argparse.ArgumentTypeError("credentials are not allowed in the MJPEG URL")
  try:
    port = parsed.port
  except ValueError as exc:
    raise argparse.ArgumentTypeError("MJPEG URL has an invalid port") from exc
  if parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or port != 9100:
    raise argparse.ArgumentTypeError("MJPEG URL is restricted to localhost:9100")
  if parsed.path not in {"", "/"} or parsed.params or parsed.query or parsed.fragment:
    raise argparse.ArgumentTypeError("MJPEG URL must not contain a path, query, or fragment")
  return value


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    description="Read-only KataCR Training Camp shadow inference (never controls the phone)."
  )
  source = parser.add_mutually_exclusive_group(required=True)
  source.add_argument("--image", type=Path, help="offline full-screen image (BGR via OpenCV)")
  source.add_argument(
    "--wda", action="store_true",
    help="read a finite sample from WDA's MJPEG port; no WDA HTTP control/session is used",
  )
  parser.add_argument(
    "--repeat", type=_bounded_int("repeat", 1, MAX_FRAMES), default=1,
    help="repeat --image this many times to warm stateful perception (default: 1)",
  )
  parser.add_argument(
    "--max-frames", type=_bounded_int("max-frames", 1, MAX_FRAMES), default=20,
    help=f"finite frame limit for --wda (default: 20, maximum: {MAX_FRAMES})",
  )
  parser.add_argument(
    "--warmup-frames", type=_bounded_int("warmup-frames", 2, 100), default=MIN_WARMUP_FRAMES,
    help="successful perception frames required before a suggestion (default: 4)",
  )
  parser.add_argument(
    "--decision-stride", type=_bounded_int("decision-stride", 1, 10), default=2,
    help="run SAR/policy every N successful perception frames (default: 2)",
  )
  parser.add_argument("--wda-mjpeg", type=_http_url, default="http://127.0.0.1:9100")
  parser.add_argument(
    "--training-receipt", type=Path, default=None,
    help=("fresh receipt.json from tap_training_ok_once.py; mandatory for --wda, "
          "optional for offline shadow diagnostics"),
  )
  parser.add_argument(
    "--read-timeout", type=float, default=3.0,
    help="seconds to wait for a fresh MJPEG frame (0.1..30, default: 3)",
  )
  parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
  parser.add_argument("--checkpoints-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT)
  parser.add_argument("--paddleocr-root", type=Path, default=DEFAULT_PADDLEOCR_ROOT)
  parser.add_argument(
    "--policy-dir", type=Path, default=None,
    help="portable policy checkpoint manager directory; defaults under --checkpoints-root",
  )
  parser.add_argument("--policy-epoch", type=_bounded_int("policy-epoch", 0, 999), default=3)
  parser.add_argument(
    "--torch-device", choices=("auto", "cpu", "mps"), default="auto",
    help="YOLO inference device; auto selects Apple MPS when available",
  )
  parser.add_argument("--rtg", type=float, default=3.0)
  parser.add_argument(
    "--max-action-offset-frames",
    type=_bounded_int("max-action-offset-frames", 1, MAX_ACTION_OFFSET_FRAMES),
    default=MAX_ACTION_OFFSET_FRAMES,
    help=("largest ActionBuilder offset accepted for audited history repair "
          f"(default/max: {MAX_ACTION_OFFSET_FRAMES})"),
  )
  parser.add_argument(
    "--max-source-frame-gap",
    type=_bounded_int("max-source-frame-gap", 1, 30),
    default=MAX_SOURCE_FRAME_GAP,
    help="largest live MJPEG frame-id gap accepted as continuous cadence",
  )
  parser.add_argument(
    "--max-decision-age-ms", type=float, default=MAX_DECISION_AGE_MS,
    help="maximum live capture-to-suggestion age (100..2000 ms)",
  )
  parser.add_argument("--output-dir", type=Path, default=None)
  return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
  args = build_parser().parse_args(argv)
  if not 0.1 <= args.read_timeout <= 30.0:
    raise ValueError("--read-timeout must be in [0.1, 30]")
  if not math.isfinite(args.max_decision_age_ms) or not 100 <= args.max_decision_age_ms <= 2000:
    raise ValueError("--max-decision-age-ms must be finite and in [100, 2000]")
  if not math.isfinite(args.rtg) or not 1.0 <= args.rtg <= 20.0:
    raise ValueError("--rtg must be finite and in [1, 20]")
  args.source_root = args.source_root.expanduser().resolve()
  args.checkpoints_root = args.checkpoints_root.expanduser().resolve()
  args.paddleocr_root = args.paddleocr_root.expanduser().resolve()
  if args.policy_dir is None:
    args.policy_dir = args.checkpoints_root / DEFAULT_POLICY_RELATIVE
  else:
    args.policy_dir = args.policy_dir.expanduser().resolve()
  if args.image is not None:
    args.image = args.image.expanduser().resolve()
  if args.training_receipt is not None:
    args.training_receipt = args.training_receipt.expanduser().resolve()
  if args.wda and args.training_receipt is None:
    raise ValueError("--wda requires a fresh --training-receipt from this Training Camp entry")
  if args.output_dir is not None:
    args.output_dir = args.output_dir.expanduser().resolve()
  return args


def _sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _parse_utc_timestamp(value: Any, field: str) -> datetime:
  if not isinstance(value, str):
    raise ValueError(f"receipt {field} must be an ISO-8601 string")
  try:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
  except ValueError as exc:
    raise ValueError(f"receipt {field} is not valid ISO-8601") from exc
  if parsed.tzinfo is None or parsed.utcoffset() is None:
    raise ValueError(f"receipt {field} must include a UTC offset")
  return parsed.astimezone(timezone.utc)


def validate_training_receipt(
  path: Path,
  *,
  now: Optional[datetime] = None,
  max_age_seconds: float = MAX_RECEIPT_AGE_SECONDS,
) -> Dict[str, Any]:
  """Validate a fresh, self-contained modal-tap receipt and all evidence hashes.

  Evidence names are deliberately basename-only and resolved inside the
  receipt directory.  This prevents a receipt from turning hash verification
  into an arbitrary-file reader.  The receipt is an operator safety gate, not
  an authentication primitive, so the exact schema and operation are pinned.
  """
  if (not math.isfinite(max_age_seconds) or max_age_seconds <= 0 or
      max_age_seconds > MAX_RECEIPT_AGE_SECONDS):
    raise ValueError(f"receipt max age must be in (0, {MAX_RECEIPT_AGE_SECONDS}]")
  original_path = Path(path).expanduser()
  if original_path.is_symlink():
    raise ValueError(f"training receipt must not be a symlink: {original_path}")
  path = original_path.resolve()
  if not path.is_file():
    raise ValueError(f"training receipt is not a regular file: {path}")
  try:
    receipt = json.loads(path.read_text(encoding="utf-8"))
  except (OSError, UnicodeError, json.JSONDecodeError) as exc:
    raise ValueError(f"could not parse training receipt: {path}") from exc
  if not isinstance(receipt, dict):
    raise ValueError("training receipt must contain one JSON object")
  if receipt.get("schema") != TRAINING_RECEIPT_SCHEMA:
    raise ValueError(f"unsupported training receipt schema: {receipt.get('schema')!r}")
  if receipt.get("operation") != TRAINING_RECEIPT_OPERATION:
    raise ValueError(f"unexpected training receipt operation: {receipt.get('operation')!r}")
  if receipt.get("ok") is not True or receipt.get("tapped") is not True:
    raise ValueError("training receipt does not prove one successful modal tap")

  for field in ("active_before", "active_after"):
    active = receipt.get(field)
    if not isinstance(active, dict) or active.get("bundleId") != CLASH_ROYALE_BUNDLE:
      raise ValueError(f"receipt {field} does not identify Clash Royale")

  scores = receipt.get("match_scores")
  required_scores = ("training_text", "ok_button", "modal")
  if not isinstance(scores, dict):
    raise ValueError("receipt match_scores must be an object")
  clean_scores = {}
  for name in required_scores:
    value = scores.get(name)
    if isinstance(value, bool):
      raise ValueError(f"receipt match score {name} is not numeric")
    try:
      number = float(value)
    except (TypeError, ValueError) as exc:
      raise ValueError(f"receipt match score {name} is not numeric") from exc
    if not math.isfinite(number) or number < MIN_CONFIRMATION_MATCH or number > 1.0:
      raise ValueError(f"receipt match score {name} is outside the accepted range: {number}")
    clean_scores[name] = number

  tap_relative = receipt.get("tap_relative")
  if not isinstance(tap_relative, (list, tuple)) or len(tap_relative) != 2:
    raise ValueError("receipt tap_relative must contain two coordinates")
  try:
    tap_relative = [float(value) for value in tap_relative]
  except (TypeError, ValueError) as exc:
    raise ValueError("receipt tap_relative coordinates must be numeric") from exc
  if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in tap_relative):
    raise ValueError("receipt tap_relative coordinates are out of bounds")

  now_value = now or datetime.now(timezone.utc)
  if now_value.tzinfo is None or now_value.utcoffset() is None:
    raise ValueError("receipt validation time must include a UTC offset")
  now_utc = now_value.astimezone(timezone.utc)
  created_at = _parse_utc_timestamp(receipt.get("created_at"), "created_at")
  age_seconds = (now_utc - created_at).total_seconds()
  if age_seconds < -5.0 or age_seconds > max_age_seconds:
    raise ValueError(
      f"training receipt is not current: age={age_seconds:.3f}s, limit={max_age_seconds:.3f}s"
    )
  receipt_mtime_age = now_utc.timestamp() - path.stat().st_mtime
  if receipt_mtime_age < -5.0 or receipt_mtime_age > max_age_seconds:
    raise ValueError(f"training receipt file is not current: age={receipt_mtime_age:.3f}s")

  evidence = {}
  for name in ("before", "after", "proof"):
    file_value = receipt.get(f"{name}_file")
    expected_hash = receipt.get(f"{name}_sha256")
    if (not isinstance(file_value, str) or not file_value or
        Path(file_value).name != file_value or file_value in {".", ".."}):
      raise ValueError(f"receipt {name}_file must be a basename")
    if not isinstance(expected_hash, str) or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None:
      raise ValueError(f"receipt {name}_sha256 must be lowercase SHA-256")
    unresolved_evidence = path.parent / file_value
    if unresolved_evidence.is_symlink():
      raise ValueError(f"receipt {name} evidence must not be a symlink")
    evidence_path = unresolved_evidence.resolve()
    if evidence_path.parent != path.parent or not evidence_path.is_file():
      raise ValueError(f"receipt {name} evidence is missing or escapes its directory")
    actual_hash = _sha256_file(evidence_path)
    if not secrets.compare_digest(actual_hash, expected_hash):
      raise ValueError(f"receipt {name} evidence hash mismatch")
    evidence[name] = {"path": evidence_path, "sha256": actual_hash}

  # The modal before/after images must be from this receipt event.  The copied
  # reference proof may be older by design, so only its cryptographic binding
  # (above) is required.
  for name in ("before", "after"):
    mtime_age = now_utc.timestamp() - evidence[name]["path"].stat().st_mtime
    if mtime_age < -5.0 or mtime_age > max_age_seconds:
      raise ValueError(f"receipt {name} evidence is not current: age={mtime_age:.3f}s")

  return {
    "schema": TRAINING_RECEIPT_SCHEMA,
    "operation": TRAINING_RECEIPT_OPERATION,
    "created_at": created_at.isoformat(),
    "age_seconds": age_seconds,
    "match_scores": clean_scores,
    "tap_relative": tap_relative,
    "path": path,
    "sha256": _sha256_file(path),
    "evidence": evidence,
  }


def supported_ratio(frame: Any) -> Optional[str]:
  """Return KataCR's ratio label without silently resizing unsupported input."""
  if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
    return None
  height, width = int(frame.shape[0]), int(frame.shape[1])
  if width <= 0 or height <= 0:
    return None
  ratio = max(height, width) / min(height, width)
  for name, (low, high) in SUPPORTED_RATIOS.items():
    if low <= ratio <= high:
      return name
  return None


def validate_model_action(values: Sequence[Any], max_delay: int = 20) -> Dict[str, Any]:
  """Validate, never clamp, the policy's discrete output coordinates.

  The returned ``safe_own_half`` marker is useful for auditing a future live
  runner.  Shadow mode still reports upper-half spell suggestions, but can
  never execute them (or any other suggestion).
  """
  if len(values) != 4:
    raise ValueError("policy action must contain [slot, x, y, delay]")
  converted = []
  for value in values:
    number = int(value)
    if float(value) != number:
      raise ValueError(f"policy action contains non-integral value: {value!r}")
    converted.append(number)
  slot, x, y, delay = converted
  if not 1 <= slot <= 4:
    raise ValueError(f"card slot out of range: {slot}")
  if not 0 <= x <= 17:
    raise ValueError(f"arena x out of range: {x}")
  if not 0 <= y <= 31:
    raise ValueError(f"arena y out of range: {y}")
  if not 0 <= delay <= max_delay:
    raise ValueError(f"delay out of range: {delay}")
  return {
    "slot": slot, "x": x, "y": y, "delay": delay,
    "safe_own_half": y >= 16,
  }


def _jsonable(value: Any) -> Any:
  """Convert numpy/JAX/path values to strict JSON-compatible objects."""
  if value is None or isinstance(value, (str, bool, int)):
    return value
  if isinstance(value, float):
    return value if math.isfinite(value) else None
  if isinstance(value, Path):
    return str(value)
  if isinstance(value, dict):
    return {str(k): _jsonable(v) for k, v in value.items()}
  if isinstance(value, (list, tuple, set)):
    return [_jsonable(v) for v in value]
  if hasattr(value, "item"):
    try:
      return _jsonable(value.item())
    except (TypeError, ValueError):
      pass
  if hasattr(value, "tolist"):
    return _jsonable(value.tolist())
  return str(value)


def _softmax(values: Any) -> Any:
  import numpy as np
  values = np.asarray(values, dtype=np.float64)
  if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
    raise ValueError("policy logits must be a finite, non-empty vector")
  values = values - np.max(values)
  probs = np.exp(values)
  total = probs.sum()
  if not np.isfinite(total) or total <= 0:
    raise ValueError("policy logits produced an invalid softmax denominator")
  result = probs / total
  if not np.isfinite(result).all():
    raise ValueError("policy logits produced non-finite probabilities")
  return result


def _validate_mjpeg_content_type(value: Any) -> str:
  if not isinstance(value, str):
    raise ValueError("MJPEG response is missing Content-Type")
  media_type, *parameters = [part.strip() for part in value.split(";")]
  if media_type.lower() != "multipart/x-mixed-replace":
    raise ValueError(f"unexpected MJPEG Content-Type: {value!r}")
  boundary = None
  for parameter in parameters:
    if "=" not in parameter:
      continue
    name, raw = parameter.split("=", 1)
    if name.strip().lower() == "boundary":
      boundary = raw.strip().strip('"')
      break
  if not boundary or any(char in boundary for char in "\r\n"):
    raise ValueError("MJPEG Content-Type must contain a safe multipart boundary")
  return boundary


@dataclass
class CapturedFrame:
  frame_id: int
  image: Any
  captured_monotonic: float
  capture_ms: float


class ImageFrameSource:
  def __init__(self, path: Path, repeat: int):
    import cv2
    if not path.is_file():
      raise FileNotFoundError(f"image does not exist: {path}")
    self.image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if self.image is None:
      raise ValueError(f"OpenCV could not decode image: {path}")
    self.repeat = repeat

  def __iter__(self) -> Iterator[CapturedFrame]:
    for frame_id in range(1, self.repeat + 1):
      started = time.perf_counter()
      image = self.image.copy()
      yield CapturedFrame(
        frame_id, image, time.monotonic(), (time.perf_counter() - started) * 1000.0
      )

  def close(self) -> None:
    return None


class ReadOnlyMjpegSource:
  """Newest-frame MJPEG reader that performs exactly one streaming HTTP GET."""
  def __init__(self, url: str, read_timeout: float):
    import requests
    self.url = _http_url(url)
    self.read_timeout = read_timeout
    self.condition = threading.Condition()
    self.frame = None
    self.frame_id = 0
    self.last_read_id = 0
    self.frame_monotonic = 0.0
    self.error: Optional[BaseException] = None
    self.alive = True
    self.session = requests.Session()
    self.session.trust_env = False
    try:
      self.response = self.session.get(
        self.url,
        stream=True,
        timeout=(2.0, read_timeout),
        allow_redirects=False,
      )
      if self.response.status_code != 200:
        raise RuntimeError(f"MJPEG GET returned HTTP {self.response.status_code}")
      self.multipart_boundary = _validate_mjpeg_content_type(
        self.response.headers.get("Content-Type")
      )
    except BaseException:
      self.session.close()
      raise
    self.thread = threading.Thread(target=self._decode, name="katacr-shadow-mjpeg", daemon=True)
    self.thread.start()

  def _decode(self) -> None:
    import cv2
    import numpy as np
    buffer = b""
    try:
      for chunk in self.response.iter_content(chunk_size=1 << 15):
        if not self.alive:
          break
        buffer += chunk
        while True:
          start = buffer.find(b"\xff\xd8")
          if start < 0:
            buffer = buffer[-1:]
            break
          end = buffer.find(b"\xff\xd9", start + 2)
          if end < 0:
            buffer = buffer[start:]
            break
          encoded, buffer = buffer[start:end + 2], buffer[end + 2:]
          image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
          if image is not None:
            with self.condition:
              self.frame = image
              self.frame_id += 1
              self.frame_monotonic = time.monotonic()
              self.condition.notify_all()
    except BaseException as exc:  # fail closed; surfaced by read_fresh
      self.error = exc
    finally:
      self.alive = False
      with self.condition:
        self.condition.notify_all()

  def read_fresh(self) -> CapturedFrame:
    started = time.perf_counter()
    with self.condition:
      deadline = time.monotonic() + self.read_timeout
      while self.frame_id <= self.last_read_id and self.alive:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
          break
        self.condition.wait(remaining)
      if self.error is not None:
        raise RuntimeError(f"MJPEG decoder failed: {self.error}") from self.error
      if self.frame is None or self.frame_id <= self.last_read_id:
        raise TimeoutError("no fresh WDA MJPEG frame before timeout")
      self.last_read_id = self.frame_id
      return CapturedFrame(
        self.frame_id,
        self.frame.copy(),
        self.frame_monotonic,
        (time.perf_counter() - started) * 1000.0,
      )

  def frames(self, limit: int) -> Iterator[CapturedFrame]:
    for _ in range(limit):
      yield self.read_fresh()

  def close(self) -> None:
    self.alive = False
    try:
      self.response.close()
    finally:
      try:
        self.session.close()
      finally:
        with self.condition:
          self.condition.notify_all()


class KataCRRuntimePatches(AbstractContextManager):
  """Process-local path/CPU/bbox overrides; no source file is modified."""
  def __init__(self, checkpoint_root: Path, paddleocr_root: Path,
               detector_paths: Optional[Sequence[Path]] = None):
    self.checkpoint_root = checkpoint_root
    self.paddleocr_root = paddleocr_root
    # Default None keeps the author's detector1/2_v0.7.13.pt.  When given
    # (offline opt-in, e.g. extract_demo_sar --detector-weights), exactly two
    # existing files replace VisualFusion's detector list for this process.
    self.detector_paths = None if detector_paths is None else [Path(p) for p in detector_paths]
    if self.detector_paths is not None and len(self.detector_paths) != 2:
      raise ValueError("detector_paths needs exactly two weights (detector 1, detector 2)")
    self._restore = []

  @staticmethod
  def _require(path: Path, description: str) -> Path:
    if not path.exists():
      raise FileNotFoundError(f"missing {description}: {path}")
    return path

  def _replace(self, owner: Any, name: str, value: Any) -> None:
    self._restore.append((owner, name, getattr(owner, name)))
    setattr(owner, name, value)

  def __enter__(self):
    card_root = self._require(
      self.checkpoint_root / "CardClassification-checkpoints", "portable card checkpoint"
    )
    elixir_root = self._require(
      self.checkpoint_root / "ElixirClassification-checkpoints", "portable elixir checkpoint"
    )
    det_dir = self._require(
      self.paddleocr_root / "whl/det/en/en_PP-OCRv3_det_infer", "PaddleOCR detector"
    )
    rec_dir = self._require(
      self.paddleocr_root / "whl/rec/en/en_PP-OCRv4_rec_infer", "PaddleOCR recognizer"
    )
    cls_dir = self._require(
      self.paddleocr_root / "whl/cls/ch_ppocr_mobile_v2.0_cls_infer", "PaddleOCR classifier"
    )

    from katacr.build_dataset import constant
    from katacr.classification import predict as card_predict
    from katacr.classification.elixir import predict as elixir_predict
    from katacr.ocr_text import paddle_ocr
    from katacr.policy.perceptron import action_builder
    from katacr.policy.visualization import visual_fusion

    original_paddle = paddle_ocr.PaddleOCR
    original_elixir = elixir_predict.ElixirClassifier

    def local_cpu_paddle(*args, **kwargs):
      kwargs["use_gpu"] = False
      kwargs["det_model_dir"] = str(det_dir)
      kwargs["rec_model_dir"] = str(rec_dir)
      kwargs["cls_model_dir"] = str(cls_dir)
      return original_paddle(*args, **kwargs)

    def local_elixir(*_args, **_kwargs):
      return original_elixir(weight_path=elixir_root)

    self._replace(constant, "part3_elixir_params", IOS_ELIXIR_BBOX)
    self._replace(card_predict, "weight_path", card_root)
    self._replace(visual_fusion, "path_classifier", card_root)
    if self.detector_paths is not None:
      paths = [self._require(p, f"detector {i + 1} weights") for i, p in enumerate(self.detector_paths)]
      self._replace(visual_fusion, "path_detectors", paths)
    self._replace(elixir_predict, "weight_path", elixir_root)
    self._replace(action_builder, "ElixirClassifier", local_elixir)
    self._replace(paddle_ocr, "PaddleOCR", local_cpu_paddle)
    return self

  def __exit__(self, exc_type, exc_value, traceback):
    for owner, name, value in reversed(self._restore):
      setattr(owner, name, value)
    self._restore.clear()
    return False


def normalize_policy_card_name(value: Any) -> str:
  """Map current-game hero/evolution names onto KataCR's base labels."""
  name = str(value).strip().casefold()
  for suffix in ("-evolution", "-ev1", "-hero"):
    if name.endswith(suffix):
      name = name[:-len(suffix)]
  return name


def solve_known_deck_assignment(
  card_probabilities: Any,
  hand_cost_probabilities: Any,
  *,
  deck: Sequence[str] = HOG_26_DECK,
  costs: Dict[str, int] = HOG_26_COSTS,
  min_margin: float = CARD_CORRECTION_MIN_MARGIN,
  min_cost_confidence: float = CARD_COST_MIN_CONFIDENCE,
  min_hand_art_support: float = 0.0,
  art_contradiction_veto: Optional[float] = None,
) -> Dict[str, Any]:
  """Resolve five visible cards jointly, or return an explicit rejection.

  ``art_contradiction_veto`` (opt-in, default ``None`` = off): reject the
  frame when, in any of the four playable slots, the art classifier gives
  at least this probability to a *different* deck card than the cost-forced
  assignment.  Two independent cues then strongly disagree (typically a
  misread cost badge on a raised/greyed/"becoming affordable" card), so the
  frame is refused rather than repaired.

  ``card_probabilities`` has one row per ``[next, hand1..hand4]`` and one
  column per deck card. ``hand_cost_probabilities`` has either four hand rows
  (legacy/test input) or all five visible rows, with columns indexed by elixir
  cost 0..4.  Every supplied visible cost is a hard safety
  constraint; within that constraint the product of card and cost posterior
  probabilities is maximized with no repeated card.  This is what lets a
  current Hero/Evolution portrait override a stale 2024 art classifier while
  keeping the policy's base-card vocabulary.
  """
  import numpy as np

  result: Dict[str, Any] = {
    "schema": CARD_CORRECTION_SCHEMA,
    "accepted": False,
    "reason": None,
    "cards": None,
    "hand_costs": None,
    "hand_cost_confidence": None,
    "next_cost": None,
    "next_cost_confidence": None,
    "visible_costs": None,
    "visible_cost_confidence": None,
    "score": None,
    "score_margin": None,
    "hand_score_margin": None,
    "min_margin": float(min_margin),
    "min_cost_confidence": float(min_cost_confidence),
    "min_hand_art_support": float(min_hand_art_support),
  }
  deck = tuple(normalize_policy_card_name(card) for card in deck)
  if len(deck) < 5 or len(set(deck)) != len(deck):
    raise ValueError("known deck must contain at least five unique base-card labels")
  if set(deck) != set(costs):
    raise ValueError("known deck and cost table must contain exactly the same labels")
  for card in deck:
    value = costs[card]
    try:
      numeric = float(value)
      integer = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
      raise ValueError("known deck costs must be integers in [1, 4]") from exc
    if (isinstance(value, bool) or not math.isfinite(numeric) or
        numeric != integer or integer not in range(1, 5)):
      raise ValueError("known deck costs must be integers in [1, 4]")
  margin_limit = float(min_margin)
  cost_confidence_limit = float(min_cost_confidence)
  art_limit=float(min_hand_art_support)
  if not math.isfinite(art_limit) or not 0<=art_limit<=1:
    raise ValueError("hand art support floor must be finite and in [0, 1]")
  veto_limit = None if art_contradiction_veto is None else float(art_contradiction_veto)
  if veto_limit is not None and (not math.isfinite(veto_limit) or not 0.5 < veto_limit <= 1):
    raise ValueError("art contradiction veto must be finite and in (0.5, 1]")
  if not math.isfinite(margin_limit) or margin_limit <= 0:
    raise ValueError("assignment margin must be finite and positive")
  if not math.isfinite(cost_confidence_limit) or not 0 < cost_confidence_limit <= 1:
    raise ValueError("cost confidence must be finite and in (0, 1]")

  card_probs = np.asarray(card_probabilities, dtype=np.float64)
  cost_probs = np.asarray(hand_cost_probabilities, dtype=np.float64)
  if card_probs.shape != (5, len(deck)):
    raise ValueError(
      f"card probabilities must have shape (5, {len(deck)}), got {card_probs.shape}"
    )
  if cost_probs.shape not in {(4, 5), (5, 5)}:
    raise ValueError(
      f"cost probabilities must have shape (4, 5) or (5, 5), got {cost_probs.shape}"
    )
  if (not np.isfinite(card_probs).all() or not np.isfinite(cost_probs).all() or
      (card_probs < 0).any() or (cost_probs < 0).any()):
    raise ValueError("classifier probabilities must be finite and non-negative")
  if (card_probs.sum(axis=1) <= 0).any() or (cost_probs[:, 1:].sum(axis=1) <= 0).any():
    raise ValueError("classifier probability rows must have positive mass")

  visible_costs = np.argmax(cost_probs[:, 1:], axis=1) + 1
  cost_confidence = cost_probs[np.arange(cost_probs.shape[0]), visible_costs]
  hand_costs = visible_costs[-4:]
  hand_confidence = cost_confidence[-4:]
  result["hand_costs"] = [int(value) for value in hand_costs]
  result["hand_cost_confidence"] = [float(value) for value in hand_confidence]
  if cost_probs.shape[0] == 5:
    result["next_cost"] = int(visible_costs[0])
    result["next_cost_confidence"] = float(cost_confidence[0])
    result["visible_costs"] = [int(value) for value in visible_costs]
    result["visible_cost_confidence"] = [float(value) for value in cost_confidence]
  if float(np.min(cost_confidence)) < cost_confidence_limit:
    result["reason"] = "cost_confidence_below_threshold"
    return result

  epsilon = np.finfo(np.float64).tiny
  scored = []
  for assignment in itertools.permutations(deck, 5):
    if cost_probs.shape[0] == 5:
      compatible = all(
        int(costs[assignment[index]]) == int(visible_costs[index])
        for index in range(5)
      )
    else:
      compatible = all(
        int(costs[assignment[index]]) == int(hand_costs[index - 1])
        for index in range(1, 5)
      )
    if not compatible:
      continue
    score = 0.0
    for index, card in enumerate(assignment):
      score += math.log(max(float(card_probs[index, deck.index(card)]), epsilon))
      cost_index = index if cost_probs.shape[0] == 5 else index - 1
      if cost_index >= 0:
        score += math.log(max(float(cost_probs[cost_index, costs[card]]), epsilon))
    scored.append((score, assignment))
  if len(scored) < 2:
    result["reason"] = "no_unique_cost_compatible_assignment"
    return result
  scored.sort(key=lambda item: item[0], reverse=True)
  best_score, best = scored[0]
  margin = best_score - scored[1][0]
  # The small ``Next`` thumbnail can be covered by its countdown animation.
  # Keep the strict five-card margin as the normal runtime gate, but also
  # expose how strongly the four playable hand slots are separated from every
  # assignment with a different hand.  The live post-action verifier may use
  # that narrower signal to prove the deterministic hand rotation without
  # weakening the cards admitted to the policy itself.
  different_hand_scores = [
    score for score, assignment in scored[1:] if assignment[1:] != best[1:]
  ]
  hand_margin = (
    best_score - max(different_hand_scores) if different_hand_scores else math.inf
  )
  result.update(
    cards=list(best),
    score=float(best_score),
    score_margin=float(margin),
    hand_score_margin=float(hand_margin),
  )
  support=[float(card_probs[i,deck.index(best[i])])for i in range(1,5)]
  result["assigned_hand_art_support"]=support
  if min(support)<art_limit:
    # A confident-but-wrong fee argmax can force an astronomically unlikely
    # card identity while still producing a large RELATIVE assignment margin.
    # Reject the entire frame, not replace it from memory or invalidate a
    # verified cycle based on this cost-forced identity. Opt-in, default off.
    result.update(reason="assigned_hand_art_support_below_threshold",raw_assigned_cards=list(best),cards=None)
    return result
  if veto_limit is not None:
    worst = (0.0, None, None)
    for i in range(1, 5):
      for j, card in enumerate(deck):
        p = float(card_probs[i, j])
        if card != best[i] and p > worst[0]:
          worst = (p, i, card)
    result.update(art_contradiction_veto=veto_limit, art_contradiction_max=worst[0],
                  art_contradiction_slot=worst[1], art_contradiction_card=worst[2])
    if worst[0] >= veto_limit:
      result.update(reason="art_contradicts_cost_assignment", raw_assigned_cards=list(best), cards=None)
      return result
  if not math.isfinite(margin) or margin < margin_limit:
    result["reason"] = "assignment_margin_below_threshold"
    return result
  result.update(accepted=True, reason="accepted")
  return result


def expected_hand_assignment_is_unique(
  result: Dict[str, Any],
  expected_hand: Sequence[str],
  *,
  deck: Sequence[str] = HOG_26_DECK,
  costs: Dict[str, int] = HOG_26_COSTS,
) -> bool:
  """Allow a low visual margin only when verified cycle state fixes the hand.

  The new Next card must additionally be the sole remaining deck card with
  its observed cost.  This keeps temporal recovery deterministic rather than
  turning a prior action into permission to guess an ambiguous thumbnail.
  """
  cards = result.get("cards")
  next_cost = result.get("next_cost")
  normalized_hand = tuple(normalize_policy_card_name(card) for card in expected_hand)
  if (result.get("reason") != "assignment_margin_below_threshold" or
      not isinstance(cards, (list, tuple)) or len(cards) != 5 or
      len(normalized_hand) != 4 or len(set(normalized_hand)) != 4 or
      any(card not in deck for card in normalized_hand)):
    return False
  normalized_cards = tuple(normalize_policy_card_name(card) for card in cards)
  if normalized_cards[1:] != normalized_hand:
    return False
  try:
    numeric_next_cost = int(next_cost)
  except (TypeError, ValueError, OverflowError):
    return False
  candidates = [
    card for card in deck
    if card not in normalized_hand and int(costs[card]) == numeric_next_cost
  ]
  return len(candidates) == 1 and normalized_cards[0] == candidates[0]


class KnownDeckCardCorrector:
  """Process-local adapter around KataCR's existing card/cost checkpoints."""

  def __init__(
    self,
    card_classifier: Any,
    cost_classifier: Any,
    *,
    deck: Sequence[str] = HOG_26_DECK,
    costs: Dict[str, int] = HOG_26_COSTS,
    min_margin: float = CARD_CORRECTION_MIN_MARGIN,
    min_cost_confidence: float = CARD_COST_MIN_CONFIDENCE,
    min_hand_art_support: float = 0.0,
    art_contradiction_veto: Optional[float] = None,
  ):
    self.card_classifier = card_classifier
    self.art_contradiction_veto = art_contradiction_veto
    self.cost_classifier = cost_classifier
    self.deck = tuple(normalize_policy_card_name(card) for card in deck)
    self.costs = dict(costs)
    self.min_margin = float(min_margin)
    self.min_cost_confidence = float(min_cost_confidence)
    self.min_hand_art_support=float(min_hand_art_support)
    if not math.isfinite(self.min_hand_art_support)or not 0<=self.min_hand_art_support<=1:
      raise ValueError("hand art support floor must be finite and in [0, 1]")
    self.expected_hand: Optional[Tuple[str, ...]] = None
    # Enabled only by the resident live runtime with fresh episode/frame
    # context. Shadow reads and verifier-only reads cannot seed a draw queue.
    self.verified_cycle = None
    self.cycle_frame_context = None
    self.next_card_deduction = False  # opt-in --next-card-deduction
    self.next_matcher = None          # optional next_thumbnail.NextThumbnailMatcher
    self.next_template_min_gap = None
    # Opt-in pipelined modes only (--nonblocking-confirmation): set per frame
    # by the pending-play coordinator while a play is unsettled; None = inert.
    self.pending_frame_context = None
    available = {
      normalize_policy_card_name(label)
      for label in card_classifier.idx2card.values()
    }
    missing = sorted(set(self.deck) - available)
    if missing:
      raise RuntimeError(f"card checkpoint lacks known-deck base labels: {missing}")
    self.last_diagnostics: Dict[str, Any] = {
      "schema": CARD_CORRECTION_SCHEMA,
      "accepted": False,
      "reason": "not_run",
    }

  def set_expected_hand(self, cards: Optional[Sequence[str]]) -> None:
    if cards is None:
      self.expected_hand = None
      return
    normalized = tuple(normalize_policy_card_name(card) for card in cards)
    if (len(normalized) != 4 or len(set(normalized)) != 4 or
        any(card not in self.deck for card in normalized)):
      raise ValueError("expected hand must contain four unique known-deck cards")
    self.expected_hand = normalized

  def reset_verified_cycle(self, episode_id: str) -> Dict[str, Any]:
    try:
      from verified_deck_cycle import VerifiedDeckCycle
    except ModuleNotFoundError:
      from ios.verified_deck_cycle import VerifiedDeckCycle
    self.verified_cycle = VerifiedDeckCycle(
      deck=self.deck, costs=self.costs, min_margin=self.min_margin,
      min_cost_confidence=self.min_cost_confidence,
    )
    self.cycle_frame_context = None
    return self.verified_cycle.reset(episode_id)

  def set_cycle_frame_context(self, episode_id: str, frame_id: int) -> None:
    self.cycle_frame_context = {"episode_id": episode_id, "frame_id": frame_id}

  def set_pending_frame_context(
    self, *, projected_cards: Sequence[str], blocked_slots: Sequence[int],
    similarity: Sequence[float], next_known: bool, frame_id: int,
  ) -> None:
    """Opt-in pipelined modes only: the next ``process_part3`` call is for a
    frame captured while plays in ``blocked_slots`` are unsettled.

    ``projected_cards`` is ``[next, hand1..hand4]`` after every unsettled play
    (from ``VerifiedDeckCycle.projected_state``; when the projected Next is
    unknown the caller passes a placeholder that cannot be Next and
    ``next_known=False``).  ``similarity`` is the art similarity of hand slots
    1..4 of this frame to the latest unsettled play's decision frame.  A
    malformed context is a caller bug and raises (the caller fails closed).
    """
    try:
      from pending_play import OTHER_SLOT_MIN_SIMILARITY, OTHER_SLOT_MAX_EMPTY_PROBABILITY
    except ModuleNotFoundError:
      from ios.pending_play import OTHER_SLOT_MIN_SIMILARITY, OTHER_SLOT_MAX_EMPTY_PROBABILITY
    cards = tuple(normalize_policy_card_name(card) for card in projected_cards)
    if len(cards) != 5 or len(set(cards)) != 5 or any(card not in self.deck for card in cards):
      raise ValueError("pending frame context needs five unique known-deck projected cards")
    blocked = tuple(blocked_slots)
    if (not 1 <= len(blocked) <= 2 or len(set(blocked)) != len(blocked) or
        any(isinstance(slot, bool) or not isinstance(slot, int) or slot not in range(1, 5) for slot in blocked)):
      raise ValueError("pending frame context needs one or two distinct blocked hand slots")
    values = []
    for value in similarity if isinstance(similarity, (list, tuple)) else ():
      try:
        number = float(value)
      except (TypeError, ValueError, OverflowError):
        number = math.nan
      values.append(number)
    if len(values) != 4 or not isinstance(next_known, bool):
      raise ValueError("pending frame context needs four similarities and a next_known flag")
    self.pending_frame_context = {
      "projected_cards": cards, "blocked_slots": blocked, "similarity": values,
      "next_known": next_known, "frame_id": frame_id,
      "min_similarity": OTHER_SLOT_MIN_SIMILARITY, "max_empty_probability": OTHER_SLOT_MAX_EMPTY_PROBABILITY,
    }

  def clear_pending_frame_context(self) -> None:
    self.pending_frame_context = None

  def _pending_partial_hand(self, raw: Dict[str, Any]) -> Sequence[str]:
    """Pending branch of ``process_part3`` (inert unless a context is set).

    The joint solver's verdict is kept unchanged under
    ``pending_raw_correction`` (the caller's rotation proof reads it).  The
    tick's hand is the projected hand, accepted only when every unaffected
    slot keeps the latest decision frame's art (similarity) and is not empty;
    otherwise the duplicate sentinel.  The verified cycle is not consulted
    (its checks are inert while a play is pending) and the strict read is
    never used as the tick's hand.
    """
    import copy

    context = self.pending_frame_context
    empties = raw.get("raw_empty_probability") or []
    unaffected = []
    for slot in range(1, 5):
      if slot in context["blocked_slots"]:
        continue
      similarity = context["similarity"][slot - 1]
      empty = float(empties[slot]) if len(empties) == 5 else math.nan
      ok = (math.isfinite(similarity) and math.isfinite(empty) and
            similarity >= context["min_similarity"] and empty < context["max_empty_probability"])
      unaffected.append({"slot": slot, "similarity": similarity, "empty_probability": empty, "ok": ok})
    passed = bool(unaffected) and all(item["ok"] for item in unaffected)
    result = copy.deepcopy(raw)
    result["pending_raw_correction"] = copy.deepcopy(raw)
    result["pending_partial_hand"] = {
      "frame_id": context["frame_id"], "blocked_slots": list(context["blocked_slots"]),
      "projected_cards": list(context["projected_cards"]), "next_known": context["next_known"],
      "unaffected_slots": unaffected, "unaffected_slots_pass": passed,
    }
    if passed:
      result.update(accepted=True, reason="accepted_pending_partial_hand", cards=list(context["projected_cards"]))
    else:
      result.update(accepted=False, reason="pending_unaffected_slots_changed", cards=None)
    self.last_diagnostics = result
    if result["accepted"]:
      return list(result["cards"])
    return [self.deck[0]] * 5

  @staticmethod
  def _model_probabilities(classifier: Any, images: Sequence[Any], *, rgb: bool) -> Any:
    import cv2
    import jax
    import numpy as np

    prepared = []
    for image in images:
      value = np.asarray(image)
      if value.ndim == 3:
        code = cv2.COLOR_RGB2GRAY if rgb else cv2.COLOR_BGR2GRAY
        value = cv2.cvtColor(value, code)
      if value.ndim != 2:
        raise ValueError(f"classifier crop must be grayscale or RGB, got shape {value.shape}")
      if value.shape[:2][::-1] != tuple(classifier.img_size):
        value = cv2.resize(value, tuple(classifier.img_size), interpolation=cv2.INTER_CUBIC)
      prepared.append(value[..., None])
    batch = np.asarray(prepared)
    if batch.dtype == np.uint8:
      batch = batch.astype(np.float32) / 255.0
    probabilities = np.asarray(
      jax.device_get(classifier.model.predict(classifier.state, batch)),
      dtype=np.float64,
    )
    if (probabilities.ndim != 2 or probabilities.shape[0] != len(images) or
        not np.isfinite(probabilities).all() or (probabilities < 0).any()):
      raise RuntimeError("checkpoint returned invalid classifier probabilities")
    return probabilities

  def _card_probabilities(self, part3: Any, pil: bool) -> Tuple[Any, Sequence[str], Any]:
    import numpy as np
    from katacr.build_dataset.constant import part3_bbox_params
    from katacr.build_dataset.utils.split_part import extract_bbox

    rgb_part = np.asarray(part3) if pil else np.asarray(part3)[..., ::-1]
    images = [extract_bbox(rgb_part, *params) for params in part3_bbox_params]
    raw = self._model_probabilities(self.card_classifier, images, rgb=True)
    raw_labels = [
      str(self.card_classifier.idx2card[str(int(index))])
      for index in np.argmax(raw, axis=1)
    ]
    deck_probs = np.zeros((5, len(self.deck)), dtype=np.float64)
    empty_probs = np.zeros(5, dtype=np.float64)
    for raw_index in range(raw.shape[1]):
      label = str(self.card_classifier.idx2card[str(raw_index)])
      normalized = normalize_policy_card_name(label)
      if normalized == "empty":
        empty_probs += raw[:, raw_index]
      elif normalized in self.deck:
        deck_probs[:, self.deck.index(normalized)] += raw[:, raw_index]
    return deck_probs, raw_labels, empty_probs

  def _cost_probabilities(self, part3: Any, pil: bool) -> Any:
    import cv2
    import numpy as np
    from katacr.build_dataset.constant import part3_bbox_params

    image = np.asarray(part3)
    if image.ndim != 3 or image.shape[0] < 2 or image.shape[1] < 2:
      raise ValueError(f"part3 must be a color image, got shape {image.shape}")
    gray_code = cv2.COLOR_RGB2GRAY if pil else cv2.COLOR_BGR2GRAY
    gray = cv2.cvtColor(image, gray_code)
    y1 = int(round(image.shape[0] * CARD_COST_CROP_Y[0]))
    y2 = int(round(image.shape[0] * CARD_COST_CROP_Y[1]))
    half_width = max(1, int(round(image.shape[1] * CARD_COST_CROP_HALF_WIDTH)))
    crops = []
    # Only the four playable badges occupy this vertical band.  On current
    # iPhone layouts the Next card's badge lies below the part3 lower edge;
    # using its horizontal centre here reads portrait pixels as a digit.
    # Leave Next cost unavailable and retain the strict five-identity margin
    # in solve_known_deck_assignment instead of inventing a fee from its art.
    for params in part3_bbox_params[1:]:
      center = int(round(image.shape[1] * (params[0] + params[2] / 2.0)))
      crop = gray[y1:y2, max(0, center - half_width):min(image.shape[1], center + half_width)]
      if crop.size == 0:
        raise ValueError("card-cost crop is empty")
      crops.append(cv2.threshold(crop, CARD_COST_THRESHOLD, 255, cv2.THRESH_BINARY)[1])
    raw = self._model_probabilities(self.cost_classifier, crops, rgb=False)
    probabilities = np.zeros((4, 5), dtype=np.float64)
    for raw_index in range(raw.shape[1]):
      # The upstream model learned signed labels from two visual contexts.
      # Within this tightly bounded hand-badge ROI both ``-1`` and ``+1``
      # represent a visible digit 1 (the sign is an arena-context convention,
      # not part of the glyph).  Merge the two posteriors; other costs only
      # have negative classes in the checkpoint.
      label = abs(int(self.cost_classifier.idx2elixir[str(raw_index)]))
      if 1 <= label <= 4:
        probabilities[:, label] += raw[:, raw_index]
    return probabilities

  def process_part3(self, part3: Any, pil: bool = False, **_kwargs) -> Sequence[str]:
    """Return corrected base labels; ambiguity emits a duplicate fail sentinel."""
    import numpy as np

    card_probs, raw_labels, empty_probs = self._card_probabilities(part3, pil)
    cost_probs = self._cost_probabilities(part3, pil)
    result = solve_known_deck_assignment(
      card_probs,
      cost_probs,
      deck=self.deck,
      costs=self.costs,
      min_margin=self.min_margin,
      min_cost_confidence=self.min_cost_confidence,
      min_hand_art_support=getattr(self,"min_hand_art_support",0.0),
      art_contradiction_veto=getattr(self, "art_contradiction_veto", None),
    )
    result.update(
      raw_cards=list(raw_labels),
      raw_empty_probability=[float(value) for value in empty_probs],
      deck=list(self.deck),
      cost_threshold=CARD_COST_THRESHOLD,
      cost_badge_scope="four_playable_hand_slots",
      next_cost_unavailable_reason="badge_outside_part3_cost_band",
      expected_hand=list(self.expected_hand) if self.expected_hand is not None else None,
    )
    # A selected/temporarily empty slot is never repaired into a playable
    # card.  Return a deliberate duplicate so both ActionBuilder and the
    # readiness gate refuse to advance state/action history for this frame.
    raw_argmax = np.argmax(
      np.concatenate((card_probs, empty_probs[:, None]), axis=1), axis=1
    )
    raw_empty = any(int(index) == len(self.deck) for index in raw_argmax)
    if getattr(self, "pending_frame_context", None) is not None:
      # Opt-in pipelined modes only; never reached in the default path.
      if raw_empty:
        result.update(accepted=False, reason="raw_empty_card")
      return self._pending_partial_hand(result)
    if raw_empty:
      result.update(accepted=False, reason="raw_empty_card")
    elif self.verified_cycle is not None and self.cycle_frame_context is not None:
      context = self.cycle_frame_context
      # Only the original strict result can learn Next; pending confirmation
      # frames are ignored by the memory, even if their best guess looks good.
      if result["accepted"] and result["reason"] == "accepted":
        proof = self.verified_cycle.observe_strict(result, **context)
        result["verified_deck_cycle"] = proof
        if proof.get("valid") is False:
          result.update(accepted=False, reason="verified_deck_cycle_invalid")
        elif proof.get("contradiction_pending"):
          # Held first contradiction (or still unresolved): never usable.
          result.update(accepted=False, reason="verified_deck_cycle_contradiction_pending")
      elif not result["accepted"]:
        restored, proof = self.verified_cycle.recover_next(result, **context)
        if (restored is None and proof.get("reason") == "current_next_unknown" and
            getattr(self, "next_card_deduction", False)):
          # Opt-in (--next-card-deduction): an unknown Next (e.g. the
          # evolved-Skeletons thumbnail) otherwise rejects every frame.
          next_probs = {card: float(card_probs[0, index]) for index, card in enumerate(self.deck)}
          template = None
          matcher = getattr(self, "next_matcher", None)
          if matcher is not None:
            try:
              from katacr.build_dataset.constant import part3_bbox_params
              from katacr.build_dataset.utils.split_part import extract_bbox
              rgb_part = np.asarray(part3) if pil else np.asarray(part3)[..., ::-1]
              template = matcher.similarities(extract_bbox(rgb_part, *part3_bbox_params[0]))
            except Exception as exc:  # fail closed: no template evidence
              result["next_template_error"] = f"{type(exc).__name__}: {exc}"
              template = None
          restored, proof = self.verified_cycle.deduce_next(
            result, next_probs, next_template=template,
            template_min_gap=getattr(self, "next_template_min_gap", None), **context)
        if restored is not None:
          result = restored
        else:
          result["verified_deck_cycle"] = proof
          if proof.get("valid") is False:
            result.update(accepted=False, reason="verified_deck_cycle_invalid")
          elif proof.get("contradiction_pending"):
            result.update(reason="verified_deck_cycle_contradiction_pending")
    elif (not result["accepted"] and self.expected_hand is not None and
          expected_hand_assignment_is_unique(
            result, self.expected_hand, deck=self.deck, costs=self.costs
          )):
      result.update(
        accepted=True,
        reason="accepted_verified_cycle_hand",
        expected_hand_match=True,
        next_cost_unique_for_expected_hand=True,
      )
    self.last_diagnostics = result
    if result["accepted"]:
      return list(result["cards"])
    return [self.deck[0]] * 5


def configure_sar_runtime(sar: Any, requested_device: str) -> Dict[str, Any]:
  """Select devices and install the audited local perception adapters."""
  import numpy as np
  import torch

  mps_available = bool(
    hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
  )
  device = "mps" if requested_device == "auto" and mps_available else requested_device
  if device == "auto":
    device = "cpu"
  if device == "mps" and not mps_available:
    raise RuntimeError("--torch-device=mps requested but torch MPS is unavailable")
  models = sar.visual_fusion.yolo.models
  if not isinstance(models, list) or not models:
    raise RuntimeError("VisualFusion did not expose the expected YOLO model list")
  for model in models:
    model.to(device)

  visual_fusion = sar.visual_fusion
  corrector = KnownDeckCardCorrector(
    visual_fusion.classifier,
    sar.action_builder.elixir_classifier,
  )
  visual_fusion.classifier.process_part3 = corrector.process_part3
  original_visual_process = visual_fusion.process

  def process_with_card_correction(image, pil=False):
    info = original_visual_process(image, pil=pil)
    info["card_correction"] = dict(corrector.last_diagnostics)
    visual_fusion.info = info
    return info

  visual_fusion.process = process_with_card_correction
  sar.known_deck_card_corrector = corrector

  state_builder = sar.state_builder
  original_find_text_info = state_builder._find_text_info

  def find_text_info_fast(deploy_cards):
    # OCR of the entire arena costs about a second on Apple Silicon.  With no
    # newly deployed card it cannot add a current deploy-label match, so keep
    # an explicitly shaped empty array.  Do not bypass OCR when an action was
    # detected; that path retains upstream semantics.
    if not deploy_cards:
      state_builder.text_info = np.empty((0, 3), np.int32)
      return None
    return original_find_text_info(deploy_cards)

  state_builder._find_text_info = find_text_info_fast
  return {
    "requested_torch_device": requested_device,
    "torch_device": device,
    "mps_available": mps_available,
    "yolo_models": len(models),
    "empty_deploy_ocr_fastpath": True,
    "known_deck_card_correction": True,
    "known_deck_card_correction_schema": CARD_CORRECTION_SCHEMA,
    "card_profile_path": str(CARD_PROFILE_PATH),
    "card_profile_sha256": CARD_PROFILE["sha256"],
    "card_profile_verified_at": CARD_PROFILE.get("verified_at"),
    "official_metadata_entries": sum(
      isinstance(card.get("official_asset"), dict) for card in CARD_PROFILE["cards"]
    ),
    "known_deck": list(HOG_26_DECK),
    "card_correction_min_margin": CARD_CORRECTION_MIN_MARGIN,
    "card_cost_min_confidence": CARD_COST_MIN_CONFIDENCE,
    "card_cost_threshold": CARD_COST_THRESHOLD,
  }


def _no_action() -> Dict[str, Any]:
  return {"xy": None, "card_id": 0}


def _exact_int(value: Any, field: str) -> int:
  if isinstance(value, bool):
    raise ValueError(f"{field} must be an integer, not bool")
  try:
    number = int(value)
    numeric = float(value)
  except (TypeError, ValueError, OverflowError) as exc:
    raise ValueError(f"{field} must be a finite integer") from exc
  if not math.isfinite(numeric) or numeric != number:
    raise ValueError(f"{field} must be a finite integer")
  return number


def normalize_observed_action(
  action: Any, max_offset_frames: int = MAX_ACTION_OFFSET_FRAMES,
) -> Tuple[Dict[str, Any], int]:
  """Validate an ActionBuilder event without silently clipping any field."""
  if not isinstance(action, dict):
    raise ValueError("observed action must be an object")
  card_id = _exact_int(action.get("card_id"), "observed action card_id")
  offset = _exact_int(action.get("offset"), "observed action offset")
  if not 0 <= card_id <= 4:
    raise ValueError(f"observed action card_id out of range: {card_id}")
  if not 0 <= offset <= max_offset_frames:
    raise ValueError(
      f"observed action offset out of range: {offset} (limit {max_offset_frames})"
    )
  xy = action.get("xy")
  if card_id == 0:
    if xy is not None or offset != 0:
      raise ValueError("no-op observed action must have xy=null and offset=0")
    return _no_action(), 0
  if not isinstance(xy, (list, tuple)) and not hasattr(xy, "__len__"):
    raise ValueError("nonzero observed action must contain xy")
  if len(xy) != 2:
    raise ValueError("observed action xy must contain two coordinates")
  try:
    x, y = (float(xy[0]), float(xy[1]))
  except (TypeError, ValueError, OverflowError) as exc:
    raise ValueError("observed action xy coordinates must be numeric") from exc
  if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < 18 and 0 <= y < 32):
    raise ValueError(f"observed action xy out of range: {(x, y)}")
  return {"xy": [x, y], "card_id": card_id}, offset


@dataclass(frozen=True)
class ActionAlignment:
  previous_action: Dict[str, Any]
  patches: Tuple[Tuple[int, Dict[str, Any]], ...]
  raw_index: Optional[int]
  offset_frames: int
  offset_steps: int


class ObservedActionAligner:
  """Recreate offline offset repair, then right-shift to previous actions.

  ``ActionBuilder.offset`` is measured in perception updates.  The offline
  builder first moves a detected event backwards by ``ceil(offset/stride)``.
  Training then shifts that repaired raw action sequence one step to the
  right, so state ``t`` is conditioned on actual action ``t-1``.  Historical
  patches returned here let PolicyRuntime repair tokens that remain in its
  rolling history.  Offsets beyond the explicit bound fail closed.
  """
  def __init__(self, decision_stride: int, max_offset_frames: int):
    if decision_stride <= 0 or max_offset_frames <= 0:
      raise ValueError("action alignment cadence and offset limit must be positive")
    self.decision_stride = int(decision_stride)
    self.max_offset_frames = int(max_offset_frames)
    self.reset()

  def reset(self) -> None:
    self.raw_actions = []
    self.known_executed_indexes = set()

  @staticmethod
  def _same_cell(left: Dict[str, Any], right: Dict[str, Any]) -> bool:
    if left.get("card_id") != right.get("card_id"):
      return False
    if left.get("card_id") == 0:
      return left.get("xy") is None and right.get("xy") is None
    try:
      return tuple(int(float(value)) for value in left["xy"]) == tuple(
        int(float(value)) for value in right["xy"]
      )
    except (KeyError, TypeError, ValueError, OverflowError):
      return False

  def record_executed_action(self, action: Any) -> int:
    """Bind a known executed action to the current raw tick.

    A resident executor may call this only after it has its own verified tap
    receipt.  The action then becomes ``previous_action`` on the next observed
    tick; shadow inference itself never calls this method.  A later matching
    pixel observation is treated as an idempotent confirmation.
    """
    if not isinstance(action, dict):
      raise ValueError("executed action must be an object")
    action_with_offset = dict(action)
    action_with_offset.setdefault("offset", 0)
    normalized, offset = normalize_observed_action(
      action_with_offset,
      self.max_offset_frames,
    )
    if not normalized["card_id"] or offset != 0:
      raise ValueError("executed action must be a nonzero current-tick action")
    if not self.raw_actions:
      raise ValueError("cannot record an executed action before the first aligned tick")
    raw_index = len(self.raw_actions) - 1
    existing = self.raw_actions[raw_index]
    if existing["card_id"] and not self._same_cell(existing, normalized):
      raise ValueError(f"executed action conflicts with raw history index {raw_index}")
    self.raw_actions[raw_index] = normalized
    self.known_executed_indexes.add(raw_index)
    return raw_index

  def observe(self, observed_action: Any) -> ActionAlignment:
    action, offset_frames = normalize_observed_action(
      observed_action, self.max_offset_frames
    )
    sample_index = len(self.raw_actions)
    self.raw_actions.append(_no_action())
    raw_index = None
    offset_steps = 0
    patches = []
    if action["card_id"]:
      offset_steps = (
        (offset_frames - 1) // self.decision_stride + 1
        if offset_frames > 0 else 0
      )
      raw_index = sample_index - offset_steps
      if raw_index < 0:
        self.raw_actions.pop()
        raise ValueError(
          "observed action offset reaches before the audited episode history"
        )
      existing = self.raw_actions[raw_index]
      if existing["card_id"] != 0:
        if raw_index not in self.known_executed_indexes or not self._same_cell(existing, action):
          self.raw_actions.pop()
          raise ValueError(f"observed action collides with history index {raw_index}")
        action = existing
      else:
        self.raw_actions[raw_index] = action
      feature_index = raw_index + 1
      if feature_index < sample_index:
        patches.append((feature_index, dict(action)))

    previous = dict(self.raw_actions[sample_index - 1]) if sample_index else _no_action()
    return ActionAlignment(
      previous_action=previous,
      patches=tuple(patches),
      raw_index=raw_index,
      offset_frames=offset_frames,
      offset_steps=offset_steps,
    )


def _ocr_records(value: Any) -> Iterator[Tuple[str, float]]:
  """Yield PaddleOCR ``(text, confidence)`` records from nested output."""
  if isinstance(value, (list, tuple)):
    if len(value) == 2 and isinstance(value[0], str) and not isinstance(value[1], bool):
      try:
        confidence = float(value[1])
      except (TypeError, ValueError, OverflowError):
        confidence = math.nan
      yield value[0], confidence
      return
    for item in value:
      yield from _ocr_records(item)


def recognize_trainer(frame: Any, ocr: Any, min_confidence: float = 0.50) -> Dict[str, Any]:
  """Strictly recognize ``Trainer`` in either intro or live-battle UI.

  The versus animation renders the opponent name through the middle of the
  screen, while the settled arena keeps it in the narrow top-left banner.
  Checking the second crop only when the intro crop did not match keeps the
  once-per-episode gate cheap without depending on a precise animation frame.
  """
  if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
    return {"matched": False, "texts": []}
  height, width = int(frame.shape[0]), int(frame.shape[1])
  if height <= 0 or width <= 0:
    return {"matched": False, "texts": []}
  records = []
  crops = (
    # Opponent/player banners cross this region during the versus animation.
    frame[int(height * 0.15):int(height * 0.72), :],
    # Once battle UI settles, the persistent opponent label is at top-left.
    frame[int(height * 0.035):int(height * 0.105), :int(width * 0.66)],
  )
  for crop in crops:
    results = ocr(crop, pil=False)
    for text, confidence in _ocr_records(results):
      if not math.isfinite(confidence) or confidence < min_confidence:
        continue
      normalized = re.sub(r"[^a-z]", "", text.casefold())
      records.append({"text": text, "confidence": confidence})
      if "trainer" in normalized:
        return {"matched": True, "texts": records}
  return {"matched": False, "texts": records}


class PolicyRuntime:
  """Official policy inference with audited previous-action/RTG history."""
  state_keys = ("arena", "arena_mask", "cards", "elixir")
  action_keys = ("select", "pos")

  def __init__(self, checkpoint_dir: Path, epoch: int, initial_rtg: float, *,
               prefix_buckets: bool = False, frame_cache: bool = False):
    import jax
    from katacr.policy.offline.starformer import StARConfig, StARformer, TrainConfig
    from katacr.utils.ckpt_manager import CheckpointManager

    if not checkpoint_dir.is_dir():
      raise FileNotFoundError(f"portable policy checkpoint directory does not exist: {checkpoint_dir}")
    epoch_dir = checkpoint_dir / f"{epoch:03d}"
    if not epoch_dir.is_dir():
      raise FileNotFoundError(f"portable policy epoch does not exist: {epoch_dir}")
    import orbax.checkpoint as ocp
    manager = CheckpointManager(str(checkpoint_dir))
    config = dict(ocp.CheckpointManager.restore(
      manager, epoch, args=ocp.args.Composite(config=ocp.args.JsonRestore()))["config"])
    if not config.get("pred_card_idx"):
      raise ValueError("shadow runner requires a policy with pred_card_idx=true")
    if "cnn_mode" not in config:
      config["cnn_mode"] = "resnet"
    # Retrained checkpoints (2026-11, ios/server_training) record their class;
    # "attr" adds zero-initialised unit/card attribute projections;
    # "condpos" adds a card-conditioned joint position head whose default
    # outputs keep the (select, y, x, delay) interface used below.
    self.model_variant = config.get("model_variant", "base")
    if self.model_variant in ("attr", "condpos", "opp"):
      import sys
      training_dir = str(Path(__file__).resolve().parent / "server_training")
      if training_dir not in sys.path:
        sys.path.insert(0, training_dir)
      if self.model_variant == "attr":
        from starformer_attr import StARformerAttr
        self.model = StARformerAttr(StARConfig(**config))
      elif self.model_variant == "opp":
        # "opp" (2026-11-08) adds zero-init opponent-state inputs (detected
        # opponent plays -> elixir estimate, last four plays, revealed cards),
        # computed per observation by opp_features.OppLiveFeatures exactly as
        # in the training cache; history key "opp" is appended below.
        from starformer_opp import StARformerOpp
        self.model = StARformerOpp(StARConfig(**config))
        self.state_keys = PolicyRuntime.state_keys + ("opp",)
      else:
        from starformer_condpos import StARformerCondPos
        self.model = StARformerCondPos(StARConfig(**config))
    elif self.model_variant == "base":
      self.model = StARformer(StARConfig(**config))
    else:
      raise ValueError(f"unknown policy model_variant: {self.model_variant}")
    train_state = self.model.get_state(TrainConfig(**config), train=False)
    # Restore onto this process's device: checkpoints written on the training
    # server's GPU record a CUDA sharding that does not exist on the Mac.
    # (get_state(train=False) holds placeholder params, so derive the real
    # parameter shapes abstractly without running the model.)
    import jax.numpy as jnp
    steps, bars = int(config["n_step"]), int(self.model.cfg.n_bar_size)
    dummy = ({"arena": jnp.zeros((1, steps, 32, 18, 2 + 2 * bars), jnp.int32),
              "arena_mask": jnp.zeros((1, steps, 32, 18), bool),
              "cards": jnp.zeros((1, steps, 5), jnp.int32), "elixir": jnp.zeros((1, steps), jnp.int32)},
             {"select": jnp.zeros((1, steps), jnp.int32), "pos": jnp.zeros((1, steps, 2), jnp.int32)},
             jnp.zeros((1, steps), jnp.float32), jnp.zeros((1, steps), jnp.int32))
    shapes = jax.eval_shape(lambda: self.model.init(jax.random.PRNGKey(0), *dummy, train=False))
    device = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    abstract = jax.tree_util.tree_map(
      lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=device), {"params": shapes["params"]})
    restored = ocp.CheckpointManager.restore(
      manager, epoch, args=ocp.args.Composite(variables=ocp.args.StandardRestore(abstract)))
    self.train_state = train_state.replace(
      params=restored["variables"]["params"], tx=None, opt_state=None
    )
    self.config = self.model.cfg
    self.n_step = int(self.config.n_step)
    self.max_delay = int(self.config.max_delay)
    self.initial_rtg = float(initial_rtg)
    self.reset_episode()

    def forward(params, states, actions, rtgs, timesteps):
      return self.model.apply(
        {"params": params}, states, actions, rtgs, timesteps, train=False
      )
    self._forward = jax.jit(forward)
    self.frame_cache_enabled = bool(frame_cache)
    self._frame_cache = None
    self._frame_cache_error = None
    self._frame_cache_ready = False
    if self.frame_cache_enabled:
      try:
        try:
          from policy_frame_cache_adapter import PolicyFrameCache
        except ModuleNotFoundError:
          from ios.policy_frame_cache_adapter import PolicyFrameCache
        self._frame_cache = PolicyFrameCache(self.model, self.train_state.params)
      except Exception as exc:
        self._frame_cache_error = f"{type(exc).__name__}: {exc}"
    self.prefix_buckets_enabled = bool(prefix_buckets)
    self._prefix_forward = None
    self._prefix_warmed = set()
    self._prefix_error = None
    if self.prefix_buckets_enabled:
      try:
        try:
          from policy_prefix_adapter import clone_prefix_model
        except ModuleNotFoundError:
          from ios.policy_prefix_adapter import clone_prefix_model
        prefix_model = clone_prefix_model(self.model)

        def prefix_forward(params, states, actions, rtgs, timesteps):
          return prefix_model.apply(
            {"params": params}, states, actions, rtgs, timesteps, train=False
          )
        self._prefix_forward = jax.jit(prefix_forward)
      except Exception as exc:
        self._prefix_error = f"{type(exc).__name__}: {exc}"

  def _prefix_bucket(self, history_steps: int) -> int:
    try:
      from policy_prefix_adapter import prefix_bucket
    except ModuleNotFoundError:
      from ios.policy_prefix_adapter import prefix_bucket
    return prefix_bucket(history_steps, self.n_step)

  def _inference_inputs(self, steps: int) -> Tuple[Any, Any, Any, Any]:
    return (
      {key: self._pad(values, steps) for key, values in self.states.items()},
      {key: self._pad(values, steps) for key, values in self.actions.items()},
      self._pad(self.rtgs, steps), self._pad(self.timesteps, steps),
    )

  def prewarm_prefix_buckets(self) -> Dict[str, Any]:
    """Compile every allowed shape before battle, using existing observations.

    This does not add, repeat, or remove policy history.  Shorter-than-history
    inputs here are compile-only examples, never policy decisions.  Suggestion
    inference uses only warmed ceil buckets that retain every real step.
    """
    import jax
    if not self.timesteps:
      raise RuntimeError("prefix prewarm requires existing observations")
    metadata = {"enabled": self.prefix_buckets_enabled,
                "history_steps": self.history_steps, "buckets": [],
                "position_rows": self.n_step * 2, "error": self._prefix_error}
    if not self.prefix_buckets_enabled:
      return metadata
    buckets = sorted({step for step in (2, 4, 8, 16, 32, 50)
                      if step <= self.n_step} | {self.n_step})
    # Warm the canonical fallback first; never compile a prefix in suggest().
    order = [self.n_step, *(step for step in buckets if step != self.n_step)]
    for steps in order:
      forward = self._forward if steps == self.n_step else self._prefix_forward
      started = time.perf_counter()
      record = {"steps": steps, "canonical": steps == self.n_step,
                "compile_example_history_steps": min(self.history_steps, steps)}
      if forward is None:
        record.update(ready=False, error=self._prefix_error or "prefix model unavailable")
      else:
        try:
          jax.device_get(forward(self.train_state.params, *self._inference_inputs(steps)))
          self._prefix_warmed.add(steps)
          record["ready"] = True
        except Exception as exc:
          self._prefix_error = f"{type(exc).__name__}: {exc}"
          record.update(ready=False, error=self._prefix_error)
      record["elapsed_ms"] = (time.perf_counter() - started) * 1000
      metadata["buckets"].append(record)
    metadata["error"] = self._prefix_error
    metadata["all_ready"] = all(record["ready"] for record in metadata["buckets"])
    return metadata

  def prewarm_frame_cache(self) -> Dict[str, Any]:
    """Warm and cross-check all four heads before any live action is enabled."""
    import jax
    import numpy as np
    metadata = {"enabled": self.frame_cache_enabled, "ready": False,
                "error": self._frame_cache_error, "window_steps": self.n_step}
    if not self.frame_cache_enabled or self._frame_cache is None:
      return metadata
    try:
      inputs = self._inference_inputs(self.n_step)
      metadata["prewarm"] = self._frame_cache.prewarm(self.train_state.params, *inputs)
      canonical = jax.device_get(self._forward(self.train_state.params, *inputs))
      cached = jax.device_get(self._frame_cache.forward(self.train_state.params, *inputs))
      if (not isinstance(canonical, (list, tuple)) or len(canonical) != 4 or
          not isinstance(cached, (list, tuple)) or len(cached) != 4):
        raise ValueError("cache validation requires all four original heads")
      checks = []
      for name, expected, actual in zip(("select", "y", "x", "delay"), canonical, cached):
        expected, actual = np.asarray(expected), np.asarray(actual)
        same_shape = expected.shape == actual.shape
        finite = same_shape and np.isfinite(expected).all() and np.isfinite(actual).all()
        close = bool(finite and np.allclose(expected, actual, atol=2e-4, rtol=2e-5))
        same_argmax = bool(finite and np.array_equal(
          np.argmax(expected, axis=-1), np.argmax(actual, axis=-1)))
        checks.append({"head": name, "allclose": close, "argmax_equal": same_argmax,
                       "max_abs_error": float(np.max(np.abs(expected-actual))) if finite else None})
      metadata["equivalence"] = checks
      if not all(check["allclose"] and check["argmax_equal"] for check in checks):
        raise ValueError("frame cache differs from canonical policy on actual warmup inputs")
      self._frame_cache_ready = True
      self._frame_cache_error = None
      metadata["ready"] = True
      metadata["error"] = None
    except Exception as exc:
      self._frame_cache_ready = False
      self._frame_cache_error = f"{type(exc).__name__}: {exc}"
      metadata["error"] = self._frame_cache_error
    return metadata

  @property
  def history_steps(self) -> int:
    return min(len(self.timesteps), self.n_step)

  def reset_episode(self) -> None:
    self.rtg = float(self.initial_rtg)
    self.states = {key: [] for key in self.state_keys}
    self.actions = {key: [] for key in self.action_keys}
    self.rtgs = []
    self.timesteps = []
    self._opp_live = None
    if getattr(self, "model_variant", "base") == "opp":
      from katacr.constants.label_list import unit_list
      from opp_features import OppLiveFeatures
      self._opp_live = OppLiveFeatures(unit_list)
    cache = getattr(self, "_frame_cache", None)
    if cache is not None:
      # Compile shapes survive reset; no historical embeddings cross games.
      cache.reset()

  @staticmethod
  def _pad(values: Sequence[Any], target: int) -> Any:
    import numpy as np
    array = np.expand_dims(np.stack(values[-target:]), 0)
    missing = target - array.shape[1]
    if missing > 0:
      pads = [(0, 0)] * array.ndim
      pads[1] = (0, missing)
      array = np.pad(array, pads, mode="constant", constant_values=0)
    return array

  @staticmethod
  def _action_feature(action: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np
    card_id = _exact_int(action.get("card_id"), "aligned action card_id")
    if not 0 <= card_id <= 4:
      raise ValueError(f"aligned action card_id out of range: {card_id}")
    xy = action.get("xy")
    if card_id == 0:
      if xy is not None:
        raise ValueError("aligned no-op action must have xy=null")
      pos = np.array((0, -1), np.int32)
    else:
      normalized, _ = normalize_observed_action(
        {"card_id": card_id, "xy": xy, "offset": 0}, MAX_ACTION_OFFSET_FRAMES
      )
      pos = np.asarray(normalized["xy"], np.int32)[::-1]
    return {
      "select": np.array(card_id, np.int32),
      "pos": pos,
    }

  def replace_action(self, history_index: int, action: Dict[str, Any]) -> None:
    """Repair one already-appended previous-action token by absolute index."""
    if not 0 <= history_index < len(self.timesteps):
      raise ValueError(f"action patch index is outside policy history: {history_index}")
    feature = self._action_feature(action)
    for key in self.action_keys:
      self.actions[key][history_index] = feature[key]

  def add_observation(self, state: Dict[str, Any], previous_action: Dict[str, Any], reward: Any):
    """Append state t with actual action t-1, matching train/eval ordering.

    Evaluator semantics update desired RTG with the transition reward *before*
    appending the next state.  The first live observation is the reset-state
    analogue and therefore starts at ``initial_rtg``.
    """
    import numpy as np
    from katacr.policy.offline.dataset import build_feature

    if isinstance(reward, bool):
      raise ValueError("reward must be finite numeric data")
    try:
      reward_value = float(reward)
    except (TypeError, ValueError, OverflowError) as exc:
      raise ValueError("reward must be finite numeric data") from exc
    if not math.isfinite(reward_value):
      raise ValueError("reward must be finite numeric data")
    next_rtg = max(self.rtg - reward_value, 1.0) if self.timesteps else self.rtg

    # build_feature remains authoritative for state encoding.  Pass the
    # already right-shifted action and independently cross-check its feature so
    # future upstream changes cannot silently undo the temporal convention.
    state_feature, action_feature = build_feature(state, previous_action)
    expected_action = self._action_feature(previous_action)
    for key in self.action_keys:
      if not np.array_equal(action_feature[key], expected_action[key]):
        raise ValueError(f"upstream action feature disagrees for {key}")
    timestep = _exact_int(state.get("time"), "state time")
    timestep = min(timestep, int(self.config.max_timestep))
    opp_live = getattr(self, "_opp_live", None)   # only the "opp" variant sets it (reset_episode)
    if opp_live is not None:
      state_feature = dict(state_feature, opp=opp_live.update_from_unit_infos(
        time.monotonic(), timestep, state.get("unit_infos")))
    self.rtg = next_rtg
    for key in self.state_keys:
      self.states[key].append(state_feature[key])
    for key in self.action_keys:
      self.actions[key].append(action_feature[key])
    self.rtgs.append(np.array(self.rtg, np.float32))
    self.timesteps.append(np.array(max(timestep, 0), np.int32))
    return len(self.timesteps) - 1

  def suggest(self) -> Dict[str, Any]:
    import jax
    import numpy as np

    if not self.timesteps:
      raise RuntimeError("policy history is empty")
    forward_steps = self.n_step
    forward = self._forward
    prefix_status = "disabled"
    cache_status = "disabled"
    using_cache = bool(getattr(self, "_frame_cache_ready", False))
    if using_cache:
      forward = self._frame_cache.forward
      cache_status = "warmed_full_window"
      prefix_status = "superseded_by_full_window_cache"
    elif getattr(self, "frame_cache_enabled", False):
      cache_status = "canonical_fallback_unready"
    if not using_cache and getattr(self, "prefix_buckets_enabled", False):
      bucket = self._prefix_bucket(self.history_steps)
      if bucket == self.n_step:
        prefix_status = "canonical_full_history"
      elif bucket in self._prefix_warmed and self._prefix_forward is not None:
        forward_steps, forward = bucket, self._prefix_forward
        prefix_status = "warmed_prefix"
      else:
        prefix_status = "canonical_fallback_unwarmed"
    try:
      logits = jax.device_get(forward(self.train_state.params, *self._inference_inputs(forward_steps)))
    except Exception as exc:
      if using_cache:
        using_cache = False
        self._frame_cache_ready = False
        self._frame_cache_error = f"{type(exc).__name__}: {exc}"
        cache_status = "canonical_fallback_error"
        prefix_status = "canonical_fallback_cache_error"
        logits = jax.device_get(self._forward(
          self.train_state.params, *self._inference_inputs(self.n_step)))
      elif forward_steps == self.n_step:
        raise
      else:
        self._prefix_error = f"{type(exc).__name__}: {exc}"
        self._prefix_warmed.discard(forward_steps)
        forward_steps, prefix_status = self.n_step, "canonical_fallback_error"
        logits = jax.device_get(self._forward(
          self.train_state.params, *self._inference_inputs(self.n_step)))
    if not isinstance(logits, (list, tuple)) or len(logits) != 4:
      raise ValueError("policy forward must return four logit heads")
    step_index = min(len(self.timesteps), self.n_step) - 1
    names = ("select", "y", "x", "delay")
    sizes = (4, 32, 18, self.max_delay + 1)
    heads = []
    for name, size, value in zip(names, sizes, logits):
      array = np.asarray(value)
      if array.ndim != 3 or array.shape[0] != 1 or array.shape[2] != size:
        raise ValueError(f"policy {name} logits have unexpected shape: {array.shape}")
      head = np.asarray(array[0, step_index], dtype=np.float64)
      if head.shape != (size,) or not np.isfinite(head).all():
        raise ValueError(f"policy {name} logits are non-finite or malformed")
      heads.append(head)
    select_logits, y_logits, x_logits, delay_logits = heads
    raw = [
      int(np.argmax(select_logits)) + 1,
      int(np.argmax(x_logits)),
      int(np.argmax(y_logits)),
      int(np.argmax(delay_logits)),
    ]
    suggestion = validate_model_action(raw, self.max_delay)
    probs = {
      "slot": _softmax(select_logits),
      "x": _softmax(x_logits),
      "y": _softmax(y_logits),
      "delay": _softmax(delay_logits),
    }
    suggestion["confidence"] = {
      key: float(values[index])
      for key, values, index in (
        ("slot", probs["slot"], suggestion["slot"] - 1),
        ("x", probs["x"], suggestion["x"]),
        ("y", probs["y"], suggestion["y"]),
        ("delay", probs["delay"], suggestion["delay"]),
      )
    }
    suggestion["history_steps"] = min(len(self.timesteps), self.n_step)
    delay_order = np.argsort(probs["delay"])[::-1]
    suggestion["delay_statistics"] = {
      "probability_within_2_steps": float(np.sum(probs["delay"][:3])),
      "expected_steps": float(np.dot(probs["delay"], np.arange(len(probs["delay"])))),
      "top_two_probability_gap": float(probs["delay"][delay_order[0]] - probs["delay"][delay_order[1]]),
      "probabilities": [float(value) for value in probs["delay"]],
      "semantics": "nearest_future_demonstrated_action_not_a_countdown_or_threat_score",
    }
    suggestion["spatial_statistics"] = {
      "x_probabilities": [float(value) for value in probs["x"]],
      "y_probabilities": [float(value) for value in probs["y"]],
      "slot_probabilities": [float(value) for value in probs["slot"]],
      "semantics": "original_independent_heads_not_joint_counterplay_value",
    }
    suggestion["forward_steps"] = forward_steps
    suggestion["policy_prefix"] = {
      "enabled": getattr(self, "prefix_buckets_enabled", False),
      "status": prefix_status, "error": getattr(self, "_prefix_error", None),
    }
    cache = getattr(self, "_frame_cache", None)
    suggestion["policy_frame_cache"] = {
      **(getattr(cache, "last_metadata", {}) if using_cache and cache is not None else {}),
      "enabled": getattr(self, "frame_cache_enabled", False),
      "status": cache_status, "error": getattr(self, "_frame_cache_error", None),
    }
    return suggestion


def _load_target_checkout(source_root: Path) -> None:
  def module_locations(module: Any) -> Sequence[Path]:
    locations = []
    module_file = getattr(module, "__file__", None)
    if module_file:
      locations.append(Path(module_file).resolve())
    for item in getattr(module, "__path__", ()):
      locations.append(Path(item).resolve())
    return locations

  def belongs_to_source(module: Any) -> bool:
    package_root = (source_root / "katacr").resolve()
    return any(path == package_root or source_root in path.parents for path in module_locations(module))

  if not (source_root / "katacr").is_dir():
    raise FileNotFoundError(f"KataCR source package does not exist: {source_root / 'katacr'}")
  existing = sys.modules.get("katacr")
  if existing is not None:
    if not belongs_to_source(existing):
      raise RuntimeError(f"wrong katacr package already imported: {module_locations(existing)}")
  source_text = str(source_root)
  # An existing lower-priority checkout path must still outrank the current
  # working directory's local katacr package. Never silently import that fork.
  if source_text in sys.path:
    sys.path.remove(source_text)
  sys.path.insert(0, source_text)
  if existing is None:
    # Upstream is a namespace package (no __init__.py). A regular local
    # package otherwise wins even when upstream is first on sys.path.
    import importlib.machinery
    import importlib.util
    spec = importlib.machinery.PathFinder.find_spec("katacr", [source_text])
    if spec is None:
      raise ImportError(f"requested checkout has no katacr package: {source_root}")
    package = importlib.util.module_from_spec(spec)
    sys.modules["katacr"] = package
    if spec.loader is not None:
      spec.loader.exec_module(package)
  import katacr
  if not belongs_to_source(katacr):
    raise RuntimeError(f"failed to import requested KataCR checkout: {module_locations(katacr)}")


def _frame_readiness(info: Dict[str, Any], detection_count: int) -> Tuple[bool, str]:
  import numpy as np
  card_correction = info.get("card_correction")
  if card_correction is not None:
    if not isinstance(card_correction, dict) or card_correction.get("accepted") is not True:
      return False, "card_correction_rejected"
  raw_time = info.get("time")
  if isinstance(raw_time, (str, bytes, bool)):
    return False, "timer_not_recognized"
  try:
    time_number = float(raw_time)
    time_integer = int(raw_time)
  except (TypeError, ValueError, OverflowError):
    return False, "timer_not_recognized"
  if (isinstance(raw_time, bool) or not np.isfinite(time_number) or
      time_number != time_integer or time_integer < 0):
    return False, "timer_not_recognized"
  cards = info.get("cards")
  if not isinstance(cards, (list, tuple, np.ndarray)) or len(cards) != 5:
    return False, "cards_not_recognized"
  cards = list(cards)
  if any(not isinstance(card, str) or not card.strip() for card in cards):
    return False, "cards_not_recognized"
  if any(card.casefold() == "empty" for card in cards):
    return False, "empty_cards"
  if len(set(cards)) != len(cards):
    return False, "duplicate_cards"
  known_cards = info.get("card2idx")
  if not isinstance(known_cards, dict) or any(card not in known_cards for card in cards):
    return False, "unknown_cards"
  elixir = info.get("elixir")
  if isinstance(elixir, (str, bytes, bool)):
    return False, "elixir_not_recognized"
  try:
    elixir_number = float(elixir)
    elixir_integer = int(elixir)
  except (TypeError, ValueError, OverflowError):
    return False, "elixir_not_recognized"
  if (isinstance(elixir, bool) or not np.isfinite(elixir_number) or
      elixir_number != elixir_integer or not 0 <= elixir_integer <= 10):
    return False, "elixir_not_recognized"
  if detection_count <= 0:
    return False, "no_arena_detections"
  return True, "ready"


def _decorate_suggestion(
  suggestion: Dict[str, Any], cards: Any, elixir: Any, *, receipt_verified: bool,
) -> Dict[str, Any]:
  from katacr.constants.card_list import card2elixir
  suggestion = dict(suggestion)
  reasons = []
  card_name = None
  slot = suggestion["slot"]
  if isinstance(cards, (list, tuple)) and len(cards) > slot:
    card_name = cards[slot]
  suggestion["card"] = card_name
  if card_name in (None, "empty"):
    reasons.append("empty_or_unknown_card")
  cost = card2elixir.get(card_name) if card_name is not None else None
  suggestion["elixir_cost"] = cost
  if cost is None:
    reasons.append("unknown_card_cost")
  if cost is not None and elixir is not None and cost > int(elixir):
    reasons.append("insufficient_elixir")
  if not suggestion["safe_own_half"]:
    reasons.append("outside_safe_own_half")
  suggestion["shadow_suggestible"] = not reasons
  live_reasons = list(reasons)
  if not receipt_verified:
    live_reasons.append("no_current_training_receipt")
  suggestion["eligible_for_future_live"] = not live_reasons
  suggestion["advisory_reasons"] = reasons
  suggestion["future_live_reasons"] = live_reasons
  return suggestion


def _suggestion_id(
  run_id: str,
  frame_id: int,
  captured_at: str,
  suggestion: Dict[str, Any],
  evidence_sha256: str,
) -> str:
  payload = {
    "event_schema": SUGGESTION_EVENT_SCHEMA,
    "run_id": run_id,
    "frame_id": frame_id,
    "captured_at": captured_at,
    "suggestion": suggestion,
    "evidence_sha256": evidence_sha256,
  }
  encoded = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":")).encode()
  return hashlib.sha256(encoded).hexdigest()


def _default_output_dir() -> Path:
  stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  return Path(__file__).resolve().parent / "test_out" / f"training_camp_shadow_{stamp}"


def run(args: argparse.Namespace) -> int:
  """Run finite shadow inference.  Any exception stops processing immediately."""
  enforce_shadow_environment()
  assert_shadow_environment()
  os.environ.setdefault("MPLBACKEND", "Agg")
  os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/katacr-shadow-mpl")
  os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/katacr-shadow-cache")
  os.environ.setdefault("YOLO_CONFIG_DIR", "/private/tmp/katacr-shadow-yolo")

  import cv2
  import numpy as np

  receipt = (
    validate_training_receipt(args.training_receipt)
    if args.training_receipt is not None else None
  )
  receipt_verified = receipt is not None
  _load_target_checkout(args.source_root)
  output_dir = args.output_dir or _default_output_dir()
  output_dir.mkdir(parents=True, exist_ok=False)
  steps_path = output_dir / "steps.jsonl"
  summary_path = output_dir / "summary.json"
  first_path = output_dir / "first_frame.png"
  last_path = output_dir / "last_frame.png"
  run_id = secrets.token_hex(16)

  metadata = {
    "status": "initializing",
    "result_level": "initializing",
    "run_id": run_id,
    "mode": "shadow_only",
    "control": "none",
    "source": str(args.image) if args.image is not None else args.wda_mjpeg,
    "source_kind": "image" if args.image is not None else "wda_mjpeg_get_only",
    "source_root": args.source_root,
    "checkpoint_root": args.checkpoints_root,
    "policy_dir": args.policy_dir,
    "policy_epoch": args.policy_epoch,
    "paddleocr_root": args.paddleocr_root,
    "ios_elixir_bbox": IOS_ELIXIR_BBOX,
    "training_receipt_verified": receipt_verified,
    "training_receipt_sha256": receipt["sha256"] if receipt else None,
    "training_receipt_schema": receipt["schema"] if receipt else None,
    "future_live_eligible_without_receipt": False,
    "trainer_confirm_frames_required": TRAINER_CONFIRM_FRAMES,
    "trainer_ocr_max_episode_frames": TRAINER_OCR_MAX_FRAMES,
    "max_action_offset_frames": args.max_action_offset_frames,
    "previous_action_alignment": "offset_repair_then_right_shift_one_decision",
    "rtg_order": "subtract_transition_reward_before_next_state",
    "started_at": datetime.now(timezone.utc).isoformat(),
  }
  summary_path.write_text(json.dumps(_jsonable(metadata), indent=2) + "\n")

  source = None
  last_frame = None
  row_count = suggestion_count = ready_count = pipeline_count = 0
  episode_resets = cadence_resets = 0
  trainer_confirmed = False
  started = time.perf_counter()
  try:
    init_started = time.perf_counter()
    with KataCRRuntimePatches(args.checkpoints_root, args.paddleocr_root):
      from katacr.policy.perceptron.sar_builder import SARBuilder
      sar = SARBuilder(verbose=True)
      sar_runtime = configure_sar_runtime(sar, args.torch_device)
      metadata["sar_runtime"] = sar_runtime
      policy = PolicyRuntime(args.policy_dir, args.policy_epoch, args.rtg)
      action_aligner = ObservedActionAligner(
        args.decision_stride, args.max_action_offset_frames
      )

      receipt_trainer_evidence = None
      trainer_streak = 0
      if receipt is not None:
        receipt_after = cv2.imread(
          str(receipt["evidence"]["after"]["path"]), cv2.IMREAD_COLOR
        )
        if receipt_after is None:
          raise ValueError("could not decode receipt after evidence")
        receipt_trainer_evidence = recognize_trainer(
          receipt_after, sar.visual_fusion.ocr
        )
        if not receipt_trainer_evidence["matched"]:
          raise ValueError("receipt after evidence did not recognize a Trainer opponent")
        # The receipt-after image is the first independent Trainer observation;
        # at least one current stream frame must corroborate it.
        trainer_streak = 1
      metadata["receipt_after_trainer_recognized"] = bool(
        receipt_trainer_evidence and receipt_trainer_evidence["matched"]
      )
      init_ms = (time.perf_counter() - init_started) * 1000.0

      if args.image is not None:
        source = ImageFrameSource(args.image, args.repeat)
        frames = iter(source)
      else:
        source = ReadOnlyMjpegSource(args.wda_mjpeg, args.read_timeout)
        frames = source.frames(args.max_frames)

      perception_success = 0
      last_timer = None
      previous_frame_id = None
      trainer_confirmation_pending = None
      trainer_confirmation_emitted = False
      trainer_confirmation_id = None
      trainer_ocr_attempts = 0
      with steps_path.open("w", encoding="utf-8", buffering=1) as log:
        for captured in frames:
          assert_shadow_environment()
          frame_started = time.perf_counter()
          frame = captured.image
          last_frame = frame.copy()
          if row_count == 0 and not cv2.imwrite(str(first_path), frame):
            raise IOError(f"failed to save first evidence image: {first_path}")
          capture_age_seconds = max(0.0, time.monotonic() - captured.captured_monotonic)
          captured_at = datetime.fromtimestamp(
            time.time() - capture_age_seconds, tz=timezone.utc
          ).isoformat()
          ratio = supported_ratio(frame)
          source_frame_gap = None
          cadence_continuous = True
          if previous_frame_id is not None:
            source_frame_gap = captured.frame_id - previous_frame_id
            if args.wda and not 1 <= source_frame_gap <= args.max_source_frame_gap:
              cadence_continuous = False
              cadence_resets += 1
              sar.reset()
              policy.reset_episode()
              action_aligner.reset()
              perception_success = 0
          previous_frame_id = captured.frame_id

          trainer_frame_evidence = None
          trainer_just_confirmed = False
          if not trainer_confirmed and trainer_ocr_attempts < TRAINER_OCR_MAX_FRAMES:
            trainer_ocr_attempts += 1
            trainer_frame_evidence = recognize_trainer(frame, sar.visual_fusion.ocr)
            if trainer_frame_evidence["matched"]:
              trainer_streak += 1
              if trainer_streak >= TRAINER_CONFIRM_FRAMES:
                trainer_confirmed = True
                trainer_just_confirmed = True
                trainer_path = output_dir / f"trainer_confirmation_frame_{captured.frame_id}.png"
                if not cv2.imwrite(str(trainer_path), frame):
                  raise IOError(f"failed to save Trainer confirmation evidence: {trainer_path}")
                trainer_confirmation_pending = {
                  "confirmed_at": captured_at,
                  "evidence_path": trainer_path.name,
                  "evidence_sha256": _sha256_file(trainer_path),
                  "trainer_records": trainer_frame_evidence["texts"],
                  "frame_id": captured.frame_id,
                }
            else:
              trainer_streak = 0
          row = {
            "frame_id": captured.frame_id,
            "source_frame_index": row_count + 1,
            "captured_at": captured_at,
            "frame_shape_hwc": list(frame.shape),
            "frame_age_ms": capture_age_seconds * 1000.0,
            "capture_ms": captured.capture_ms,
            "source_frame_gap": source_frame_gap,
            "cadence_continuous": cadence_continuous,
            "katacr_ratio_supported": ratio,
            "mode": "shadow_only",
            "control": "none",
            "pipeline_stage": "capture",
            "ready": False,
            "suggested": False,
            "suggestion": None,
            "trainer_seen_this_frame": bool(
              trainer_frame_evidence and trainer_frame_evidence["matched"]
            ),
            "trainer_just_confirmed": trainer_just_confirmed,
            "trainer_evidence_streak": trainer_streak,
            "trainer_ocr_attempts": trainer_ocr_attempts,
            "trainer_confirmed": trainer_confirmed,
            "training_receipt_verified": receipt_verified,
            "training_receipt_sha256": receipt["sha256"] if receipt else None,
          }
          if ratio is None:
            sar.reset()
            policy.reset_episode()
            action_aligner.reset()
            perception_success = 0
            cadence_resets += 1
            row.update(status="not_ready", skip_reason="unsupported_screen_ratio")
            row["end_to_end_ms"] = (time.perf_counter() - frame_started) * 1000.0
            log.write(json.dumps(_jsonable(row), separators=(",", ":")) + "\n")
            row_count += 1
            continue

          perception_started = time.perf_counter()
          updated = sar.update(frame)
          perception_ms = (time.perf_counter() - perception_started) * 1000.0
          row["perception_ms"] = perception_ms
          row["pipeline_stage"] = "perception"
          if updated is None:
            sar.reset()
            policy.reset_episode()
            action_aligner.reset()
            perception_success = 0
            cadence_resets += 1
            row.update(status="not_ready", skip_reason="perception_missing_tracker_ids")
            row["end_to_end_ms"] = (time.perf_counter() - frame_started) * 1000.0
            log.write(json.dumps(_jsonable(row), separators=(",", ":")) + "\n")
            row_count += 1
            continue

          info, perception_stages = updated
          detections = info["arena"].get_data()
          detection_count = int(len(detections))
          row["perception_stage_ms"] = {
            name: float(seconds) * 1000.0
            for name, seconds in zip(("visual", "action", "state", "reward"), perception_stages)
          }
          raw_cards = info.get("cards")
          cards = list(raw_cards) if isinstance(raw_cards, (list, tuple, np.ndarray)) else []
          row.update(
            detections=detection_count,
            cards=cards,
            card_correction=info.get("card_correction"),
            elixir=info.get("elixir"),
            game_time=info.get("time"),
          )
          ready, readiness_reason = _frame_readiness(info, detection_count)
          trainer_event_this_row = False
          timer_is_rollback = bool(
            ready and last_timer is not None and int(info["time"]) < last_timer
          )
          if (ready and not timer_is_rollback and trainer_confirmation_pending is not None and
              not trainer_confirmation_emitted):
            confirmation_payload = {
              "event_schema": "katacr.trainer_confirmation/v1",
              "event": "trainer_confirmation",
              "confirmed_at": trainer_confirmation_pending["confirmed_at"],
              "training_receipt_sha256": receipt["sha256"] if receipt else None,
              "evidence_sha256": trainer_confirmation_pending["evidence_sha256"],
              "frame_id": trainer_confirmation_pending["frame_id"],
              "game_time": int(info["time"]),
              "cards": cards,
              "elixir": int(info["elixir"]),
              "trainer_records": trainer_confirmation_pending["trainer_records"],
            }
            trainer_confirmation_id = hashlib.sha256(
              json.dumps(
                _jsonable(confirmation_payload), sort_keys=True, separators=(",", ":")
              ).encode()
            ).hexdigest()
            confidences = [
              float(item["confidence"])
              for item in trainer_confirmation_pending["trainer_records"]
            ]
            row.update(
              event_schema="katacr.trainer_confirmation/v1",
              event="trainer_confirmation",
              trainer_confirmation_id=trainer_confirmation_id,
              evidence_path=trainer_confirmation_pending["evidence_path"],
              evidence_sha256=trainer_confirmation_pending["evidence_sha256"],
              confirmed_at=trainer_confirmation_pending["confirmed_at"],
              trainer_texts=[
                item["text"] for item in trainer_confirmation_pending["trainer_records"]
              ],
              trainer_confidence=max(confidences) if confidences else None,
            )
            trainer_confirmation_emitted = True
            trainer_event_this_row = True
          if not ready:
            sar.reset()
            policy.reset_episode()
            action_aligner.reset()
            perception_success = 0
            cadence_resets += 1
            row.update(status="not_ready", skip_reason=readiness_reason)
          else:
            timer = int(info["time"])
            if last_timer is not None and timer < last_timer:
              prior_timer = last_timer
              episode_resets += 1
              sar.reset()
              policy.reset_episode()
              action_aligner.reset()
              perception_success = 0
              last_timer = None
              trainer_streak = 0
              trainer_confirmed = False
              trainer_ocr_attempts = 0
              trainer_confirmation_pending = None
              trainer_confirmation_emitted = False
              trainer_confirmation_id = None
              row.update(
                status="episode_reset",
                skip_reason="timer_rollback",
                prior_game_time=prior_timer,
                trainer_confirmed=False,
              )
              row["end_to_end_ms"] = (time.perf_counter() - frame_started) * 1000.0
              log.write(json.dumps(_jsonable(row), separators=(",", ":")) + "\n")
              row_count += 1
              continue
            last_timer = timer
            perception_success += 1

          if not ready:
            pass
          elif not cadence_continuous:
            row.update(status="not_ready", skip_reason="source_cadence_discontinuity")
          elif trainer_event_this_row:
            row.update(status="battle_gate_confirmed", skip_reason=None)
          elif perception_success % args.decision_stride:
            reason = "decision_stride"
            if perception_success < args.warmup_frames:
              reason = f"perception_warmup_{perception_success}_of_{args.warmup_frames}"
            row.update(status="warming", skip_reason=reason)
          else:
            # Consume SAR at the same nominal cadence used during training,
            # including warmup.  In particular, this keeps the history of
            # actions observed in pixels; an unexecuted suggestion is never
            # fed back as if it happened.
            sar_started = time.perf_counter()
            state, observed_action, reward, sar_internal_seconds = sar.get_sar(verbose=False)
            sar_ms = (time.perf_counter() - sar_started) * 1000.0
            row.update(
              sar_get_ms=sar_ms,
              sar_internal_ms=float(sar_internal_seconds) * 1000.0,
              state_time=state.get("time"),
              unit_count=len(state.get("unit_infos", [])),
              observed_action=observed_action,
              reward=reward,
            )
            if _exact_int(state.get("time"), "state time") != int(info["time"]):
              raise ValueError("SAR state time disagrees with current perception timer")
            alignment = action_aligner.observe(observed_action)
            for history_index, patched_action in alignment.patches:
              policy.replace_action(history_index, patched_action)
            policy.add_observation(state, alignment.previous_action, reward)
            row.update(
              aligned_previous_action=alignment.previous_action,
              action_offset_frames=alignment.offset_frames,
              action_offset_steps=alignment.offset_steps,
              action_raw_history_index=alignment.raw_index,
              action_history_patches=[
                {"history_index": index, "action": action}
                for index, action in alignment.patches
              ],
            )
            row["policy_history_steps"] = policy.history_steps
            row["policy_rtg"] = policy.rtg
            row["pipeline_stage"] = "history"
            if perception_success < args.warmup_frames:
              row.update(
                status="warming",
                skip_reason=f"perception_warmup_{perception_success}_of_{args.warmup_frames}",
              )
            elif policy.history_steps < 2:
              row.update(status="warming", skip_reason="policy_history_1_of_2")
            else:
              policy_started = time.perf_counter()
              candidate = policy.suggest()
              row["policy_ms"] = (time.perf_counter() - policy_started) * 1000.0
              pipeline_count += 1
              candidate = _decorate_suggestion(
                candidate, row["cards"], row["elixir"],
                receipt_verified=receipt_verified,
              )
              row.update(
                status="pipeline",
                pipeline_stage="policy",
                pipeline_output=candidate,
                skip_reason="predicted_future_action_not_ready",
              )
              decision_age_ms = max(
                0.0, (time.monotonic() - captured.captured_monotonic) * 1000.0
              )
              row["decision_age_ms"] = decision_age_ms
              if candidate["delay"] != 0:
                pass
              elif not trainer_confirmed:
                row["skip_reason"] = "trainer_not_confirmed_in_current_episode"
              elif args.wda and decision_age_ms > args.max_decision_age_ms:
                row["skip_reason"] = "stale_decision"
              else:
                ready_count += 1
                row.update(status="ready", ready=True, skip_reason=None)
                if not candidate["shadow_suggestible"]:
                  row["skip_reason"] = "candidate_failed_shadow_safety"
                else:
                  evidence_path = output_dir / (
                    f"suggestion_{suggestion_count + 1:04d}_frame_{captured.frame_id}.png"
                  )
                  if not cv2.imwrite(str(evidence_path), frame):
                    raise IOError(f"failed to save suggestion evidence: {evidence_path}")
                  evidence_sha256 = _sha256_file(evidence_path)
                  suggestion_id = _suggestion_id(
                    run_id, captured.frame_id, captured_at, candidate, evidence_sha256
                  )
                  row.update(
                    status="suggested",
                    suggested=True,
                    suggestion=candidate,
                    suggestion_id=suggestion_id,
                    event_schema=SUGGESTION_EVENT_SCHEMA,
                    event="shadow_suggestion",
                    evidence_path=evidence_path.name,
                    evidence_sha256=evidence_sha256,
                    trainer_confirmation_id=trainer_confirmation_id,
                    episode_receipt_sha256=None,
                    skip_reason=None,
                  )
                  suggestion_count += 1

          row["end_to_end_ms"] = (time.perf_counter() - frame_started) * 1000.0
          log.write(json.dumps(_jsonable(row), separators=(",", ":")) + "\n")
          row_count += 1

    if last_frame is not None and not cv2.imwrite(str(last_path), last_frame):
      raise IOError(f"failed to save last evidence image: {last_path}")
    metadata.update(
      status="passed",
      result_level=(
        "suggested" if suggestion_count else
        "ready" if ready_count else
        "pipeline" if pipeline_count else
        "no_policy_output"
      ),
      frames=row_count,
      pipeline_decisions=pipeline_count,
      ready_decisions=ready_count,
      suggestions=suggestion_count,
      episode_resets=episode_resets,
      cadence_resets=cadence_resets,
      trainer_confirmed=trainer_confirmed,
      trainer_confirmation_id=trainer_confirmation_id,
      initialization_ms=init_ms,
      elapsed_seconds=time.perf_counter() - started,
      steps_jsonl=steps_path,
      first_evidence=first_path if first_path.exists() else None,
      last_evidence=last_path if last_path.exists() else None,
      finished_at=datetime.now(timezone.utc).isoformat(),
    )
    summary_path.write_text(json.dumps(_jsonable(metadata), indent=2) + "\n")
    print(json.dumps(_jsonable(metadata), indent=2))
    return 0
  except BaseException as exc:
    if last_frame is not None:
      try:
        cv2.imwrite(str(last_path), last_frame)
      except BaseException:
        pass
    try:
      with steps_path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(_jsonable({
          "status": "failed_closed",
          "control": "none",
          "suggestion": None,
          "skip_reason": "fatal_exception",
          "error_type": type(exc).__name__,
          "error": str(exc),
        }), separators=(",", ":")) + "\n")
    except BaseException:
      pass
    metadata.update(
      status="failed_closed",
      result_level="failed_closed",
      frames=row_count,
      pipeline_decisions=pipeline_count,
      ready_decisions=ready_count,
      suggestions=suggestion_count,
      episode_resets=episode_resets,
      cadence_resets=cadence_resets,
      trainer_confirmed=trainer_confirmed,
      error_type=type(exc).__name__,
      error=str(exc),
      elapsed_seconds=time.perf_counter() - started,
      finished_at=datetime.now(timezone.utc).isoformat(),
    )
    summary_path.write_text(json.dumps(_jsonable(metadata), indent=2) + "\n")
    raise
  finally:
    if source is not None:
      source.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
  # Shut the gates before argparse, third-party imports, or any target checkout
  # import can run.  run() checks the same invariant again for defense in depth.
  enforce_shadow_environment()
  args = parse_args(argv)
  return run(args)


if __name__ == "__main__":
  raise SystemExit(main())
