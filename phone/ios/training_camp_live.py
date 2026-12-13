#!/usr/bin/env python3
"""One-entry, fail-closed KataCR Training Camp resident controller.

The program has two deliberately separate phases:

* a tiny verified navigation state machine can only move from the reviewed
  ladder home screen to its menu, from that menu to Training Camp, and from
  the reviewed Training Camp confirmation modal into the match;
* after two consecutive startup-only ``Trainer`` OCR confirmations, a
  resident MJPEG -> perception -> policy loop uses lightweight continuity
  gates and sends exactly the two taps required by one KataCR action.

There is no launch, activate, Home, drag, arbitrary-coordinate, purchase, or
ladder-Battle interface.  Unknown screens and stale/ambiguous perception fail
closed.  ``--live`` is required before any input can be emitted; without it
the command only loads/prewarms the models and reports the current navigation
state.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import sys
import time
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np
import requests


IOS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = IOS_DIR.parent
TEST_OUT = IOS_DIR / "test_out"
DEFAULT_SOURCE_ROOT = Path("/Users/leyanwang/tools/KataCR")
DEFAULT_CHECKPOINT_ROOT = Path("~/tools/KataCR-mac-checkpoints").expanduser()
DEFAULT_PADDLEOCR_ROOT = Path("~/tools/KataCR-paddleocr/paddleocr").expanduser()
DEFAULT_POLICY_RELATIVE = Path(
  "Policy/StARformer_3L_v0.8_golem_ai_cnn_blocks__nbc128__ep30__step50__0__20240512_181646/ckpt"
)
# Re-baselined 2026-11-07 from a live WDA screenshot after the season UI
# change (menu button position unchanged); the 2026-10-09 proof no longer
# matches the current home screen.
# 2026-12-07 (approved by the user): the winter theme changed the Battle button and the Battle tab icon, so the home
# reference is today's screenshot; the three crops are unchanged.  Previous reference: nav_proofs_20261107/home_20261107.png
DEFAULT_HOME_PROOF = TEST_OUT / "nav_proofs_20261207/home_winter_20261207.png"
DEFAULT_MENU_PROOF = TEST_OUT / "ladder_menu_20261009_2023/after.png"
DEFAULT_MODAL_PROOF = TEST_OUT / "open_training_camp_20261009_2024/after.png"
DEFAULT_WARMUP_IMAGE = TEST_OUT / "training_camp_shadow_live2_20261009_2017/first_frame.png"
DEFAULT_RESULT_PROOF = TEST_OUT / "training_current_20261009_2020.png"

CLASH_ROYALE = "com.supercell.scroll"
MODAL_RECEIPT_SCHEMA = "katacr.training_camp_modal_tap/v1"
EPISODE_EVENT_SCHEMA = "katacr.trainer_confirmation/v1"
SUGGESTION_EVENT_SCHEMA = "katacr.live_suggestion/v1"
SUMMARY_SCHEMA = "katacr.training_camp_live/v1"

HOME_TO_MENU = (0.91, 0.145)
MENU_TO_TRAINING = (0.60, 0.333)
MODAL_TO_MATCH = (879.0 / 1290.0, 1642.0 / 2796.0)
# Author OCR maps "time left m:ss" to 180 - t and "overtime m:ss" to 300 - t,
# so a full match including two minutes of overtime spans 0..300 elapsed
# seconds.  Raised from 165 on 2026-11-07 (user decision) so a match that
# goes past 2:45 runs to its result screen instead of failing closed.
MAX_TIMER = 300
# Legacy fixed step bound, kept only for reference by older one-shot tools.
MAX_TIMER_STEP = 12
# Resident-loop wall-clock budget cap: a 300 s match plus startup and
# confirmation pauses (raised from 240 s on 2026-11-07, user decision).
MAX_RUN_SECONDS = 360.0
# The battle timer must advance with the capture clock.  Integer OCR
# quantisation (< 1 s) plus MJPEG host-arrival jitter stay well inside 2 s
# (measured max 0.8 s across a full 2026-10-15 match).  Stale perception may
# skip many frames, so the allowed timer step scales with real elapsed time
# instead of a fixed 12 s that both rejected genuine long gaps and accepted
# +12 s OCR misreads inside one second.
MAX_TIMER_CLOCK_DRIFT_SECONDS = 2.0
MAX_FRAME_AGE_SECONDS = 1.0
# Capture window after the second tap in which two fast exact-rotation reads
# may confirm a play before the full-perception fallback is used.
FAST_CONFIRMATION_WINDOW_SECONDS = 4.0
MIN_LIVE_OWN_Y = 17
# Cards whose placement may target the opponent half without
# --allow-full-arena.  Per the user's game check (2026-11-07) Fireball can be
# cast across the river, while the current Log variant in this deck is limited
# to our own half, so it (and every troop/building) keeps the own-half rule.
ENEMY_HALF_TARGET_CARDS = frozenset({"fireball"})
# How the placement cell is read from the policy's x / y probabilities
# (policy_execution_rules.policy_position_decode).  "argmax" is upstream and
# the default; "window1_legal" (offline study 2026-11-08) and "card_prior_legal"
# (card-conditioned placement prior from top-ladder replays, 2026-11-09) are opt-in.
POSITION_DECODE_CHOICES = ("argmax", "window1_legal", "card_prior_legal")
# Opt-in second policy backend (2026-11-13): the event policy of CR re/event_policy (ios/event_policy_backend.py).
# "starformer" (default) is the unchanged upstream policy.  Both return the same suggestion dict, so every gate
# between a suggestion and a tap is shared.
POLICY_BACKEND_CHOICES = ("starformer", "event")
# Opt-in opponent-play detector of the event backend (2026-11-19).  "v2" (default) = OppPlayDetectorV2 on the tracked
# units, unchanged; "v3" = OppPlayDetectorV3 on the same input; "raw" = a detector of opp_raw_iface.RAW_DETECTORS fed
# with the post-NMS boxes of every frame (raw_box_tap.RawBoxTap, no extra inference).
EVENT_OPP_DETECTOR_CHOICES = ("v2", "v3", "raw")
DEFAULT_EVENT_POLICY_DIR = Path(__file__).resolve().parents[2] / "event_policy" / "frozen"
DEFAULT_EVENT_CARD_CKPT = DEFAULT_EVENT_POLICY_DIR / "pre_v3.pt"
DEFAULT_EVENT_TIMING_CKPT = DEFAULT_EVENT_POLICY_DIR / "t_pre_bin_kin_init.pt"
DEFAULT_EVENT_TAU = 0.1256
# Kept equal to unit_postprocess.LIVE_VARIANTS (checked by a unit test).
UNIT_POSTPROCESS_CHOICES = ("anchor", "deck", "anchor_deck")
# Kept equal to spell_targeting.CHOICES (checked by a unit test).  Opt-in:
# aim a Fireball / Log the policy chose at predicted enemy positions, or
# refuse it when the expected value is too low (2026-11-08, REPORT.md s.7).
SPELL_TARGETING_CHOICES = ("fireball", "log", "both")
# Kept equal to threat_release.MODES (checked by a unit test).  Opt-in: when an
# enemy troop is on our side, play the model's own defender now instead of
# waiting ("timing"), optionally at the model's own best cell near the threat
# ("lane").  2026-11-08, test_out/perception_20261108/reactivity/.
THREAT_RELEASE_CHOICES = ("timing", "lane")
# ``delay`` is a count of 5 fps training samples until the demonstrated next
# action, not a countdown for this (much slower) perception/policy loop.  Match
# upstream eval.py semantics: a prediction inside the bound is executable now;
# one outside it is discarded and inferred again from the next fresh state.
MAX_LIVE_PREDICTED_DELAY_STEPS = 2
# Upstream eval.py executes predictions with delay <= 8.  Offline on 28 held-out
# author episodes (test_out/cadence_curve_20261107) a 2.5 Hz history with the
# <= 8 bound misses 7% of immediate expert plays (dense 5 Hz: 1%), while the
# default <= 2 bound misses 69%.  Below ~1.7 Hz no bound behaves like dense.
AUTHOR_PREDICTED_DELAY_BOUND = 8
WDA_SETTINGS = {
  "waitForIdleTimeout": 0,
  "animationCoolOffTimeout": 0,
  "snapshotMaxDepth": 1,
  "mjpegServerFramerate": 30,
  "mjpegScalingFactor": 50,
  "mjpegServerScreenshotQuality": 60,
}


if str(IOS_DIR) not in sys.path:
  sys.path.insert(0, str(IOS_DIR))
import training_camp_one_action as one_action  # noqa: E402
import training_camp_shadow as shadow  # noqa: E402


class LiveGateRejected(RuntimeError):
  """A navigation, episode, perception, or action safety gate rejected."""


def _finite_timer(value: Any) -> Optional[int]:
  """Return an integral timer reading in the live window, else None."""
  try:
    timer = float(value)
  except (TypeError, ValueError, OverflowError):
    return None
  if not math.isfinite(timer) or timer != int(timer) or not 0 <= timer <= MAX_TIMER:
    return None
  return int(timer)


def _frame_captured_at(captured: Any) -> str:
  """Estimate the MJPEG frame's decode time in UTC from its monotonic age."""
  age = max(0.0, time.monotonic() - float(captured.captured_monotonic))
  return datetime.fromtimestamp(time.time() - age, timezone.utc).isoformat()


def _jsonable(value: Any) -> Any:
  if value is None or isinstance(value, (str, bool, int)):
    return value
  if isinstance(value, float):
    return value if math.isfinite(value) else None
  if isinstance(value, Path):
    return str(value)
  if isinstance(value, dict):
    return {str(key): _jsonable(item) for key, item in value.items()}
  if isinstance(value, (list, tuple, set)):
    return [_jsonable(item) for item in value]
  if hasattr(value, "item"):
    try:
      return _jsonable(value.item())
    except (TypeError, ValueError):
      pass
  if hasattr(value, "tolist"):
    return _jsonable(value.tolist())
  return str(value)


def _sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _atomic_json(path: Path, payload: Dict[str, Any]) -> None:
  temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
  temporary.write_text(
    json.dumps(_jsonable(payload), ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
  )
  os.replace(temporary, path)


def _save_image(path: Path, image: Any) -> None:
  if not cv2.imwrite(str(path), image):
    raise LiveGateRejected(f"could not save evidence image: {path}")


def _score_crop(current: Any, proof: Any, box: Tuple[float, float, float, float]) -> float:
  if current is None or proof is None or current.shape != proof.shape:
    return -1.0
  x0, x1, y0, y1 = box
  height, width = proof.shape[:2]
  expected = proof[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)]
  observed = current[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)]
  if expected.size == 0 or observed.size == 0:
    return -1.0
  expected = cv2.cvtColor(expected, cv2.COLOR_BGR2GRAY)
  observed = cv2.cvtColor(observed, cv2.COLOR_BGR2GRAY)
  score = float(cv2.matchTemplate(observed, expected, cv2.TM_CCOEFF_NORMED)[0, 0])
  return score if math.isfinite(score) else -1.0


def _score_crop_lower_band(current: Any, proof: Any, box: Tuple[float, float, float, float], down: float) -> float:
  """``_score_crop`` for a proof crop that may sit up to ``down`` (fraction of the screen height) LOWER in the
  current frame: same columns, same size, same similarity measure, best score inside that band."""
  if current is None or proof is None or current.shape != proof.shape or not 0.0 <= down <= 0.03:
    return -1.0
  x0, x1, y0, y1 = box
  height, width = proof.shape[:2]
  expected = proof[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)]
  observed = current[int(y0 * height):int((y1 + down) * height), int(x0 * width):int(x1 * width)]
  if expected.size == 0 or observed.shape[0] < expected.shape[0] or observed.shape[1] != expected.shape[1]:
    return -1.0
  expected = cv2.cvtColor(expected, cv2.COLOR_BGR2GRAY)
  observed = cv2.cvtColor(observed, cv2.COLOR_BGR2GRAY)
  score = float(cv2.matchTemplate(observed, expected, cv2.TM_CCOEFF_NORMED).max())
  return score if math.isfinite(score) else -1.0


# The "Battle" label is centred in its button: with an event bar under it (reference proof, 2026-11-07) it sits
# 1.3 % of the screen height higher than without one (2026-11-13, event over; user approved this band).
HOME_BATTLE_LABEL_MAX_DOWN = 0.02


class NavState(str, Enum):
  HOME = "ladder_home"
  MENU = "ladder_menu"
  MODAL = "training_camp_confirmation"
  UNKNOWN = "unknown"


@dataclass(frozen=True)
class NavigationMatch:
  state: NavState
  scores: Dict[str, float]


class NavigationClassifier:
  """Classify only the three reviewed Training Camp navigation screens."""

  def __init__(self, home_proof: Path, menu_proof: Path, modal_proof: Path):
    self.paths = {
      NavState.HOME: home_proof.expanduser().resolve(),
      NavState.MENU: menu_proof.expanduser().resolve(),
      NavState.MODAL: modal_proof.expanduser().resolve(),
    }
    self.proofs = {}
    for state, path in self.paths.items():
      image = cv2.imread(str(path), cv2.IMREAD_COLOR)
      if image is None:
        raise FileNotFoundError(f"missing {state.value} proof: {path}")
      self.proofs[state] = image

  @property
  def modal_proof_path(self) -> Path:
    return self.paths[NavState.MODAL]

  def classify(self, frame: Any) -> NavigationMatch:
    modal = {
      "training_text": _score_crop(frame, self.proofs[NavState.MODAL], (.10, .90, .43, .56)),
      "ok_button": _score_crop(frame, self.proofs[NavState.MODAL], (.54, .82, .55, .64)),
      "modal": _score_crop(frame, self.proofs[NavState.MODAL], (.05, .95, .36, .66)),
    }
    if min(modal.values()) >= .985:
      return NavigationMatch(NavState.MODAL, modal)
    menu = {
      "training_row": _score_crop(frame, self.proofs[NavState.MENU], (.38, .81, .29, .37)),
      # Keep this proof inside the fixed upper white panel.  Its outside
      # background animates, and the bottom Supercell ID button changes with
      # login status; neither describes the Training Camp navigation target.
      "menu_panel": _score_crop(frame, self.proofs[NavState.MENU], (.40, .80, .10, .63)),
    }
    if min(menu.values()) >= .98:
      return NavigationMatch(NavState.MENU, menu)
    home = {
      # Start below the gem counter: its digits reach y~.10 and change with
      # every gem spent or earned (2026-11-07: 0.901 with the old .09 top).
      "menu_button": _score_crop(frame, self.proofs[NavState.HOME], (.84, .98, .105, .20)),
      # The chest track immediately above the button animates and changes
      # after every battle.  Since the 2026-11 season the Battle button itself
      # carries an animated event bar and hourly countdown (whole-button
      # score 0.936-0.989 between consecutive frames), so match only its
      # fixed "Battle" label (1.000 over 12 frames) plus the selected Battle
      # tab.  None of 395 saved non-home screens passes all three crops.
      # 2026-11-13: when the event ends the bar disappears and the label moves down by 0.013 of the height
      # (label-only score 0.9965 there).  The same label, same columns, is accepted inside that narrow band;
      # the threshold and the other two crops are unchanged.
      "battle_button": _score_crop_lower_band(frame, self.proofs[NavState.HOME], (.45, .66, .765, .805),
                                              HOME_BATTLE_LABEL_MAX_DOWN),
      "battle_tab": _score_crop(frame, self.proofs[NavState.HOME], (.34, .66, .91, .99)),
    }
    # 2026-12-07: threshold lowered from .97 to .95 at the user's request (home crops only; the menu gate stays .98).
    if min(home.values()) >= .95:
      return NavigationMatch(NavState.HOME, home)
    return NavigationMatch(
      NavState.UNKNOWN,
      {
        "best_modal": max(modal.values()),
        "best_menu": max(menu.values()),
        "best_home": max(home.values()),
        **{
          f"{group}.{name}": score
          for group, crops in (("modal", modal), ("menu", menu), ("home", home))
          for name, score in crops.items()
        },
      },
    )


class RestrictedWDAClient:
  """Minimal WDA client with no launch/activate/Home surface.

  Input is ``tap_points`` and, only for the opt-in ``--merged-play-gesture``,
  ``perform_actions``: one validated W3C touch gesture (two touches or one
  card-to-cell drag) per request."""

  def __init__(self, url: str = "http://127.0.0.1:8100", timeout: float = 30.0):
    if url.rstrip("/") not in {"http://127.0.0.1:8100", "http://localhost:8100"}:
      raise ValueError("WDA control URL is restricted to localhost:8100")
    self.url = url.rstrip("/")
    self.timeout = timeout
    self.http = requests.Session()
    self.sid: Optional[str] = None
    self._screen: Optional[Dict[str, Any]] = None

  def _request(self, method: str, path: str, payload: Any = None, timeout: Optional[float] = None):
    response = self.http.request(
      method, self.url + path, json=payload, timeout=timeout or self.timeout
    )
    try:
      body = response.json()
    except ValueError as exc:
      raise LiveGateRejected(f"WDA {method} {path} returned non-JSON") from exc
    value = body.get("value")
    if response.status_code >= 400 or (isinstance(value, dict) and "error" in value):
      raise LiveGateRejected(f"WDA {method} {path} failed: {value}")
    return value

  def status(self) -> Any:
    return self._request("GET", "/status", timeout=5)

  def session(self) -> str:
    # No bundle id: attach without launching or activating any app.
    response = self.http.post(
      self.url + "/session",
      json={"capabilities": {"alwaysMatch": {"shouldTerminateApp": False}}},
      timeout=120,
    )
    body = response.json()
    self.sid = body.get("sessionId") or (body.get("value") or {}).get("sessionId")
    if not self.sid:
      raise LiveGateRejected(f"WDA session failed: {body}")
    self._request(
      "POST", f"/session/{self.sid}/appium/settings",
      {"settings": dict(WDA_SETTINGS)},
    )
    return self.sid

  def active_app(self) -> Dict[str, Any]:
    return self._request("GET", "/wda/activeAppInfo")

  def screenshot(self) -> Any:
    encoded = self._request("GET", "/screenshot", timeout=30)
    image = cv2.imdecode(
      np.frombuffer(base64.b64decode(encoded), np.uint8), cv2.IMREAD_COLOR
    )
    if image is None:
      raise LiveGateRejected("WDA screenshot decode failed")
    return image

  def size_points(self) -> Tuple[float, float]:
    if self._screen is None:
      self._screen = self._request("GET", "/wda/screen")
    size = self._screen["screenSize"]
    return float(size["width"]), float(size["height"])

  def tap_points(self, x: float, y: float) -> Any:
    if self.sid is None:
      raise LiveGateRejected("WDA session is not open")
    return self._request(
      "POST", f"/session/{self.sid}/wda/tap", {"x": float(x), "y": float(y)}
    )

  def perform_actions(self, actions: Any, limits: Dict[str, Any]) -> Any:
    """Opt-in --merged-play-gesture only: one W3C pointer-actions request.

    Built-in limits (four hand-slot boxes, own-half rows ``MIN_LIVE_OWN_Y``..31,
    the minimum gap) come from the module constants; ``limits``
    (``pending_play_live.gesture_limits``) may only narrow them.
    ``validate_gesture_actions`` refuses any other gesture (touch only, card
    press in the slot, placement in the arena, no overlap, minimum gap, <= 2 s)."""
    if self.sid is None:
      raise LiveGateRejected("WDA session is not open")
    from pending_play_live import builtin_gesture_limits, limits_within, validate_gesture_actions
    width, height = self.size_points()
    try:
      # built-in limits (hand slots, own-half rows from the module constants); caller limits may only narrow them
      limits_within(limits, builtin_gesture_limits(one_action, width, height, MIN_LIVE_OWN_Y))
      validate_gesture_actions(actions, width, height, limits)
    except ValueError as exc:
      raise LiveGateRejected(f"refused gesture payload: {exc}") from exc
    return self._request("POST", f"/session/{self.sid}/actions", {"actions": actions})

  def delete_session(self) -> None:
    if self.sid is None:
      return
    sid, self.sid = self.sid, None
    try:
      self._request("DELETE", f"/session/{sid}")
    finally:
      self.http.close()


def _assert_clash_foreground(client: Any, label: str) -> Dict[str, Any]:
  active = client.active_app()
  if active.get("bundleId") != CLASH_ROYALE:
    raise LiveGateRejected(f"{label}: Clash Royale is not foreground: {active}")
  return active


def _tap_relative(client: Any, relative: Tuple[float, float]) -> Tuple[float, float]:
  width, height = client.size_points()
  point = (relative[0] * (width - 1), relative[1] * (height - 1))
  client.tap_points(*point)
  return point


class NavigationController:
  """The complete and intentionally tiny allowed navigation graph."""

  ALLOWED = {
    NavState.HOME: (NavState.MENU, HOME_TO_MENU),
    NavState.MENU: (NavState.MODAL, MENU_TO_TRAINING),
  }

  def __init__(
    self,
    client: Any,
    classifier: NavigationClassifier,
    output_dir: Path,
    *,
    sleep: Callable[[float], None] = time.sleep,
  ):
    self.client = client
    self.classifier = classifier
    self.output_dir = output_dir
    self.sleep = sleep
    self.events = []

  def reach_modal(self, *, allow_input: bool) -> Tuple[Any, NavigationMatch]:
    self.output_dir.mkdir(parents=True, exist_ok=True)
    for step in range(3):
      _assert_clash_foreground(self.client, f"navigation_{step}")
      frame = self.client.screenshot()
      match = self.classifier.classify(frame)
      path = self.output_dir / f"navigation_{step:02d}_{match.state.value}.png"
      _save_image(path, frame)
      event = {
        "step": step,
        "state": match.state.value,
        "scores": match.scores,
        "evidence": path.name,
        "input_sent": False,
      }
      self.events.append(event)
      if match.state is NavState.MODAL:
        return frame, match
      if match.state not in self.ALLOWED:
        raise LiveGateRejected(f"unrecognized navigation screen: {match.scores}")
      target, coordinate = self.ALLOWED[match.state]
      if not allow_input:
        event["would_transition_to"] = target.value
        raise LiveGateRejected(
          f"dry-run reached {match.state.value}; --live is required for the fixed transition"
        )
      point = _tap_relative(self.client, coordinate)
      event.update(input_sent=True, fixed_target=target.value, tap_points=list(point))
      self.sleep(1.0)
    raise LiveGateRejected("navigation did not reach the Training Camp modal in two transitions")

  def enter_match(
    self,
    modal_frame: Any,
    modal_match: NavigationMatch,
    receipt_dir: Path,
    *,
    allow_input: bool,
  ) -> Path:
    """Reverify and click only the reviewed modal OK, then write a v1 receipt."""
    if not allow_input:
      raise LiveGateRejected("dry-run never clicks the Training Camp confirmation")
    _assert_clash_foreground(self.client, "before_training_ok")
    current = self.client.screenshot()
    current_match = self.classifier.classify(current)
    if current_match.state is not NavState.MODAL:
      raise LiveGateRejected("Training Camp confirmation changed after model prewarm")
    if min(current_match.scores.values()) < .985:
      raise LiveGateRejected(f"Training Camp modal proof weakened: {current_match.scores}")
    if current.shape != modal_frame.shape:
      raise LiveGateRejected("Training Camp modal shape changed during prewarm")

    receipt_dir.mkdir(parents=True, exist_ok=False)
    before_path = receipt_dir / "before.png"
    after_path = receipt_dir / "after.png"
    proof_path = receipt_dir / "proof.png"
    _save_image(before_path, current)
    shutil.copyfile(self.classifier.modal_proof_path, proof_path)
    active_before = _assert_clash_foreground(self.client, "training_ok_reverified")
    started = time.perf_counter()
    points = _tap_relative(self.client, MODAL_TO_MATCH)
    tap_ms = (time.perf_counter() - started) * 1000.0
    self.sleep(.75)
    after = self.client.screenshot()
    _save_image(after_path, after)
    active_after = _assert_clash_foreground(self.client, "after_training_ok")
    payload = {
      "schema": MODAL_RECEIPT_SCHEMA,
      "operation": "fixed_training_camp_ok_once",
      "ok": True,
      "tapped": True,
      "created_at": datetime.now(timezone.utc).isoformat(),
      "active_before": active_before,
      "active_after": active_after,
      "match_scores": current_match.scores,
      "tap_relative": list(MODAL_TO_MATCH),
      "tap_points": list(points),
      "tap_ms": tap_ms,
      "before_file": before_path.name,
      "after_file": after_path.name,
      "proof_file": proof_path.name,
      "before_sha256": _sha256_file(before_path),
      "after_sha256": _sha256_file(after_path),
      "proof_sha256": _sha256_file(proof_path),
    }
    receipt_path = receipt_dir / "receipt.json"
    _atomic_json(receipt_path, payload)
    return receipt_path


def _prepare_full_katacr(source_root: Path) -> None:
  """Ensure the complete source checkout wins over the local I/O adapter."""
  source_root = source_root.resolve()
  filtered = []
  for entry in sys.path:
    candidate = Path(entry or os.getcwd()).resolve()
    if candidate == source_root:
      continue
    if (candidate / "katacr/__init__.py").is_file() and candidate != source_root:
      continue
    filtered.append(entry)
  sys.path[:] = [str(source_root), *filtered]
  shadow._load_target_checkout(source_root)


@dataclass
class PerceptionTick:
  captured: Any
  info: Dict[str, Any]
  state: Dict[str, Any]
  observed_action: Dict[str, Any]
  reward: float
  detection_count: int
  perception_ms: float
  sar_ms: float
  raw_detections: Sequence[Dict[str, Any]] = ()
  policy_units: Sequence[Dict[str, Any]] = ()
  policy_unit_filter: Optional[Dict[str, Any]] = None
  # "ocr" when the timer was read from this frame's pixels; "clock_predicted"
  # when --timer-ocr-schedule implied it exactly from the capture clock.  Only
  # OCR readings are compared by the continuity guard.
  timer_source: str = "ocr"


def _perception_telemetry(runtime: Any) -> Dict[str, Any]:
  stages = getattr(runtime, "last_stage_ms", None)
  try:
    load = os.getloadavg()[0]
  except (AttributeError, OSError):
    load = None
  return {"perception_stages_ms": dict(stages) if isinstance(stages, dict) else None,
          "host_load_1m": load}


def _guard_timer(info: Any, timer_source: str) -> Optional[int]:
  if timer_source != "ocr" or not isinstance(info, dict):
    return None
  return _finite_timer(info.get("time"))


def _arena_perception_summary(
  info: Dict[str, Any], state: Dict[str, Any]
) -> Tuple[Sequence[Dict[str, Any]], Sequence[Dict[str, Any]]]:
  """Serialize the raw detections and fused units that reach the policy.

  KataCR does not infer an explicit opponent ``played_card`` event.  It feeds
  the policy StateBuilder units with ``bel`` (0=our side, 1=opponent) and grid
  positions.  Logging both layers prevents a rising box count from being
  mistaken for proof that a particular opposing card was understood.
  """
  from katacr.constants.label_list import idx2unit

  towers = {
    "king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower",
  }
  raw = []
  boxes = np.asarray(info["arena"].get_data())
  if boxes.ndim == 2:
    for box in boxes:
      if len(box) not in (7, 8):
        continue
      try:
        has_track = len(box) == 8
        track_id = int(box[4]) if has_track else None
        confidence = float(box[-3])
        class_id = int(box[-2])
        belong = int(box[-1])
        bbox = [float(value) for value in box[:4]]
      except (TypeError, ValueError, OverflowError):
        continue
      if (belong not in (0, 1) or not math.isfinite(confidence) or
          not all(map(math.isfinite, bbox))):
        continue
      name = str(idx2unit.get(class_id, f"unknown-{class_id}"))
      raw.append({
        "name": name,
        "class_id": class_id,
        "bel": belong,
        "side": "opponent" if belong == 1 else "player",
        "track_id": track_id,
        "confidence": confidence,
        "bbox_arena_px": bbox,
        "is_tower": name in towers,
      })

  fused = []
  for unit in state.get("unit_infos", ()):
    try:
      class_id = int(unit["cls"])
      belong = int(unit["bel"])
      xy = [float(value) for value in unit["xy"]]
    except (KeyError, TypeError, ValueError, OverflowError):
      continue
    if belong not in (0, 1) or len(xy) != 2 or not all(map(math.isfinite, xy)):
      continue
    name = str(idx2unit.get(class_id, f"unknown-{class_id}"))
    fused.append({
      "name": name,
      "class_id": class_id,
      "bel": belong,
      "side": "opponent" if belong == 1 else "player",
      "xy_cell": xy,
      "is_tower": name in towers,
    })
  return raw, fused


class LiveModelRuntime(AbstractContextManager):
  """Preloaded MPS perception and policy runtime with exact action history."""

  def __init__(
    self,
    *,
    source_root: Path,
    checkpoint_root: Path,
    paddleocr_root: Path,
    policy_dir: Path,
    policy_epoch: int,
    rtg: float,
    torch_device: str,
    decision_stride: int,
    policy_prefix_buckets: bool = False,
    fast_hand_confirmation: bool = False,
    policy_frame_cache: bool = False,
    timer_ocr_schedule: bool = False,
    hand_art_veto: bool = False,
    next_card_deduction: bool = False,
    unit_postprocess: Optional[str] = None,
    spell_targeting: Optional[str] = None,
    threat_release: Optional[str] = None,
    policy_backend: str = "starformer",
    event_policy: Optional[Dict[str, Any]] = None,
    event_arena_looks: bool = False,
  ):
    self.event_arena_looks = bool(event_arena_looks) and policy_backend == "event"
    if policy_backend not in POLICY_BACKEND_CHOICES:
      raise ValueError(f"unknown policy backend {policy_backend!r}")
    self.policy_backend = policy_backend
    self.event_policy = dict(event_policy or {})
    if self.event_arena_looks and self.event_policy.get("opp_detector", "v2") == "raw":
      raise ValueError("--event-arena-looks was not validated together with --event-opp-detector raw")
    self.hand_art_veto = hand_art_veto is True
    self.next_card_deduction = next_card_deduction is True
    self.unit_postprocess = unit_postprocess
    if spell_targeting is not None and spell_targeting not in SPELL_TARGETING_CHOICES:
      raise ValueError(f"unknown spell targeting {spell_targeting!r}")
    self.spell_targeting = spell_targeting
    if threat_release is not None and threat_release not in THREAT_RELEASE_CHOICES:
      raise ValueError(f"unknown threat release {threat_release!r}")
    self.threat_release = threat_release
    self.timer_ocr_schedule = timer_ocr_schedule is True
    self.timer_schedule = None
    self._timer_capture: Optional[float] = None
    self.last_timer_source = "ocr"
    self.timer_schedule_stats = {"ocr": 0, "clock_predicted": 0}
    self.source_root = source_root
    self.checkpoint_root = checkpoint_root
    self.paddleocr_root = paddleocr_root
    self.policy_dir = policy_dir
    self.policy_epoch = policy_epoch
    self.rtg = rtg
    self.torch_device = torch_device
    self.decision_stride = decision_stride
    self.policy_prefix_buckets = bool(policy_prefix_buckets)
    self.fast_hand_confirmation = bool(fast_hand_confirmation)
    self.policy_frame_cache = bool(policy_frame_cache)
    self.cycle_episode_id = "uninitialized"
    self.cycle_episode_counter = 0
    self.patches = None
    self.sar = None
    self.policy = None
    self.aligner = None
    self.runtime_info = {}
    self.last_perception_diagnostics = {}
    self.last_perception_info = None

  def __enter__(self):
    _prepare_full_katacr(self.source_root)
    self.patches = shadow.KataCRRuntimePatches(
      self.checkpoint_root, self.paddleocr_root
    )
    self.patches.__enter__()
    try:
      from katacr.policy.perceptron.sar_builder import SARBuilder
      self.sar = SARBuilder(verbose=True)
      self.runtime_info = shadow.configure_sar_runtime(self.sar, self.torch_device)
      # In a resident controller every action sent to the phone is already
      # known exactly and is written into ObservedActionAligner immediately.
      # Re-discovering that same action from transient elixir/name overlays
      # adds two PaddleOCR passes (often >1 s) and can duplicate its history.
      # Keep ActionBuilder's hand/elixir bookkeeping, but disable only its
      # visual action discovery and the associated deploy-label OCR.  Opponent
      # units still come from both YOLO models on every frame.
      self.sar.action_builder._find_action = lambda: None

      def skip_known_deploy_text(_deploy_cards):
        self.sar.state_builder.text_info = np.empty((0, 3), np.int32)

      self.sar.state_builder._find_text_info = skip_known_deploy_text
      self.runtime_info.update({
        "known_action_feedback": True,
        "visual_own_action_rediscovery": False,
        "deploy_label_ocr": False,
      })
      if getattr(self, "policy_backend", "starformer") == "event":
        # Opt-in: plays of both sides instead of frames.  Same suggestion contract, no device access.
        from katacr.constants.label_list import unit_list as _unit_list
        from event_policy_backend import EventPolicyBackend
        cfg = self.event_policy
        self.policy = EventPolicyBackend.load(
          cfg["card_ckpt"], cfg["timing_ckpt"], cfg["tau"], unit_list=list(_unit_list), device="cpu",
          min_own_y=MIN_LIVE_OWN_Y, enemy_half_cards=ENEMY_HALF_TARGET_CARDS,
          allow_full_arena=bool(cfg.get("allow_full_arena", False)),
          use_opp_detector=cfg.get("opp_plays", "detector") != "none",
          presence_fallback=cfg.get("opp_plays", "detector") == "detector+presence",
          threat_shield=bool(cfg.get("threat_shield", False)),
          opp_detector_version=cfg.get("opp_detector", "v2"), raw_detector=cfg.get("opp_raw_impl"))
      else:
        self.policy = shadow.PolicyRuntime(
          self.policy_dir, self.policy_epoch, self.rtg,
          prefix_buckets=self.policy_prefix_buckets,
          frame_cache=self.policy_frame_cache,
        )
      self.runtime_info["policy_backend"] = getattr(self, "policy_backend", "starformer")
      self.runtime_info.update({
        "policy_prefix_buckets_enabled": self.policy_prefix_buckets,
        "fast_hand_confirmation_enabled": self.fast_hand_confirmation,
        "policy_frame_cache_enabled": self.policy_frame_cache,
        "verified_deck_cycle_enabled": True,
        "policy_unit_bounds_filter_enabled": True,
      })
      self.aligner = shadow.ObservedActionAligner(
        self.decision_stride, shadow.MAX_ACTION_OFFSET_FRAMES
      )
      self.runtime_info["timer_ocr_schedule_enabled"] = self.timer_ocr_schedule
      if self.timer_ocr_schedule:
        self._install_timer_schedule()
      # Opt-in perception changes (perception_20261108); defaults unchanged.
      if getattr(self, "hand_art_veto", False):
        self.sar.known_deck_card_corrector.art_contradiction_veto = shadow.HAND_ART_CONTRADICTION_VETO
      self.runtime_info["hand_art_contradiction_veto"] = (
        shadow.HAND_ART_CONTRADICTION_VETO if getattr(self, "hand_art_veto", False) else None)
      # Opt-in: fill an unknown Next from the verified deck cycle (2026-11-09).
      self.sar.known_deck_card_corrector.next_card_deduction = getattr(self, "next_card_deduction", False)
      self.runtime_info["next_card_deduction"] = getattr(self, "next_card_deduction", False)
      if getattr(self, "next_card_deduction", False):
        from next_thumbnail import DEFAULT_EXEMPLARS, NextThumbnailMatcher
        matcher = NextThumbnailMatcher.load(DEFAULT_EXEMPLARS)
        if not matcher.min_gap or matcher.min_gap <= 0:
          raise RuntimeError("Next-thumbnail exemplars lack a positive min_gap")
        self.sar.known_deck_card_corrector.next_matcher = matcher
        self.sar.known_deck_card_corrector.next_template_min_gap = matcher.min_gap
        self.runtime_info["next_thumbnail_exemplars"] = {
          "path": str(DEFAULT_EXEMPLARS), "count": int(len(matcher.labels)), "min_gap": matcher.min_gap}
      self.unit_pp = None
      if getattr(self, "unit_postprocess", None):
        from unit_postprocess import LiveUnitPostprocess
        self.unit_pp = LiveUnitPostprocess(self.sar, self.unit_postprocess)
        self.runtime_info["unit_postprocess"] = self.unit_pp.describe()
      else:
        self.runtime_info["unit_postprocess"] = None
      self.spell_rule = None
      if getattr(self, "spell_targeting", None):
        from katacr.constants.label_list import idx2unit as _idx2unit
        from spell_targeting import LiveSpellTargeting
        self.spell_rule = LiveSpellTargeting(self.spell_targeting, idx2unit=_idx2unit)
        self.runtime_info["spell_targeting"] = self.spell_rule.describe()
      else:
        self.runtime_info["spell_targeting"] = None
      self.threat_rule = None
      if getattr(self, "threat_release", None):
        from katacr.constants.label_list import idx2unit as _idx2unit
        from threat_release import ThreatRelease
        self.threat_rule = ThreatRelease(self.threat_release, idx2unit=_idx2unit)
        self.runtime_info["threat_release"] = self.threat_rule.describe()
      else:
        self.runtime_info["threat_release"] = None
      self._install_stage_timers()
      self.raw_tap = None
      if getattr(self.policy, "raw_opp_detector_factory", None) is not None:
        # opt-in --event-opp-detector raw only: copy the post-NMS boxes of every infer (no extra inference) and
        # hand them to the backend's raw detector after each perceived frame
        from raw_box_tap import RawBoxTap
        self.raw_tap = RawBoxTap(self.sar.visual_fusion.yolo)
        self.process = self._process_with_raw_tap
        self.runtime_info["raw_opp_detector"] = self.policy.raw_detector_name
    except BaseException:
      self.patches.__exit__(*sys.exc_info())
      raise
    return self

  def __exit__(self, exc_type, exc_value, traceback):
    if getattr(self, "raw_tap", None) is not None:      # opt-in raw mode only
      self.raw_tap.uninstall()
    if self.patches is not None:
      self.patches.__exit__(exc_type, exc_value, traceback)
    return False

  def _install_timer_schedule(self) -> None:
    """Wrap only the per-frame timer OCR inside ``process``.

    Outside ``process`` (fast-hand verification reads) the original OCR runs.
    The author's builders already hold the last finite timer when OCR fails;
    a clock-predicted value is used only when it is unambiguous.
    """
    from timer_schedule import TimerSchedule
    self.timer_schedule = TimerSchedule()
    ocr = self.sar.visual_fusion.ocr
    original = ocr.process_part1

    def scheduled_part1(img_time, pil=False, show=False):
      capture = self._timer_capture
      if capture is None:
        return original(img_time, pil=pil, show=show)
      predicted = self.timer_schedule.predict(capture)
      if predicted is not None:
        self.last_timer_source = "clock_predicted"
        self.timer_schedule_stats["clock_predicted"] += 1
        return predicted
      value = original(img_time, pil=pil, show=show)
      self.last_timer_source = "ocr"
      self.timer_schedule_stats["ocr"] += 1
      timer = _finite_timer(value)
      if timer is not None:
        self.timer_schedule.observe(capture, timer)
      return value

    ocr.process_part1 = scheduled_part1

  def _install_stage_timers(self) -> None:
    """Measure-only wrappers: per-stage wall time of the last perceived frame.

    Live perception was ~2.4x slower than the same code on the same recorded
    frames offline; these timings (logged per frame) locate where."""
    self.last_stage_ms: Dict[str, float] = {}
    vf = self.sar.visual_fusion
    for owner, name, label in (
      (vf.ocr, "process_part1", "timer_ocr"),
      (vf.yolo, "infer", "yolo"),
      (vf.classifier, "process_part3", "cards"),
      (vf.ocr, "process_part3_elixir", "elixir"),
    ):
      original = getattr(owner, name)

      def timed(*args, _original=original, _label=label, **kwargs):
        started = time.perf_counter()
        try:
          return _original(*args, **kwargs)
        finally:
          self.last_stage_ms[_label] = (time.perf_counter() - started) * 1000.0
      setattr(owner, name, timed)

  def reset_episode(self, episode_id: Optional[str] = None) -> None:
    # getattr: tests and tools may build a runtime without __init__.
    if getattr(self, "timer_schedule", None) is not None:
      self.timer_schedule.reset()
    self.sar.reset()
    self.sar.known_deck_card_corrector.set_expected_hand(None)
    self.cycle_episode_counter += 1
    self.cycle_episode_id = episode_id or f"runtime-episode-{self.cycle_episode_counter}"
    self.sar.known_deck_card_corrector.reset_verified_cycle(self.cycle_episode_id)
    self.policy.reset_episode()
    self.aligner.reset()
    if getattr(self, "spell_rule", None) is not None:
      self.spell_rule.reset()
    if getattr(self, "threat_rule", None) is not None:
      self.threat_rule.reset()

  def set_expected_hand(self, cards: Sequence[str]) -> None:
    self.sar.known_deck_card_corrector.set_expected_hand(cards)

  def note_own_play(self, card: str, xy: Sequence[int], placed_monotonic: float) -> None:
    """Opt-in unit post-processing only: our confirmed play anchors the
    new tracks of that card near its cell as ours.  No-op by default."""
    unit_pp = getattr(self, "unit_pp", None)
    if unit_pp is not None:
      unit_pp.note_own_play(card, xy, placed_monotonic)
    threat_rule = getattr(self, "threat_rule", None)   # opt-in --threat-release only
    if threat_rule is not None:
      threat_rule.note_own_play(card, xy, placed_monotonic)
    backend_note = getattr(getattr(self, "policy", None), "note_own_play", None)
    if callable(backend_note):                         # opt-in --policy-backend event only
      backend_note(card, xy, placed_monotonic)

  def note_own_play_sent(self, card: str, xy: Sequence[int], gesture_end_monotonic: float) -> None:
    """Opt-in --event-opp-detector raw only (no-op otherwise): our tap was sent but is not confirmed yet; the raw
    opponent detector treats it as an own play from now on (EventPolicyBackend.note_sent_own_play)."""
    if getattr(self, "raw_tap", None) is None:
      return
    self.policy.note_sent_own_play(card, xy, gesture_end_monotonic)

  def observe_arena_only(self, captured: Any) -> Optional[Dict[str, Any]]:
    """Opt-in (--event-arena-looks, event backend only): run just the unit detector on a frame the loop would
    otherwise not look at (our own play is being verified) and hand the raw boxes to the backend's opponent-play
    feed.  Read only: no tracker of the policy state, no hand / timer bookkeeping, no input.  Any failure is
    swallowed and counted, so it can never change a verification outcome."""
    if not getattr(self, "event_arena_looks", False):
      return None
    observe = getattr(getattr(self, "policy", None), "observe_boxes", None)
    if not callable(observe):
      return None
    started = time.perf_counter()
    try:
      from katacr.build_dataset.utils.split_part import process_part
      from katacr.constants.label_list import unit_list as _unit_list
      arena_image, _ = process_part(captured.image, 2, verbose=True)
      boxes = self.sar.visual_fusion.yolo.infer(arena_image).get_data()
      if boxes.shape[-1] != 8:
        return None
      plays = observe(boxes, _unit_list, float(captured.captured_monotonic), own_cards=tuple(shadow.HOG_26_DECK))
    except Exception as exc:                            # never let an extra look break the play verification
      self.arena_look_errors = getattr(self, "arena_look_errors", 0) + 1
      return {"error": type(exc).__name__}
    return {"plays": int(plays), "ms": (time.perf_counter() - started) * 1000.0}

  def begin_verified_play(self, action_id: str, slot: int, pre_cards: Sequence[str]) -> Dict[str, Any]:
    return self.sar.known_deck_card_corrector.verified_cycle.begin_play(
      action_id, slot, pre_cards, episode_id=self.cycle_episode_id)

  def confirm_verified_play(self, result: Dict[str, Any], pre_cards: Sequence[str]) -> Dict[str, Any]:
    return self.sar.known_deck_card_corrector.verified_cycle.confirm_play(
      result["suggestion_id"], result["action"][0], pre_cards, result["verification"],
      episode_id=self.cycle_episode_id, taps_sent=result["taps_sent"],
      placement_confirmed=result["placement_confirmed"],
      card_consumed_confirmed=result["card_consumed_confirmed"])

  def fail_verified_play(self, action_id: str, reason: str) -> Dict[str, Any]:
    return self.sar.known_deck_card_corrector.verified_cycle.fail_play(action_id, reason)

  def read_fast_hand(self, image: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    # Verifier-only: no arena tracker/SAR update or policy-history append.
    from training_camp_fast_confirm import read_fast_hand
    corrector = self.sar.known_deck_card_corrector
    prior_context = corrector.cycle_frame_context
    corrector.cycle_frame_context = None
    try:
      return read_fast_hand(image, corrector=corrector, ocr=self.sar.visual_fusion.ocr)
    finally:
      corrector.cycle_frame_context = prior_context

  def _fast_sar(self) -> Tuple[Dict[str, Any], Dict[str, Any], float, float]:
    """Avoid synchronous tower-HP OCR in the latency-critical live loop.

    The deployed policy remains conditioned on the configured desired RTG;
    reward is explicitly zero rather than a fabricated OCR result.  Arena,
    opponent, cards, elixir, and observed actions still come from the full
    VisualFusion/StateBuilder/ActionBuilder path.
    """
    started = time.perf_counter()
    state = self.sar.state_builder.get_state(verbose=False)
    action = self.sar.action_builder.get_action(verbose=False)
    return state, action, 0.0, (time.perf_counter() - started) * 1000.0

  def process(self, captured: Any) -> Optional[PerceptionTick]:
    started = time.perf_counter()
    self.last_perception_info = None
    self.last_perception_diagnostics = {
      "readiness_reason": "perception_missing_tracker_ids",
      "card_correction": None,
    }
    self.sar.known_deck_card_corrector.set_cycle_frame_context(
      self.cycle_episode_id, int(captured.frame_id))
    self.last_timer_source = "ocr"
    if isinstance(getattr(self, "last_stage_ms", None), dict):
      self.last_stage_ms.clear()
    self._timer_capture = (
      float(captured.captured_monotonic)
      if getattr(self, "timer_schedule", None) is not None else None
    )
    if getattr(self, "unit_pp", None) is not None:
      self.unit_pp.set_now(float(captured.captured_monotonic))
    try:
      updated = self.sar.update(captured.image)
    finally:
      self._timer_capture = None
    perception_ms = (time.perf_counter() - started) * 1000.0
    if updated is None:
      return None
    info, _stages = updated
    self.last_perception_info = info
    detections = int(len(info["arena"].get_data()))
    ready, reason = shadow._frame_readiness(info, detections)
    self.last_perception_diagnostics = {
      "readiness_reason": reason,
      "card_correction": info.get("card_correction"),
    }
    correction = info.get("card_correction")
    if (isinstance(correction, dict) and
        correction.get("reason") == "verified_deck_cycle_invalid"):
      raise LiveGateRejected("verified deck cycle contradicted fresh card evidence; stopping")
    if not ready:
      return None
    state, observed, reward, sar_ms = self._fast_sar()
    if int(state["time"]) != int(info["time"]):
      raise LiveGateRejected("SAR state timer disagrees with VisualFusion timer")
    from katacr.constants.label_list import idx2unit
    from policy_unit_filter import filter_policy_units
    state, unit_filter = filter_policy_units(state, idx2unit=idx2unit)
    self.last_perception_diagnostics["policy_unit_filter"] = unit_filter
    if any(item["reason"] != "center_outside_arena"
           for item in unit_filter["preserved_towers_with_invalid_center"]):
      # Permanent towers may legitimately have finite edge centers, but no
      # malformed/non-finite coordinate can enter PositionFinder/build_feature.
      self.last_perception_diagnostics["readiness_reason"] = "invalid_tower_center"
      return None
    if getattr(self, "spell_rule", None) is not None:
      # opt-in --spell-targeting: track the policy's units (read only)
      self.spell_rule.observe(state["unit_infos"], float(captured.captured_monotonic))
    if getattr(self, "threat_rule", None) is not None:
      # opt-in --threat-release: enemy troops on our side per lane (read only)
      self.threat_rule.observe(state["unit_infos"], float(captured.captured_monotonic))
    observe_tick = getattr(getattr(self, "policy", None), "observe_tick", None)
    if callable(observe_tick):
      # opt-in --policy-backend event: match clock, hand, elixir and opponent plays (read only)
      observe_tick(info, state, float(captured.captured_monotonic))
    raw_detections, policy_units = _arena_perception_summary(info, state)
    return PerceptionTick(
      captured=captured,
      info=info,
      state=state,
      observed_action=observed,
      reward=reward,
      detection_count=detections,
      perception_ms=perception_ms,
      sar_ms=sar_ms,
      raw_detections=raw_detections,
      policy_units=policy_units,
      policy_unit_filter=unit_filter,
      timer_source=self.last_timer_source,
    )

  def _process_with_raw_tap(self, captured: Any) -> Optional[PerceptionTick]:
    """Opt-in --event-opp-detector raw: ``process`` unchanged, then this frame's post-NMS boxes (None when the
    frame never reached the detector) go to the backend's raw detector -- also on frames that are not ready, since
    the opponent keeps playing.  Read only: it adds opponent plays to the policy's record, nothing else."""
    self.raw_tap.take()                                  # never hand over boxes of an earlier, unrelated infer
    tick = type(self).process(self, captured)
    self.policy.observe_raw_frame(self.raw_tap.take(), float(captured.captured_monotonic))
    return tick

  def append_observation(self, tick: PerceptionTick) -> Dict[str, Any]:
    alignment = self.aligner.observe(tick.observed_action)
    for history_index, repaired in alignment.patches:
      self.policy.replace_action(history_index, repaired)
    self.policy.add_observation(tick.state, alignment.previous_action, tick.reward)
    return alignment

  def suggest(self) -> Any:
    return self.policy.suggest() if self.policy.history_steps >= 2 else None

  def append_and_suggest(self, tick: PerceptionTick) -> Tuple[Dict[str, Any], Any]:
    alignment = self.append_observation(tick)
    suggestion = self.suggest()
    return alignment, suggestion

  def prewarm(self, image: Any, attempts: int = 6) -> Dict[str, Any]:
    self.reset_episode()
    started = time.perf_counter()
    policy_warmed = False
    perception_ticks = 0
    for frame_id in range(1, attempts + 1):
      captured = type("WarmFrame", (), {
        "image": image.copy(),
        "frame_id": frame_id,
        "captured_monotonic": time.monotonic(),
        "capture_ms": 0.0,
      })()
      tick = self.process(captured)
      if tick is None:
        continue
      perception_ticks += 1
      _alignment, suggestion = self.append_and_suggest(tick)
      event_prewarm = getattr(self.policy, "event_prewarm", None)
      if suggestion is not None or (callable(event_prewarm) and event_prewarm()):
        # event backend: "wait" on the warm-up frame is a valid answer; its own forward pass proves it loaded
        policy_warmed = True
        break
    prefix_prewarm = None
    if policy_warmed and self.policy_prefix_buckets:
      prefix_prewarm = self.policy.prewarm_prefix_buckets()
    cache_prewarm = None
    if policy_warmed and self.policy_frame_cache:
      cache_prewarm = self.policy.prewarm_frame_cache()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    self.reset_episode()
    if perception_ticks == 0 or not policy_warmed:
      raise LiveGateRejected(
        "saved battle frame could not prewarm both perception and policy; modal was not clicked"
      )
    return {
      "perception_ticks": perception_ticks,
      "policy_jit_warmed": policy_warmed,
      "elapsed_ms": elapsed_ms,
      "policy_prefix_prewarm": prefix_prewarm,
      "policy_frame_cache_prewarm": cache_prewarm,
      **self.runtime_info,
    }


class ActualActionFeedback:
  """Adapter for keyword-style executor callbacks to the aligner's dict API."""

  def __init__(self, aligner: Any):
    self.aligner = aligner
    self.events = []

  def record_executed_action(self, *, card_id: int, xy: Sequence[int], offset: int = 0) -> int:
    event = {"card_id": card_id, "xy": list(xy), "offset": offset}
    index = self.aligner.record_executed_action(event)
    self.events.append({**event, "raw_history_index": index})
    return index


def recognize_trainer_startup(frame: Any, ocr: Any, min_confidence: float = .50):
  """Recognize Trainer in either the versus intro or normal battle banner.

  The upstream broad crop covers the animated intro.  Once the battle HUD has
  settled, the opponent name moves to a shallow top-left strip, so a failed
  broad-crop attempt gets exactly that fallback crop.  The caller still caps
  evidence to two consecutive source frames for the whole episode.
  """
  # ``shadow.recognize_trainer`` owns the audited crop order: intro broad,
  # then the settled battle's top-left banner only when needed.
  return shadow.recognize_trainer(frame, ocr, min_confidence=min_confidence)


def confirm_trainer_once(
  source: Any,
  runtime: LiveModelRuntime,
  output_dir: Path,
  *,
  max_attempts: int = 10,
  retry_delay: float = .20,
):
  """Find two consecutive Trainer frames during a bounded startup window.

  The versus banner animates onto the screen, so the first MJPEG frame after
  the modal tap can legitimately contain no name at all.  Scan only this
  short startup window and still require two consecutive positive frames;
  OCR is never repeated once the resident battle loop begins.
  """
  streak = []
  for attempt in range(1, max_attempts + 1):
    captured = source.read_fresh()
    evidence = recognize_trainer_startup(
      captured.image,
      runtime.sar.visual_fusion.ocr,
      min_confidence=one_action.MIN_TRAINER_CONFIDENCE,
    )
    frame_trainer_records = [
      item for item in evidence.get("texts", [])
      if "trainer" in re.sub(r"[^a-z]", "", str(item.get("text", "")).casefold())
      and float(item.get("confidence", 0.0)) >= one_action.MIN_TRAINER_CONFIDENCE
    ]
    record = {**evidence, "trainer_records": frame_trainer_records}
    _save_image(output_dir / f"trainer_ocr_attempt_{attempt:02d}.png", captured.image)
    if record.get("matched") and frame_trainer_records:
      streak.append((captured, record))
    else:
      streak.clear()
    if len(streak) == 2:
      for index, (matched_capture, _record) in enumerate(streak, 1):
        _save_image(output_dir / f"trainer_ocr_{index}.png", matched_capture.image)
      flattened = [
        entry for _capture, matched in streak for entry in matched["trainer_records"]
      ]
      return streak[-1][0], {
        "confirmation_frames": 2,
        # Shadow currently emits trainer_evidence_streak while the episode
        # producer consumes confirmation_frames.  Emit both names explicitly.
        "trainer_evidence_streak": 2,
        "startup_frames_scanned": attempt,
        "trainer_records": flattened,
      }
    if attempt < max_attempts and retry_delay:
      time.sleep(retry_delay)
  raise LiveGateRejected(
    f"Trainer was not recognized at >=0.70 confidence in two consecutive "
    f"startup frames within {max_attempts} attempts"
  )


class BattleContinuityGuard:
  """Cheap post-confirmation episode guard; it performs no Trainer OCR."""

  EXIT_BOX = (0.000, 0.185, 0.835, 0.950)
  RESULT_BOX = (0.25, 0.75, 0.69, 0.87)

  def __init__(
    self, baseline: Any, ratio: str, result_proof: Optional[Any], *,
    max_frame_age_seconds: float = MAX_FRAME_AGE_SECONDS,
  ):
    if (not math.isfinite(max_frame_age_seconds) or
        not .2 <= max_frame_age_seconds <= 2.0):
      raise ValueError("frame-age budget must be finite and in [0.2, 2.0] seconds")
    self.max_frame_age_seconds = float(max_frame_age_seconds)
    self.ratio = ratio
    self.baseline_exit = self._crop_gray(baseline, self.EXIT_BOX)
    self.result_proof = result_proof
    if self.result_proof is not None and self.result_proof.shape != baseline.shape:
      proof_ratio = shadow.supported_ratio(self.result_proof)
      if proof_ratio != ratio:
        raise LiveGateRejected("Training Camp result proof has a different screen ratio")
      height, width = baseline.shape[:2]
      self.result_proof = cv2.resize(
        self.result_proof, (width, height), interpolation=cv2.INTER_AREA
      )
    self.last_frame_id: Optional[int] = None
    self.last_timer: Optional[int] = None
    self.last_timer_monotonic: Optional[float] = None

  @staticmethod
  def _crop_gray(frame: Any, box: Tuple[float, float, float, float]) -> Any:
    x0, x1, y0, y1 = box
    height, width = frame.shape[:2]
    crop = frame[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)]
    if crop.size == 0:
      raise LiveGateRejected("battle anchor crop is empty")
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

  @staticmethod
  def _match(left: Any, right: Any) -> float:
    if left.shape != right.shape:
      left = cv2.resize(left, right.shape[::-1], interpolation=cv2.INTER_AREA)
    value = float(cv2.matchTemplate(left, right, cv2.TM_CCOEFF_NORMED)[0, 0])
    return value if math.isfinite(value) else -1.0

  def validate(self, captured: Any, timer: Optional[int]) -> Dict[str, Any]:
    """Gate a frame that may authorize input: it must be fresh.

    ``timer=None`` means no timer was read from *this* frame (for example the
    between-tap frame); the timer comparison is skipped for it and the timer
    reference is not moved, while every other screen gate still runs.
    """
    return self._validate(captured, timer, require_fresh=True)

  def validate_evidence(self, captured: Any, timer: Optional[int]) -> Dict[str, Any]:
    """Gate a post-placement proof or observation-only frame.

    Such a frame never authorizes a tap, so slow perception does not make it
    false: a hand rotation seen 1.5 s after capture still happened.  Frame
    order, ratio, timer/clock continuity, battle anchor and result overlay are
    enforced exactly as for ``validate``; only the processing-age budget is
    not applied.  The next decision frame is age-checked by ``validate``.
    """
    return self._validate(captured, timer, require_fresh=False)

  def _check_timer(self, timer: int, captured_monotonic: float) -> Dict[str, Any]:
    if not 0 <= timer <= MAX_TIMER:
      raise LiveGateRejected(f"battle timer is outside the safe live window: {timer}")
    if self.last_timer is None or self.last_timer_monotonic is None:
      return {"timer_step": None, "timer_clock_seconds": None, "timer_clock_drift": None}
    step = timer - self.last_timer
    elapsed = captured_monotonic - self.last_timer_monotonic
    drift = step - elapsed
    if (not math.isfinite(elapsed) or elapsed < 0 or step < 0 or
        abs(drift) > MAX_TIMER_CLOCK_DRIFT_SECONDS):
      raise LiveGateRejected(
        f"battle timer discontinuity: {self.last_timer} -> {timer} "
        f"over {elapsed:.2f}s of capture time"
      )
    return {"timer_step": step, "timer_clock_seconds": elapsed, "timer_clock_drift": drift}

  def extra_checks(self, captured: Any) -> Dict[str, Any]:
    """Subclass hook for additional per-frame screen anchors."""
    return {}

  def _validate(
    self, captured: Any, timer: Optional[int], *, require_fresh: bool
  ) -> Dict[str, Any]:
    captured_monotonic = float(captured.captured_monotonic)
    age = max(0.0, time.monotonic() - captured_monotonic)
    if require_fresh and age > self.max_frame_age_seconds:
      raise LiveGateRejected(f"stale MJPEG frame ({age:.3f}s)")
    frame_id = int(captured.frame_id)
    if self.last_frame_id is not None and frame_id <= self.last_frame_id:
      raise LiveGateRejected("replayed MJPEG frame")
    ratio = shadow.supported_ratio(captured.image)
    if ratio != self.ratio:
      raise LiveGateRejected("screen ratio changed during Training Camp")
    timer_proof: Dict[str, Any] = {"timer_compared": False}
    if timer is not None:
      timer = int(timer)
      timer_proof = {"timer_compared": True, **self._check_timer(timer, captured_monotonic)}
    exit_score = self._match(self._crop_gray(captured.image, self.EXIT_BOX), self.baseline_exit)
    if exit_score < .60:
      raise LiveGateRejected(f"Training Camp battle anchor disappeared ({exit_score:.3f})")
    result_score = self.result_overlay_score(captured.image)
    if result_score is not None and result_score >= .92:
      raise LiveGateRejected("Training Camp result overlay detected")
    extra = self.extra_checks(captured)
    self.last_frame_id = frame_id
    if timer is not None:
      self.last_timer = timer
      self.last_timer_monotonic = captured_monotonic
    return {
      "frame_id": frame_id,
      "frame_age_ms": age * 1000.0,
      "freshness_required": require_fresh,
      "timer": timer,
      **timer_proof,
      "ratio": ratio,
      "exit_anchor_score": exit_score,
      "result_overlay_score": result_score,
      **extra,
    }

  def result_overlay_score(self, frame: Any) -> Optional[float]:
    if self.result_proof is None or self.result_proof.shape != frame.shape:
      return None
    return _score_crop(frame, self.result_proof, self.RESULT_BOX)


@dataclass
class PendingAction:
  """A candidate validated for immediate execution on its source frame.

  Despite the historical name, instances are never retained across decision
  ticks.  Doing so would lock an action inferred from an old arena state.
  """

  action: Dict[str, Any]
  card: str
  cost: int
  suggestion_id: str


class ResidentBattleLoop:
  def __init__(
    self,
    *,
    client: Any,
    source: Any,
    runtime: LiveModelRuntime,
    feedback: ActualActionFeedback,
    guard: BattleContinuityGuard,
    modal_receipt_sha256: str,
    episode_receipt_sha256: str,
    output_dir: Path,
    max_actions: int,
    max_seconds: float,
    decision_stride: int,
    allow_full_arena: bool,
    minimum_action_interval: float = .80,
    max_frame_age_seconds: float = MAX_FRAME_AGE_SECONDS,
    author_full_elixir_release: bool = False,
    elixir_release_threshold: int = 10,
    history_include_stale_frames: bool = False,
    max_predicted_delay: int = MAX_LIVE_PREDICTED_DELAY_STEPS,
    position_decode: str = "argmax",
    placement_prior_path: Optional[Path] = None,
    placement_prior_beta: float = 2.0,
    nonblocking_confirmation: bool = False,
    early_play_proof: bool = False,
    pipelined_plays: bool = False,
    pending_min_interval: Optional[float] = None,
    merged_play_gesture: Optional[str] = None,
    pending_coordinator_factory: Optional[Callable[[Any], Any]] = None,
  ):
    # Opt-in non-blocking play confirmation (ios/pending_play_live.py); all off = the unchanged loop.
    self.pipeline = None
    self.pending_coordinator_factory = pending_coordinator_factory
    if nonblocking_confirmation is True:
      from pending_play_live import MERGED_GESTURE_CHOICES, PipelineConfig
      interval = 0.5 if pending_min_interval is None else float(pending_min_interval)
      if not math.isfinite(interval) or not 0.5 <= interval <= 5.0:
        raise ValueError("pending minimum interval must be in [0.5, 5.0] seconds")
      if merged_play_gesture is not None and merged_play_gesture not in MERGED_GESTURE_CHOICES:
        raise ValueError(f"merged play gesture must be one of {MERGED_GESTURE_CHOICES}")
      self.pipeline = PipelineConfig(early_play_proof=early_play_proof is True, pipelined_plays=pipelined_plays is True,
                                     min_interval=interval, merged_gesture=merged_play_gesture)
      minimum_action_interval = interval
    elif (early_play_proof or pipelined_plays or pending_min_interval is not None or
          merged_play_gesture is not None or pending_coordinator_factory is not None):
      raise ValueError("early proof, pipelined plays, pending interval and merged gesture need nonblocking confirmation")
    if (type(max_predicted_delay) is not int or
        not 0 <= max_predicted_delay <= AUTHOR_PREDICTED_DELAY_BOUND):
      raise ValueError("predicted-delay bound must be an int in [0, 8]")
    self.max_predicted_delay = max_predicted_delay
    if position_decode not in POSITION_DECODE_CHOICES:
      raise ValueError(f"position decode must be one of {POSITION_DECODE_CHOICES}")
    self.position_decode = position_decode
    self.placement_prior, self.placement_prior_beta = None, float(placement_prior_beta)
    if position_decode == "card_prior_legal":
      # Loaded (and validated) before the battle, never mid-game.
      try:
        from policy_execution_rules import load_placement_prior
      except ModuleNotFoundError:
        from ios.policy_execution_rules import load_placement_prior
      if not math.isfinite(self.placement_prior_beta) or not 0 < self.placement_prior_beta <= 5:
        raise ValueError("placement prior beta must be in (0, 5]")
      self.placement_prior = load_placement_prior(placement_prior_path)
    if (not math.isfinite(max_frame_age_seconds) or
        not .2 <= max_frame_age_seconds <= 2.0):
      raise ValueError("frame-age budget must be finite and in [0.2, 2.0] seconds")
    self.max_frame_age_seconds = float(max_frame_age_seconds)
    self.history_include_stale_frames = history_include_stale_frames is True
    self.observations_only = 0
    self.client = client
    self.source = source
    self.runtime = runtime
    self.author_full_elixir_release = author_full_elixir_release is True
    if type(elixir_release_threshold) is not int or elixir_release_threshold not in (9, 10):
      raise ValueError("release threshold must be 9 or 10")
    self.elixir_release_threshold = elixir_release_threshold
    self.feedback = feedback
    self.guard = guard
    self.modal_receipt_sha256 = modal_receipt_sha256
    self.episode_receipt_sha256 = episode_receipt_sha256
    self.output_dir = output_dir
    self.max_actions = max_actions
    self.max_seconds = max_seconds
    self.decision_stride = decision_stride
    self.allow_full_arena = allow_full_arena
    self.minimum_action_interval = minimum_action_interval
    self.events_path = output_dir / "events.jsonl"
    self.actions = 0
    self.decisions = 0
    self.frames = 0
    self.last_action_monotonic = -math.inf
    self.last_opponent_policy_counts: Optional[Dict[str, int]] = None

  def _opponent_unit_changes(self, units: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Record class-count changes in the enemy units actually sent to policy."""
    counts: Dict[str, int] = {}
    for unit in units:
      name = str(unit["name"])
      counts[name] = counts.get(name, 0) + 1
    previous = self.last_opponent_policy_counts
    added, removed = {}, {}
    if previous is not None:
      for name in counts.keys() | previous.keys():
        change = counts.get(name, 0) - previous.get(name, 0)
        if change > 0:
          added[name] = change
        elif change < 0:
          removed[name] = -change
    self.last_opponent_policy_counts = counts
    return {
      "unit_counts": counts,
      "previous_frame_available": previous is not None,
      "added_unit_counts": added,
      "removed_unit_counts": removed,
    }

  def _threat_release(self, row: Dict[str, Any], current: Any, card: str, candidate: Dict[str, Any],
                      cost: Any) -> Dict[str, Any]:
    """Opt-in --threat-release.  Runs only when the card-cost, elixir and
    own-half gates would pass; returns the candidate unchanged unless the
    model's own defender is released (delay -> 0; in ``lane`` mode possibly at
    the model's own best legal cell near the threat).  Any error keeps the
    model's timing (logged).  No-op by default."""
    rule = getattr(self.runtime, "threat_rule", None)
    if rule is None:
      return candidate
    try:
      if (not isinstance(cost, int) or cost <= 0 or int(current.info["elixir"]) < cost or
          int(candidate["y"]) < MIN_LIVE_OWN_Y):
        return candidate
      released, proof = rule.apply(candidate, card, live_delay_bound=self.max_predicted_delay,
                                   now=float(current.captured.captured_monotonic))
    except Exception as error:  # fail closed: keep the model's own timing
      row["threat_release"] = {"rule": "threat_release/v1", "applied": False,
                               "error": f"{type(error).__name__}: {error}"}
      return candidate
    if proof.get("applied"):
      row["threat_release"] = proof
      row["effective_candidate"] = released
      return released
    if proof.get("lanes"):
      row["threat_release"] = proof   # threatened but not released: keep the reason
    return candidate

  def _spell_targeting_refuses(self, row: Dict[str, Any], card: str, candidate: Dict[str, Any]) -> bool:
    """Opt-in --spell-targeting, run only on a candidate that already passed
    every gate.  Returns True to refuse the throw; a moved cell is left in
    ``row["spell_candidate"]`` (always a legal cell: the Log stays on our
    half).  Card, delay and all later gates are unchanged.  No-op by default."""
    rule = getattr(self.runtime, "spell_rule", None)
    if rule is None or not rule.applies(card):
      return False
    full_arena = self.allow_full_arena or card in ENEMY_HALF_TARGET_CARDS
    started = time.perf_counter()
    try:
      decision = rule.decide(card, (int(candidate["x"]), int(candidate["y"])),
                             decision_monotonic=time.monotonic(),
                             min_y=0 if full_arena else MIN_LIVE_OWN_Y)
    except Exception as error:  # fail closed: an aiming error never throws the spell
      row["spell_targeting"] = {"rule": "spell_targeting/v1", "card": card, "action": "refuse",
                                "error": f"{type(error).__name__}: {error}"}
      return True
    row["spell_targeting"] = decision.as_dict()
    row["spell_targeting"]["ms"] = round((time.perf_counter() - started) * 1000.0, 2)
    if decision.action == "refuse":
      return True
    if decision.action == "move":
      x, y = decision.cell
      moved = dict(candidate, x=int(x), y=int(y), safe_own_half=int(y) >= 16)
      row["spell_candidate"] = moved
      row["effective_candidate"] = moved
    return False

  def _suggestion_event(
    self, tick: PerceptionTick, candidate: Dict[str, Any], card: str, cost: int
  ) -> Dict[str, Any]:
    payload = {
      "event_schema": SUGGESTION_EVENT_SCHEMA,
      "event": "live_suggestion",
      "frame_id": int(tick.captured.frame_id),
      "captured_at": _frame_captured_at(tick.captured),
      "suggested_at": datetime.now(timezone.utc).isoformat(),
      "game_time": int(tick.info["time"]),
      "modal_receipt_sha256": self.modal_receipt_sha256,
      "episode_receipt_sha256": self.episode_receipt_sha256,
      "suggestion": {**candidate, "card": card, "elixir_cost": cost},
    }
    encoded = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":")).encode()
    payload["suggestion_id"] = hashlib.sha256(encoded).hexdigest()
    return payload

  @staticmethod
  def _confirmation_signature(cards: Sequence[str], elixir: int):
    del elixir
    # The deterministic four-card rotation is stable while elixir may
    # legitimately regenerate between two ~0.8 s perception passes.
    return tuple(cards[1:5])

  @staticmethod
  def _post_action_verification_info(
    ready_tick: Optional[PerceptionTick],
    fallback_info: Any,
    diagnostics: Any,
  ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Return narrowly trusted evidence for the post-action hand check.

    Normal policy frames still require the strict five-card assignment margin.
    Immediately after a play, however, the animated ``Next`` thumbnail can be
    ambiguous while all four hand slots are strongly separated.  In that one
    verifier-only case, use the correction candidate only when its hand margin
    and every visible cost badge pass the same configured thresholds.
    """
    if ready_tick is not None:
      return ready_tick.info, "full_ready"
    if not isinstance(fallback_info, dict) or not isinstance(diagnostics, dict):
      return None, None
    if diagnostics.get("readiness_reason") != "card_correction_rejected":
      return None, None
    correction = diagnostics.get("card_correction")
    if not isinstance(correction, dict):
      return None, None
    if correction.get("schema") != shadow.CARD_CORRECTION_SCHEMA:
      return None, None
    if correction.get("reason") != "assignment_margin_below_threshold":
      return None, None
    cards = correction.get("cards")
    confidences = correction.get("hand_cost_confidence")
    try:
      hand_margin = float(correction["hand_score_margin"])
      min_margin = float(correction["min_margin"])
      min_cost_confidence = float(correction["min_cost_confidence"])
      timer = int(fallback_info["time"])
      elixir = int(fallback_info["elixir"])
    except (KeyError, TypeError, ValueError, OverflowError):
      return None, None
    if (not math.isfinite(hand_margin) or not math.isfinite(min_margin) or
        hand_margin < min_margin):
      return None, None
    if not isinstance(cards, (list, tuple)) or len(cards) != 5:
      return None, None
    normalized_cards = [shadow.normalize_policy_card_name(card) for card in cards]
    if (len(set(normalized_cards)) != 5 or
        any(card not in shadow.HOG_26_DECK for card in normalized_cards)):
      return None, None
    if not isinstance(confidences, (list, tuple)) or len(confidences) != 4:
      return None, None
    try:
      numeric_confidences = [float(value) for value in confidences]
    except (TypeError, ValueError, OverflowError):
      return None, None
    if (not all(math.isfinite(value) for value in numeric_confidences) or
        min(numeric_confidences) < min_cost_confidence):
      return None, None
    if not 0 <= timer <= MAX_TIMER or not 0 <= elixir <= 10:
      return None, None
    return {
      "time": timer,
      "cards": normalized_cards,
      "elixir": elixir,
      "card_correction": correction,
    }, "hand_margin_only"

  @staticmethod
  def _hand_art_similarity(before: Any, after: Any, ratio: str) -> Sequence[float]:
    """Compare only the stable art interior of the four playable hand cards."""
    if ratio not in one_action.PART3:
      raise LiveGateRejected("unsupported ratio for hand-rotation verification")

    def part3(frame: Any) -> Any:
      if not isinstance(frame, np.ndarray) or frame.ndim != 3:
        raise LiveGateRejected("hand-rotation evidence is not a color frame")
      x, y, width, height = one_action.PART3[ratio]
      frame_h, frame_w = frame.shape[:2]
      crop = frame[
        int(round(y * frame_h)):int(round((y + height) * frame_h)),
        int(round(x * frame_w)):int(round((x + width) * frame_w)),
      ]
      if crop.size == 0:
        raise LiveGateRejected("hand-rotation part3 crop is empty")
      return crop

    left, right = part3(before), part3(after)
    if left.shape != right.shape:
      raise LiveGateRejected("hand-rotation frames changed shape")
    scores = []
    height, width = left.shape[:2]
    for x, y, box_w, box_h in one_action.CARD_BOXES[1:]:
      # Exclude the animated selection border and the changing cost badge.
      x0 = int(round((x + .10 * box_w) * width))
      x1 = int(round((x + .90 * box_w) * width))
      y0 = int(round((y + .08 * box_h) * height))
      y1 = int(round((y + .68 * box_h) * height))
      before_card = cv2.cvtColor(left[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
      after_card = cv2.cvtColor(right[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
      if before_card.size == 0 or before_card.shape != after_card.shape:
        raise LiveGateRejected("hand-rotation card crop is invalid")
      score = float(
        cv2.matchTemplate(before_card, after_card, cv2.TM_CCOEFF_NORMED)[0, 0]
      )
      scores.append(score if math.isfinite(score) else -1.0)
    return scores

  @classmethod
  def _visual_deck_rotation_info(
    cls,
    *,
    pre_cards: Sequence[str],
    selected_slot: int,
    before: Any,
    after: Any,
    ratio: str,
    fallback_info: Any,
    diagnostics: Any,
  ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Prove the deterministic deck rotation without trusting new artwork.

    This is verifier-only evidence: three unselected card-art interiors must
    remain the same, the selected one must change, and all four resulting cost
    badges must match the already trusted pre-action deck cycle.  It never
    enters policy perception or action history as a model observation.
    """
    if not isinstance(fallback_info, dict) or not isinstance(diagnostics, dict):
      return None, None
    if diagnostics.get("readiness_reason") != "card_correction_rejected":
      return None, None
    correction = diagnostics.get("card_correction")
    if (not isinstance(correction, dict) or
        correction.get("schema") != shadow.CARD_CORRECTION_SCHEMA):
      return None, None
    if len(pre_cards) != 5 or selected_slot not in range(1, 5):
      return None, None
    normalized_pre = [shadow.normalize_policy_card_name(card) for card in pre_cards]
    if any(card not in shadow.HOG_26_COSTS for card in normalized_pre):
      return None, None
    expected_hand = list(normalized_pre[1:5])
    expected_hand[selected_slot - 1] = normalized_pre[0]
    expected_costs = [shadow.HOG_26_COSTS[card] for card in expected_hand]
    costs = correction.get("hand_costs")
    confidences = correction.get("hand_cost_confidence")
    empty_probabilities = correction.get("raw_empty_probability")
    if (not isinstance(costs, (list, tuple)) or list(costs) != expected_costs or
        not isinstance(confidences, (list, tuple)) or len(confidences) != 4 or
        not isinstance(empty_probabilities, (list, tuple)) or
        len(empty_probabilities) != 5):
      return None, None
    try:
      confidence_values = [float(value) for value in confidences]
      empty_values = [float(value) for value in empty_probabilities]
      minimum_confidence = float(correction["min_cost_confidence"])
      timer = int(fallback_info["time"])
      elixir = int(fallback_info["elixir"])
    except (KeyError, TypeError, ValueError, OverflowError):
      return None, None
    if (not all(math.isfinite(value) for value in confidence_values + empty_values) or
        min(confidence_values) < minimum_confidence or
        max(empty_values) >= .20 or not 0 <= timer <= MAX_TIMER or
        not 0 <= elixir <= 10):
      return None, None
    similarities = list(cls._hand_art_similarity(before, after, ratio))
    unchanged = all(
      score >= .90 for index, score in enumerate(similarities, start=1)
      if index != selected_slot
    )
    selected_changed = similarities[selected_slot - 1] <= .70
    visual = {
      "hand_art_similarity": similarities,
      "unchanged_slots_min_similarity": .90,
      "selected_slot_max_similarity": .70,
      "unchanged_slots_match": unchanged,
      "selected_slot_changed": selected_changed,
      "expected_hand_costs": expected_costs,
    }
    if not unchanged or not selected_changed:
      return None, visual
    candidate = correction.get("cards")
    next_card = "verification-next-unknown"
    if isinstance(candidate, (list, tuple)) and len(candidate) == 5:
      normalized_next = shadow.normalize_policy_card_name(candidate[0])
      if normalized_next in shadow.HOG_26_DECK and normalized_next != normalized_pre[0]:
        next_card = normalized_next
    return {
      "time": timer,
      "cards": [next_card, *expected_hand],
      "elixir": elixir,
      "card_correction": correction,
      "visual_deck_rotation": visual,
    }, visual

  @staticmethod
  def _centered_action_points(
    action: one_action.SafeAction, ratio: str
  ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Map a discrete grid cell to its centre instead of its upper-left edge.

    KataCR's historical Android helper taps the grid boundary returned by
    ``cell2pixel``.  On this iPhone layout row 17's upper edge overlaps the
    river, so a valid own-side prediction can select a card but fail to place
    it.  The centre remains in the exact same 18x32 policy cell and avoids
    borders, bridges, and river hit-testing ambiguity.
    """
    card_relative, _legacy_arena = one_action.action_relative_points(action, ratio)
    cell_w = (
      one_action.GRID_PIXEL_END[0] - one_action.GRID_PIXEL_ORIGIN[0]
    ) / one_action.GRID_SIZE[0]
    cell_h = (
      one_action.GRID_PIXEL_END[1] - one_action.GRID_PIXEL_ORIGIN[1]
    ) / one_action.GRID_SIZE[1]
    arena_pixel = (
      one_action.GRID_PIXEL_ORIGIN[0] + (action.x + .5) * cell_w,
      one_action.GRID_PIXEL_ORIGIN[1] + (action.y + .5) * cell_h,
    )
    arena_in_part = (
      arena_pixel[0] / one_action.GRID_IMAGE_SIZE[0],
      arena_pixel[1] / one_action.GRID_IMAGE_SIZE[1],
    )
    part = one_action.PART2[ratio]
    arena_relative = (
      part[0] + part[2] * arena_in_part[0],
      part[1] + part[3] * arena_in_part[1],
    )
    if not all(0.0 <= value <= 1.0 for value in (*card_relative, *arena_relative)):
      raise LiveGateRejected("centred KataCR action escaped the screen")
    return card_relative, arena_relative

  def _execute(
    self, pending: PendingAction, tick: PerceptionTick, before_gate: Dict[str, Any]
  ) -> Dict[str, Any]:
    """Bind optional cycle memory to the exact two-tap execution receipt."""
    begin = getattr(self.runtime, "begin_verified_play", None)
    confirm = getattr(self.runtime, "confirm_verified_play", None)
    fail = getattr(self.runtime, "fail_verified_play", None)
    cycle_proof = None
    pre_cards = list(tick.info["cards"])
    try:
      if callable(begin):
        cycle_proof = begin(pending.suggestion_id, int(pending.action["slot"]), pre_cards)
        if not isinstance(cycle_proof, dict) or cycle_proof.get("accepted") is not True:
          raise LiveGateRejected("verified deck cycle cannot bind this action; no taps sent")
      result = self._execute_impl(pending, tick, before_gate)
      if callable(confirm):
        confirmation = confirm(result, pre_cards)
        result["verified_deck_cycle"] = {"begin": cycle_proof, "confirmation": confirmation}
        # The two physical taps may already be confirmed. Preserve that
        # receipt even when queue continuity fails; never retry the play.
        _atomic_json(Path(result["evidence_dir"]) / "result.json", result)
        if not isinstance(confirmation, dict) or confirmation.get("accepted") is not True:
          raise LiveGateRejected("placement recorded but verified deck cycle lost continuity; stopping")
    except BaseException as exc:
      if callable(fail):
        fail(pending.suggestion_id, f"{type(exc).__name__}:{exc}")
      raise
    return result

  def _execute_impl(
    self, pending: PendingAction, tick: PerceptionTick, before_gate: Dict[str, Any]
  ) -> Dict[str, Any]:
    action = one_action.SafeAction(
      pending.action["slot"], pending.action["x"], pending.action["y"], 0
    )
    # The exemption is bound to the recognized card; the slot/card identity
    # check below still rejects the action if that slot no longer holds it.
    full_arena = self.allow_full_arena or pending.card in ENEMY_HALF_TARGET_CARDS
    try:
      action.validate(allow_full_arena=full_arena)
    except argparse.ArgumentTypeError as exc:
      raise LiveGateRejected(str(exc)) from exc
    if not full_arena and action.y < MIN_LIVE_OWN_Y:
      raise LiveGateRejected(
        f"live own-half placement must use y >= {MIN_LIVE_OWN_Y} to clear the river"
      )
    cards = list(tick.info["cards"])
    elixir = int(tick.info["elixir"])
    if cards[action.slot] != pending.card:
      raise LiveGateRejected("selected slot changed before the scheduled action")
    if elixir < pending.cost:
      raise LiveGateRejected("insufficient elixir before the scheduled action")
    if time.monotonic() - self.last_action_monotonic < self.minimum_action_interval:
      raise LiveGateRejected("action cooldown was not satisfied")
    _assert_clash_foreground(self.client, "before_model_action")
    card_relative, arena_relative = self._centered_action_points(
      action, before_gate["ratio"]
    )
    width, height = self.client.size_points()
    card_points = (card_relative[0] * (width - 1), card_relative[1] * (height - 1))
    arena_points = (arena_relative[0] * (width - 1), arena_relative[1] * (height - 1))
    action_dir = self.output_dir / f"action_{self.actions + 1:03d}"
    action_dir.mkdir(parents=True, exist_ok=False)
    _save_image(action_dir / "before.png", tick.captured.image)
    source_frame = {
      "frame_id": int(tick.captured.frame_id),
      "game_time": int(tick.info["time"]),
      "captured_at": _frame_captured_at(tick.captured),
      "evidence_file": "before.png",
      "evidence_sha256": _sha256_file(action_dir / "before.png"),
    }

    # Exactly two narrowly-derived taps.  A failed between-tap gate stops the
    # process; it never retries or substitutes a coordinate.
    tap1_started = time.perf_counter()
    self.client.tap_points(*card_points)
    tap1_ms = (time.perf_counter() - tap1_started) * 1000.0
    between = self.source.read_fresh()
    _assert_clash_foreground(self.client, "between_model_taps")
    # The between-tap frame authorizes the second tap, so it must be fresh.
    # No timer is read from it: do not borrow the decision frame's timer.
    between_gate = self.guard.validate(between, None)
    _save_image(action_dir / "between.png", between.image)
    _assert_clash_foreground(self.client, "before_model_place")
    tap2_started = time.perf_counter()
    self.client.tap_points(*arena_points)
    tap2_ms = (time.perf_counter() - tap2_started) * 1000.0
    tap2_done_monotonic = time.monotonic()
    note_sent = getattr(self.runtime, "note_own_play_sent", None)
    if callable(note_sent):                              # no-op unless --event-opp-detector raw
      note_sent(pending.card, (action.x, action.y), tap2_done_monotonic)
    source_frame_to_place_ms = max(
      0.0, time.monotonic() - float(tick.captured.captured_monotonic)
    ) * 1000.0

    # A successful HTTP tap is not proof that Clash Royale accepted the
    # placement.  Wait for perception to prove the exact deck rotation and
    # a plausible post-play elixir value on two consecutive frames.  The classifier's
    # nominal card cost is retained as a diagnostic, not trusted as truth.
    # Only then may the action enter policy history or count toward max-actions.
    pre_cards = list(tick.info["cards"])
    pre_elixir = int(tick.info["elixir"])
    verification = []
    confirmation_info = None
    last_after = None
    stable_signature = None
    stable_count = 0
    verification_started = time.perf_counter()
    fast_enabled = getattr(self.runtime, "fast_hand_confirmation", False) is True
    fast_verification_ms = 0.0
    if fast_enabled:
      import training_camp_fast_confirm as fast_confirm

      # Proof frames never authorize input, so a slow read does not void them;
      # two independent, ordered, identical exact-rotation reads are still
      # required (see BattleContinuityGuard.validate_evidence).
      streak = fast_confirm.FastHandStreak(pre_cards, action.slot, require_fresh=False)
      fast_started = time.perf_counter()
      # The card-replacement animation alone hid the new hand for ~2 s on
      # 2026-10-15, pushing a valid second read just past the former 2.5 s.
      fast_deadline = fast_started + FAST_CONFIRMATION_WINDOW_SECONDS
      fast_capture_deadline = tap2_done_monotonic + FAST_CONFIRMATION_WINDOW_SECONDS
      while time.perf_counter() < fast_deadline:
        after_capture = self.source.read_fresh()
        last_after = after_capture.image
        _assert_clash_foreground(self.client, "verify_model_place_fast")
        fast_info, fast_timing = self.runtime.read_fast_hand(after_capture.image)
        _assert_clash_foreground(self.client, "after_fast_hand_read")
        arena_look = getattr(self.runtime, "observe_arena_only", None)
        if callable(arena_look):                        # opt-in: keep watching the opponent while we verify
          look = arena_look(after_capture)
          if look is not None and isinstance(fast_timing, dict):
            fast_timing = {**fast_timing, "arena_look": look}
        # Unreadable timer/card animation cannot confirm a play.  Still run
        # the screen/ratio/order/result guard on that frame; an unreadable
        # timer is simply not compared (never replaced by an older value).
        timer_source = "current_ocr"
        guard_timer = _finite_timer(fast_info.get("time") if isinstance(fast_info, dict) else None)
        if guard_timer is None:
          timer_source = "unreadable_timer_not_compared"
        after_gate = self.guard.validate_evidence(after_capture, guard_timer)
        fast_confirmation, fast_proof = streak.observe(after_capture, fast_info)
        deadline_expired = time.perf_counter() > fast_deadline
        captured_before_deadline = float(after_capture.captured_monotonic) <= fast_capture_deadline
        # A fresh, complete two-frame proof captured inside the budget must
        # not be discarded solely because its processing crossed the cutoff.
        # Late captures and incomplete proofs still use the original fallback.
        if deadline_expired and (fast_confirmation is None or not captured_before_deadline):
          fast_confirmation = None
          fast_proof.update(accepted=False, reason="fast_confirmation_deadline")
        fast_proof.update(captured_before_deadline=captured_before_deadline,
                          processed_after_deadline=deadline_expired)
        verification.append({
          "frame_id": int(after_capture.frame_id),
          "ready": False,
          "verification_usable": fast_proof.get("accepted") is True,
          "verification_source": "fast_hand_rotation",
          "cards": fast_proof.get("cards"),
          "elixir": fast_info.get("elixir") if isinstance(fast_info, dict) else None,
          "checks": {
            **fast_proof.get("checks", {}),
            "exact_hand_rotation": (
              bool(fast_proof.get("checks")) and
              all(fast_proof["checks"].values())
            ),
          },
          "stable_confirmation_frames": fast_proof.get("stable_confirmation_frames", 0),
          "fast_hand_evidence": fast_proof,
          "fast_hand_timing": fast_timing,
          "timer_source": timer_source,
          "gate": after_gate,
        })
        if fast_confirmation is not None:
          confirmation_info = fast_confirmation
          break
        if deadline_expired:
          break
      fast_verification_ms = (time.perf_counter() - fast_started) * 1000.0
    for _ in range(6):
      if confirmation_info is not None:
        break
      after_capture = self.source.read_fresh()
      last_after = after_capture.image
      _assert_clash_foreground(self.client, "verify_model_place")
      after_tick = self.runtime.process(after_capture)
      fallback_info = getattr(self.runtime, "last_perception_info", None)
      diagnostics = getattr(self.runtime, "last_perception_diagnostics", None)
      post_info, verification_source = self._post_action_verification_info(
        after_tick,
        fallback_info,
        diagnostics,
      )
      visual_rotation = None
      if post_info is None:
        post_info, visual_rotation = self._visual_deck_rotation_info(
          pre_cards=pre_cards,
          selected_slot=action.slot,
          before=tick.captured.image,
          after=after_capture.image,
          ratio=before_gate["ratio"],
          fallback_info=fallback_info,
          diagnostics=diagnostics,
        )
        if post_info is not None:
          verification_source = "visual_deck_rotation"
      if post_info is None:
        verification.append({
          "frame_id": int(after_capture.frame_id),
          "ready": False,
          "verification_usable": False,
          "diagnostics": diagnostics,
          "visual_deck_rotation": visual_rotation,
        })
        continue
      # Formerly a proof frame older than the 1 s decision budget was thrown
      # away even when it showed the exact rotation (2026-10-15: six correct
      # 1.1-1.6 s reads discarded, then a false "not confirmed" stop).  Age
      # is recorded; the evidence guard keeps every other screen check.
      post_timer_source = (
        after_tick.timer_source if after_tick is not None
        else getattr(self.runtime, "last_timer_source", "ocr")
      )
      after_gate = self.guard.validate_evidence(
        after_capture, _guard_timer(post_info, post_timer_source)
      )
      post_cards = list(post_info["cards"])
      post_elixir = int(post_info["elixir"])
      unchanged_other_slots = all(
        post_cards[index] == pre_cards[index]
        for index in range(1, 5)
        if index != action.slot
      )
      exact_rotation = (
        post_cards[action.slot] == pre_cards[0]
        and post_cards[0] != pre_cards[0]
        and unchanged_other_slots
      )
      allowed_regen = 0 if pending.cost == 1 else 1
      checks = {
        "exact_hand_rotation": exact_rotation,
        # A real drop plus exact deck rotation proves that Clash Royale
        # consumed a card even when an evolved card's artwork is classified
        # as another card with a different nominal cost.
        "elixir_decreased": post_elixir < pre_elixir,
        "elixir_not_increased": post_elixir <= pre_elixir,
        "recognized_cost_consistent": (
          post_elixir <= pre_elixir - pending.cost + allowed_regen
        ),
      }
      # The small Next-card thumbnail is materially noisier than the four
      # hand slots and is not needed to prove the selected slot rotated.
      # Require the four-card hand and elixir to be stable instead.
      signature = self._confirmation_signature(post_cards, post_elixir)
      # Exact deterministic hand rotation is conclusive proof that the game
      # consumed the selected card.  Elixir is diagnostic only: live
      # perception can take several seconds, so a one-cost play may regenerate
      # above its pre-action reading before two confirmation frames arrive.
      accepted = checks["exact_hand_rotation"]
      if accepted:
        if signature == stable_signature:
          stable_count += 1
        else:
          stable_signature = signature
          stable_count = 1
      else:
        stable_signature = None
        stable_count = 0
      verification.append({
        "frame_id": int(after_capture.frame_id),
        "ready": after_tick is not None,
        "verification_usable": True,
        "verification_source": verification_source,
        "visual_deck_rotation": visual_rotation,
        "cards": post_cards,
        "elixir": post_elixir,
        "checks": checks,
        "stable_confirmation_frames": stable_count,
        "gate": after_gate,
      })
      if stable_count >= 2:
        confirmation_info = post_info
        break

    verification_ms = (time.perf_counter() - verification_started) * 1000.0
    timing = {
      "tap1_ms": tap1_ms,
      "tap2_ms": tap2_ms,
      "verification_ms": verification_ms,
      "source_frame_to_place_ms": source_frame_to_place_ms,
    }
    if fast_enabled:
      timing.update(
        fast_hand_verification_ms=fast_verification_ms,
        fast_hand_confirmation_used=(
          confirmation_info is not None and
          verification[-1].get("verification_source") == "fast_hand_rotation"
        ),
      )
    if last_after is not None:
      _save_image(action_dir / "after.png", last_after)
    if confirmation_info is None:
      failure = {
        "event": "action_rejected_by_game",
        "suggestion_id": pending.suggestion_id,
        "action": list(action.values()),
        "recognized_card": pending.card,
        "recognized_elixir_cost": pending.cost,
        "game_time": int(tick.info["time"]),
        "model_source_frame": source_frame,
        **timing,
        "card_points": list(card_points),
        "arena_points": list(arena_points),
        "taps_sent": 2,
        "card_consumed_confirmed": False,
        "placement_confirmed": False,
        "verification": verification,
      }
      _atomic_json(action_dir / "result.json", failure)
      raise LiveGateRejected(
        "Clash Royale did not confirm the model placement by stable hand rotation"
      )

    history_index = self.feedback.record_executed_action(
      card_id=action.slot, xy=[action.x, action.y], offset=0
    )
    note_own_play = getattr(self.runtime, "note_own_play", None)
    if callable(note_own_play):
      note_own_play(pending.card, (action.x, action.y), tap2_done_monotonic)
    verified_hand = list(pre_cards[1:5])
    verified_hand[action.slot - 1] = pre_cards[0]
    self.runtime.set_expected_hand(verified_hand)
    self.last_action_monotonic = time.monotonic()
    self.actions += 1
    result = {
      "event": "action_executed",
      "suggestion_id": pending.suggestion_id,
      "action": list(action.values()),
      "recognized_card": pending.card,
      "recognized_elixir_cost": pending.cost,
      "game_time": int(tick.info["time"]),
      "confirmed_game_time": int(confirmation_info["time"]),
      "model_source_frame": source_frame,
      **timing,
      "card_points": list(card_points),
      "arena_points": list(arena_points),
      "before_gate": before_gate,
      "between_gate": between_gate,
      "actual_action_raw_history_index": history_index,
      "taps_sent": 2,
      "card_consumed_confirmed": True,
      "placement_confirmed": True,
      "verification": verification,
      "evidence_dir": str(action_dir),
    }
    _atomic_json(action_dir / "result.json", result)
    return result

  def _process_with_rejection_evidence(self, captured: Any) -> Optional[PerceptionTick]:
    """Preserve the exact bad frame before the unchanged fail-closed exit."""
    try:
      return self.runtime.process(captured)
    except LiveGateRejected as error:
      directory=self.output_dir/"perception_rejection"
      directory.mkdir(exist_ok=True)
      stem=f"frame_{int(captured.frame_id):06}"
      image_path=directory/f"{stem}.png"
      _save_image(image_path,captured.image)
      _atomic_json(directory/f"{stem}.json",_jsonable({
        "event":"perception_failed_closed","reason":str(error),
        "frame_id":int(captured.frame_id),"captured_at":_frame_captured_at(captured),
        "image":image_path.name,"image_sha256":_sha256_file(image_path),
        "diagnostics":getattr(self.runtime,"last_perception_diagnostics",None),
        "input_sent_by_this_handler":False,
      }))
      raise

  def run(self, initial_tick: PerceptionTick) -> Dict[str, Any]:
    if getattr(self, "pipeline", None) is not None:   # opt-in --nonblocking-confirmation only
      from pending_play_live import run_pipelined
      return run_pipelined(self, initial_tick)
    started = time.monotonic()
    current = initial_tick
    stop_reason = None
    with self.events_path.open("w", encoding="utf-8", buffering=1) as log:
      while self.actions < self.max_actions and time.monotonic() - started < self.max_seconds:
        if current is None:
          captured = self.source.read_fresh()
          _assert_clash_foreground(self.client, "resident_frame")
          result_score = self.guard.result_overlay_score(captured.image)
          if result_score is not None and result_score >= .92:
            _save_image(self.output_dir / "result_overlay.png", captured.image)
            log.write(json.dumps({
              "event": "battle_finished", "reason": "result_overlay",
              "frame_id": int(captured.frame_id), "result_overlay_score": result_score,
            }) + "\n")
            stop_reason = "result_overlay"
            break
          current = self._process_with_rejection_evidence(captured)
          if current is None:
            log.write(json.dumps({
              "event": "frame_skipped",
              "reason": "perception_not_ready",
              **self.runtime.last_perception_diagnostics,
            }) + "\n")
            continue
        self.frames += 1
        _assert_clash_foreground(self.client, "resident_decision")
        decision_age = max(
          0.0, time.monotonic() - float(current.captured.captured_monotonic)
        )
        if decision_age > self.max_frame_age_seconds:
          skipped: Dict[str, Any] = {
            "event": "frame_skipped",
            "reason": "decision_frame_stale_after_perception",
            "frame_id": int(current.captured.frame_id),
            "captured_at": _frame_captured_at(current.captured),
            "game_time": _finite_timer(current.info.get("time")),
            "timer_source": current.timer_source,
            "frame_age_ms": decision_age * 1000.0,
            "perception_ms": current.perception_ms,
            **_perception_telemetry(self.runtime),
          }
          if self.history_include_stale_frames:
            # Too old to act on, but a genuine, already-perceived past state.
            # The author's loop put every SAR sample into history; dropping
            # these halved the history density.  No suggestion or tap is made
            # from this frame; the evidence guard still checks order, ratio,
            # timer/clock continuity, battle anchor and result overlay.
            skipped["observation_gate"] = self.guard.validate_evidence(
              current.captured, _guard_timer(current.info, current.timer_source)
            )
            alignment = self.runtime.append_observation(current)
            self.observations_only += 1
            skipped["event"] = "observation_only"
            skipped["appended_to_history"] = True
            skipped["aligned_previous_action"] = alignment.previous_action
          log.write(json.dumps(_jsonable(skipped), separators=(",", ":")) + "\n")
          current = None
          continue
        gate = self.guard.validate(
          current.captured, _guard_timer(current.info, current.timer_source)
        )
        opponent_units = [
          unit for unit in current.policy_units
          if unit.get("side") == "opponent" and not unit.get("is_tower")
        ]
        row: Dict[str, Any] = {
          "event": "decision_tick",
          "frame_id": int(current.captured.frame_id),
          "captured_at": _frame_captured_at(current.captured),
          "decision_at": datetime.now(timezone.utc).isoformat(),
          "game_time": int(current.info["time"]),
          "timer_source": current.timer_source,
          "cards": list(current.info["cards"]),
          "card_correction": current.info.get("card_correction"),
          "elixir": int(current.info["elixir"]),
          "detections": current.detection_count,
          "opponent_perception": {
            "raw_detections": [
              detection for detection in current.raw_detections
              if detection.get("side") == "opponent" and
              not detection.get("is_tower")
            ],
            "policy_units": opponent_units,
            **self._opponent_unit_changes(opponent_units),
          },
          "perception_ms": current.perception_ms,
          **_perception_telemetry(self.runtime),
          "sar_ms": current.sar_ms,
          "policy_unit_filter": current.policy_unit_filter,
          "gate": gate,
        }
        unit_pp = getattr(self.runtime, "unit_pp", None)
        if unit_pp is not None:   # opt-in --unit-postprocess only: cumulative rule counters
          row["unit_postprocess_stats"] = dict(unit_pp.pp.stats)
        if getattr(self.runtime, "raw_tap", None) is not None:   # opt-in --event-opp-detector raw only
          row["raw_opp_stats"] = {"tap": dict(self.runtime.raw_tap.stats),
                                  "detector": dict(self.runtime.policy.raw_stats)}
        if self.frames % self.decision_stride == 0:
          # State/action history and policy inference both advance from every
          # decision state.  The model's delay is measured in the dataset's
          # 5 fps samples until the demonstrated next action; it is only a
          # live executability gate, never a countdown in this slow loop.
          alignment = self.runtime.append_observation(current)
          self.decisions += 1
          row["aligned_previous_action"] = alignment.previous_action
          policy_started = time.perf_counter()
          candidate = self.runtime.suggest()
          row["policy_ms"] = (time.perf_counter() - policy_started) * 1000.0
          event_decision = getattr(getattr(self.runtime, "policy", None), "last_decision", None)
          if event_decision is not None:               # opt-in event backend: why it played / waited
            row["event_policy_decision"] = event_decision
          row["decision_age_after_policy_ms"] = max(
            0.0, time.monotonic() - float(current.captured.captured_monotonic)
          ) * 1000.0
          if candidate is not None:
            row["raw_candidate"] = candidate
            if self.author_full_elixir_release:
              try:
                from policy_execution_rules import author_full_elixir_release
              except ModuleNotFoundError:
                from ios.policy_execution_rules import author_full_elixir_release
              candidate, rule_proof = author_full_elixir_release(
                candidate, int(current.info["elixir"]), enabled=True,
                live_delay_bound=self.max_predicted_delay,
                minimum_elixir=self.elixir_release_threshold)
              row["execution_rule"] = rule_proof
              row["effective_candidate"] = candidate
            slot = int(candidate["slot"])
            cards = list(current.info["cards"])
            card = cards[slot]
            if self.position_decode != "argmax":
              # Opt-in: re-read the cell from the policy's own x / y
              # probabilities; card, delay and every gate below are unchanged.
              try:
                from policy_execution_rules import policy_position_decode
              except ModuleNotFoundError:
                from ios.policy_execution_rules import policy_position_decode
              candidate, decode_proof = policy_position_decode(
                candidate, self.position_decode,
                own_half_only=not self.allow_full_arena and card not in ENEMY_HALF_TARGET_CARDS,
                min_own_y=MIN_LIVE_OWN_Y, card=card, placement_prior=self.placement_prior,
                prior_beta=self.placement_prior_beta)
              row["position_decode"] = decode_proof
              row["effective_candidate"] = candidate
            cost = shadow.HOG_26_COSTS.get(card)
            # opt-in --threat-release (no-op by default): may only lower the
            # delay of the model's own defender; every gate below still applies
            candidate = self._threat_release(row, current, card, candidate, cost)
            if not isinstance(cost, int) or cost <= 0:
              row["candidate_rejected"] = "unknown_card_cost"
            elif int(current.info["elixir"]) < cost:
              row["candidate_rejected"] = "insufficient_elixir"
            elif (not self.allow_full_arena and card not in ENEMY_HALF_TARGET_CARDS and
                  int(candidate["y"]) < MIN_LIVE_OWN_Y):
              row["candidate_rejected"] = "outside_configured_own_half"
            elif int(candidate["delay"]) > self.max_predicted_delay:
              row["candidate_rejected"] = "delay_above_live_bound"
            elif self._spell_targeting_refuses(row, card, candidate):
              # opt-in --spell-targeting: expected value below threshold
              row["candidate_rejected"] = "spell_value_below_threshold"
            else:
              candidate = row.pop("spell_candidate", candidate)
              event = self._suggestion_event(current, candidate, card, cost)
              immediate = PendingAction(
                action=dict(candidate),
                card=card,
                cost=cost,
                suggestion_id=event["suggestion_id"],
              )
              row["suggestion"] = event
              if (time.monotonic() - self.last_action_monotonic <
                  self.minimum_action_interval):
                # Never carry this old recommendation into a later arena
                # state.  Drop it and let the next fresh state be re-inferred.
                row["candidate_rejected"] = "minimum_action_interval"
              elif (time.monotonic() - float(current.captured.captured_monotonic) >
                    self.max_frame_age_seconds):
                row["candidate_rejected"] = "decision_frame_stale_after_policy"
              else:
                row["execution"] = self._execute(immediate, current, gate)
        log.write(json.dumps(_jsonable(row), separators=(",", ":")) + "\n")
        current = None
    if stop_reason is None:
      stop_reason = "max_actions" if self.actions >= self.max_actions else "max_seconds"
    return {
      "actions": self.actions,
      "decisions": self.decisions,
      "observations_only": self.observations_only,
      "frames": self.frames,
      "elapsed_seconds": time.monotonic() - started,
      "stop_reason": stop_reason,
      "events_jsonl": str(self.events_path),
    }


def _read_result_proof(path: Optional[Path]) -> Optional[Any]:
  if path is None:
    return None
  image = cv2.imread(str(path.expanduser().resolve()), cv2.IMREAD_COLOR)
  if image is None:
    raise FileNotFoundError(f"result proof is unreadable: {path}")
  return image


def _next_ready_tick(
  source: Any, runtime: LiveModelRuntime, limit: int = 40,
  evidence_dir: Optional[Path] = None,
) -> PerceptionTick:
  last_diagnostics = None
  for attempt in range(1, limit + 1):
    captured = source.read_fresh()
    tick = runtime.process(captured)
    if tick is not None:
      return tick
    last_diagnostics = runtime.last_perception_diagnostics
    # Preserve real pixels for a failed preflight instead of diagnosing a
    # later frame or the initial deal animation.  These are evidence only;
    # a rejected frame still cannot enter policy history or authorize input.
    if evidence_dir is not None and attempt in {1, 5, 10, 20, limit}:
      evidence_dir.mkdir(parents=True, exist_ok=True)
      stem = f"rejected_{attempt:02d}"
      _save_image(evidence_dir / f"{stem}.png", captured.image)
      _atomic_json(evidence_dir / f"{stem}.json", {
        "frame_id": int(captured.frame_id),
        "captured_at": _frame_captured_at(captured),
        "diagnostics": last_diagnostics,
      })
  raise LiveGateRejected(
    "no complete timer/cards/elixir/detection frame after Trainer confirmation: "
    + json.dumps(_jsonable(last_diagnostics), separators=(",", ":"))
  )


def _build_trainer_event(
  *,
  confirmation: Dict[str, Any],
  tick: PerceptionTick,
  modal_receipt_sha256: str,
  evidence_path: Path,
) -> Dict[str, Any]:
  records = confirmation["trainer_records"]
  trainer_records = [
    item for item in records
    if "trainer" in re.sub(r"[^a-z]", "", str(item.get("text", "")).casefold())
    and math.isfinite(float(item.get("confidence", math.nan)))
    and float(item["confidence"]) >= one_action.MIN_TRAINER_CONFIDENCE
  ]
  if len(trainer_records) < 2:
    raise LiveGateRejected("Trainer event lacks one high-confidence Trainer record per frame")
  confidences = [float(item["confidence"]) for item in trainer_records]
  payload = {
    "event_schema": EPISODE_EVENT_SCHEMA,
    "event": "trainer_confirmation",
    "training_receipt_sha256": modal_receipt_sha256,
    "confirmation_frames": confirmation["confirmation_frames"],
    "trainer_evidence_streak": confirmation["trainer_evidence_streak"],
    "trainer_confidence": max(confidences),
    "trainer_texts": [item["text"] for item in trainer_records],
    "game_time": int(tick.info["time"]),
    "cards": list(tick.info["cards"]),
    "elixir": int(tick.info["elixir"]),
    "katacr_ratio_supported": shadow.supported_ratio(tick.captured.image),
    "evidence_path": evidence_path.name,
    "evidence_sha256": _sha256_file(evidence_path),
  }
  identity = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":")).encode()
  payload["trainer_confirmation_id"] = hashlib.sha256(identity).hexdigest()
  return payload


def _default_output_dir() -> Path:
  stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  return TEST_OUT / f"training_camp_live_{stamp}"


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--live", action="store_true", help="allow only the fixed verified navigation/action taps")
  parser.add_argument("--output-dir", type=Path, default=None)
  parser.add_argument("--max-actions", type=int, default=3)
  parser.add_argument("--max-seconds", type=float, default=45.0)
  parser.add_argument("--decision-stride", type=int, default=1)
  parser.add_argument(
    "--max-frame-age-seconds", type=float, default=MAX_FRAME_AGE_SECONDS,
    help="bounded capture-to-decision budget (default 1.0s; maximum 2.0s)",
  )
  parser.add_argument("--allow-full-arena", action="store_true")
  parser.add_argument("--policy-prefix-buckets", action="store_true")
  parser.add_argument("--fast-hand-confirmation", action="store_true")
  parser.add_argument("--policy-frame-cache", action="store_true",
                      help="use prevalidated exact-weight full-history encoder cache")
  parser.add_argument("--history-include-stale-frames", action="store_true",
                      help="append already-perceived frames that are too old to act on to policy "
                           "history (observation only; no suggestion or tap from them)")
  parser.add_argument("--timer-ocr-schedule", action="store_true",
                      help="OCR the battle timer only when the capture clock cannot imply it exactly "
                           "(at least every 2 s); the guard compares OCR reads only")
  parser.add_argument("--hand-art-veto", action="store_true",
                      help="refuse a hand read when the card-art classifier is >= 0.98 sure a playable slot "
                           "holds a different deck card than the cost-badge assignment (fails closed; off by default)")
  parser.add_argument("--next-card-deduction", action="store_true",
                      help="when the verified deck cycle knows the hand but not Next, take Next as the only "
                           "card the cycle leaves, or the cycle candidate whose art wins by the normal margin "
                           "(fixes the unknown-Next deadlock; off by default)")
  parser.add_argument("--unit-postprocess", choices=UNIT_POSTPROCESS_CHOICES, default=None,
                      help="opt-in fused-unit post-processing for the policy state (see ios/unit_postprocess.py); "
                           "default: author StateBuilder output unchanged")
  parser.add_argument("--spell-targeting", choices=SPELL_TARGETING_CHOICES, default=None,
                      help="opt-in: when the policy picks Fireball / Log (and every gate passed), aim it at the "
                           "predicted enemy positions at impact or refuse it below the value threshold "
                           "(ios/spell_targeting.py); default: policy cell unchanged")
  parser.add_argument("--threat-release", choices=THREAT_RELEASE_CHOICES, default=None,
                      help="opt-in: when an enemy troop is on our side, play the model's own defender now instead "
                           "of waiting (timing), optionally at the model's own best cell near the threat (lane); "
                           "card never changed, every gate still applies (ios/threat_release.py); default: off")
  parser.add_argument("--max-predicted-delay", type=int, choices=range(0, AUTHOR_PREDICTED_DELAY_BOUND + 1),
                      default=MAX_LIVE_PREDICTED_DELAY_STEPS,
                      help="execute a candidate only if its predicted delay (5 Hz frames) is <= this; "
                           "default 2; upstream eval uses 8, intended only with >= ~2.5 Hz history")
  parser.add_argument("--position-decode", choices=POSITION_DECODE_CHOICES, default="argmax",
                      help="how the placement cell is read from the policy's x/y probabilities: 'argmax' "
                           "(upstream, default), 'window1_legal' (per axis the cell whose 3-cell window holds "
                           "the most probability, only cells the own-half gate accepts) or 'card_prior_legal' "
                           "(legal cell maximising p_y*p_x*prior(cell|card)**beta, prior = where top-ladder Hog 2.6 "
                           "players put that card); card/delay/gates unchanged")
  parser.add_argument("--placement-prior", type=Path, default=None,
                      help="placement prior JSON for --position-decode card_prior_legal "
                           "(default ios/placement_prior_royale_hog26_v1.json)")
  parser.add_argument("--placement-prior-beta", type=float, default=2.0,
                      help="prior exponent for card_prior_legal (offline best 2.0)")
  parser.add_argument("--author-full-elixir-release", action="store_true",
                      help="cancel over-bound waiting at full elixir as in author eval; retain all other gates")
  parser.add_argument("--elixir-release-threshold", type=int, choices=(9, 10), default=10,
                      help="opt-in release threshold; only active with --author-full-elixir-release")
  parser.add_argument("--wda-url", default="http://127.0.0.1:8100")
  parser.add_argument("--mjpeg-url", default="http://127.0.0.1:9100")
  parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
  parser.add_argument("--checkpoints-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT)
  parser.add_argument("--paddleocr-root", type=Path, default=DEFAULT_PADDLEOCR_ROOT)
  parser.add_argument("--policy-dir", type=Path, default=None)
  parser.add_argument("--policy-backend", choices=POLICY_BACKEND_CHOICES, default="starformer",
                      help="'starformer' (default, unchanged) or 'event': the event policy of CR re/event_policy "
                           "(ios/event_policy_backend.py); same suggestion contract and the same gates")
  parser.add_argument("--event-card-ckpt", type=Path, default=DEFAULT_EVENT_CARD_CKPT)
  parser.add_argument("--event-timing-ckpt", type=Path, default=DEFAULT_EVENT_TIMING_CKPT)
  parser.add_argument("--event-tau", type=float, default=DEFAULT_EVENT_TAU,
                      help="play when P(play in the next 0.5 s) >= this (frozen value 0.1256)")
  parser.add_argument("--event-opp-plays", choices=("detector", "detector+presence", "none"), default="detector",
                      help="event backend: opponent plays from the unit detector (default), the detector plus a "
                           "fallback that also reports enemy units that are on screen but were never confirmed as "
                           "a play (event_policy_backend.OppFeed), or none at all")
  parser.add_argument("--event-opp-detector", choices=EVENT_OPP_DETECTOR_CHOICES, default="v2",
                      help="event backend: opponent-play detector.  v2 (default, unchanged) and v3 read the tracked "
                           "units; raw feeds the post-NMS detector boxes of every frame (with the deploy clocks) "
                           "to --event-opp-raw-impl (ios/opp_raw_iface.py)")
  parser.add_argument("--event-opp-raw-impl", default=None,
                      help="with --event-opp-detector raw: name in opp_raw_iface.RAW_DETECTORS "
                           "(default opp_raw_iface.DEFAULT_RAW_DETECTOR, the v4 clock stand-in)")
  parser.add_argument("--event-arena-looks", action="store_true",
                      help="event backend: also run the unit detector on the frames read while one of our own plays "
                           "is being verified, so opponent plays made in those 2-4 s are not missed (read only)")
  parser.add_argument("--event-threat-shield", action="store_true",
                      help="event backend: while an enemy push is on our half, play the best defender from hand at "
                           "the threat (ios/threat_shield.py) instead of the model's card; off by default")
  # Opt-in play pipeline (2026-11-16, ios/pending_play_live.py); all off by default.
  parser.add_argument("--nonblocking-confirmation", action="store_true",
                      help="no blocking verification loop after a play: later ticks prove it (SENT -> ACCEPTED -> "
                           "SETTLED, rotation proof still mandatory, any failure stops the run); the next play waits "
                           "for SETTLED unless --early-play-proof / --pipelined-plays; needs --policy-backend event "
                           "and --fast-hand-confirmation")
  parser.add_argument("--early-play-proof", action="store_true",
                      help="with --nonblocking-confirmation: the next play may be sent once outstanding plays are "
                           "ACCEPTED (slot empty x2, elixir consistent); the rotation proof is still required")
  parser.add_argument("--pipelined-plays", action="store_true",
                      help="with --nonblocking-confirmation: a second play may be sent while the first is only SENT "
                           "(needs the projected Next known and a plausible elixir reading; at most two unsettled)")
  parser.add_argument("--pending-min-interval", type=float, default=None,
                      help="with --nonblocking-confirmation: minimum seconds from the END of one gesture to the next "
                           "(default 0.5, allowed [0.5, 5.0])")
  parser.add_argument("--merged-play-gesture", choices=("two_touch", "drag"), default=None,
                      help="with --nonblocking-confirmation: send the play as one POST /actions gesture (two touches "
                           "or a card-to-cell drag) instead of two taps with a checked frame between them; 'drag' is "
                           "EXPERIMENTAL (a lagging frame can show the slot empty mid-drag; evidence then waits a 0.25 s "
                           "stream-lag margin that has not been measured on the phone)")
  parser.add_argument("--policy-epoch", type=int, default=3)
  parser.add_argument("--rtg", type=float, default=3.0)
  parser.add_argument("--torch-device", choices=("auto", "cpu", "mps"), default="auto")
  parser.add_argument("--home-proof", type=Path, default=DEFAULT_HOME_PROOF)
  parser.add_argument("--menu-proof", type=Path, default=DEFAULT_MENU_PROOF)
  parser.add_argument("--modal-proof", type=Path, default=DEFAULT_MODAL_PROOF)
  parser.add_argument("--warmup-image", type=Path, default=DEFAULT_WARMUP_IMAGE)
  parser.add_argument("--result-proof", type=Path, default=DEFAULT_RESULT_PROOF)
  return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
  args = build_parser().parse_args(argv)
  if not 1 <= args.max_actions <= 50:
    raise ValueError("--max-actions must be in [1, 50]")
  if not 5 <= args.max_seconds <= MAX_RUN_SECONDS:
    raise ValueError(f"--max-seconds must be in [5, {MAX_RUN_SECONDS:.0f}]")
  if not 1 <= args.decision_stride <= 5:
    raise ValueError("--decision-stride must be in [1, 5]")
  if (not math.isfinite(args.max_frame_age_seconds) or
      not .2 <= args.max_frame_age_seconds <= 2.0):
    raise ValueError("--max-frame-age-seconds must be finite and in [0.2, 2.0]")
  if not math.isfinite(args.rtg) or not 1 <= args.rtg <= 20:
    raise ValueError("--rtg must be finite and in [1, 20]")
  if args.mjpeg_url not in {"http://127.0.0.1:9100", "http://localhost:9100"}:
    raise ValueError("--mjpeg-url is restricted to localhost:9100")
  for name in (
    "source_root", "checkpoints_root", "paddleocr_root", "home_proof",
    "menu_proof", "modal_proof", "warmup_image", "result_proof",
  ):
    value = getattr(args, name)
    if value is not None:
      setattr(args, name, value.expanduser().resolve())
  args.policy_dir = (
    args.policy_dir.expanduser().resolve()
    if args.policy_dir is not None
    else args.checkpoints_root / DEFAULT_POLICY_RELATIVE
  )
  if args.event_arena_looks and args.policy_backend != "event":
    raise ValueError("--event-arena-looks needs --policy-backend event")
  if args.event_threat_shield and args.policy_backend != "event":
    raise ValueError("--event-threat-shield needs --policy-backend event")
  if args.event_opp_detector != "v2" or args.event_opp_raw_impl is not None:     # opt-in only
    if args.policy_backend != "event":
      raise ValueError("--event-opp-detector / --event-opp-raw-impl need --policy-backend event")
    if args.event_opp_plays == "none":
      raise ValueError("--event-opp-detector needs opponent plays from the detector (not --event-opp-plays none)")
    if args.event_opp_raw_impl is not None and args.event_opp_detector != "raw":
      raise ValueError("--event-opp-raw-impl needs --event-opp-detector raw")
    if args.event_opp_detector == "raw":
      import opp_raw_iface
      if args.event_opp_raw_impl is None:
        args.event_opp_raw_impl = opp_raw_iface.DEFAULT_RAW_DETECTOR
      if args.event_opp_raw_impl not in opp_raw_iface.RAW_DETECTORS:
        raise ValueError(f"--event-opp-raw-impl must be one of {sorted(opp_raw_iface.RAW_DETECTORS)}")
      if args.event_opp_plays != "detector":
        raise ValueError("--event-opp-detector raw was not validated together with --event-opp-plays "
                         + args.event_opp_plays)
      if args.event_arena_looks:
        raise ValueError("--event-opp-detector raw was not validated together with --event-arena-looks")
  pipeline_flags = [flag for flag, on in (
    ("--nonblocking-confirmation", args.nonblocking_confirmation),
    ("--early-play-proof", args.early_play_proof),
    ("--pipelined-plays", args.pipelined_plays),
    ("--pending-min-interval", args.pending_min_interval is not None),
    ("--merged-play-gesture", args.merged_play_gesture is not None),
  ) if on]
  if pipeline_flags:
    if args.policy_backend != "event" or not args.fast_hand_confirmation:
      raise ValueError(", ".join(pipeline_flags) + " need --policy-backend event and --fast-hand-confirmation")
    if not args.nonblocking_confirmation:
      raise ValueError(", ".join(pipeline_flags) + " need --nonblocking-confirmation")
    if args.event_arena_looks:
      raise ValueError("--event-arena-looks cannot be combined with --nonblocking-confirmation")
    if args.pending_min_interval is not None and (
        not math.isfinite(args.pending_min_interval) or not 0.5 <= args.pending_min_interval <= 5.0):
      raise ValueError("--pending-min-interval must be in [0.5, 5.0]")
  if args.policy_backend == "event":
    incompatible = [flag for flag, on in (
      ("--position-decode", args.position_decode != "argmax"),
      ("--author-full-elixir-release", args.author_full_elixir_release),
      ("--threat-release", args.threat_release is not None),
      ("--spell-targeting", args.spell_targeting is not None),
      ("--policy-prefix-buckets", args.policy_prefix_buckets),
      ("--policy-frame-cache", args.policy_frame_cache),
    ) if on]
    if incompatible:
      raise ValueError("--policy-backend event was not validated together with " + ", ".join(incompatible))
    if not math.isfinite(args.event_tau) or not 0.01 <= args.event_tau <= 0.99:
      raise ValueError("--event-tau must be in [0.01, 0.99]")
    for name in ("event_card_ckpt", "event_timing_ckpt"):
      value = getattr(args, name).expanduser().resolve()
      if not value.is_file():
        raise FileNotFoundError(f"event policy checkpoint not found: {value}")
      setattr(args, name, value)
  args.output_dir = (
    args.output_dir.expanduser().resolve() if args.output_dir is not None
    else _default_output_dir()
  )
  return args


def run(args: argparse.Namespace) -> int:
  os.environ.setdefault("JAX_PLATFORMS", "cpu")
  os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
  os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
  os.environ.setdefault("MPLBACKEND", "Agg")
  os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/katacr-live-mpl")
  os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/katacr-live-cache")
  os.environ.setdefault("YOLO_CONFIG_DIR", "/private/tmp/katacr-live-yolo")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)
  os.environ["KATACR_CONTROL"] = "none"
  os.environ["KATACR_TAP_MODE"] = "dry"

  args.output_dir.mkdir(parents=True, exist_ok=False)
  summary_path = args.output_dir / "summary.json"
  summary: Dict[str, Any] = {
    "schema": SUMMARY_SCHEMA,
    "status": "initializing",
    "live_input_enabled": bool(args.live),
    "max_actions": args.max_actions,
    "max_seconds": args.max_seconds,
    "allow_full_arena": args.allow_full_arena,
    "max_frame_age_seconds": args.max_frame_age_seconds,
    "policy_prefix_buckets": args.policy_prefix_buckets,
    "fast_hand_confirmation": args.fast_hand_confirmation,
    "policy_frame_cache": args.policy_frame_cache,
    "history_include_stale_frames": args.history_include_stale_frames,
    "max_predicted_delay": args.max_predicted_delay,
    "position_decode": args.position_decode,
    "policy_backend": args.policy_backend,
    "event_arena_looks": bool(args.event_arena_looks),
    "event_policy": ({"card_ckpt": str(args.event_card_ckpt), "card_sha256": _sha256_file(args.event_card_ckpt),
                      "timing_ckpt": str(args.event_timing_ckpt), "timing_sha256": _sha256_file(args.event_timing_ckpt),
                      "tau": args.event_tau, "opp_plays": args.event_opp_plays,
                      "threat_shield": bool(args.event_threat_shield)}
                     if args.policy_backend == "event" else None),
    "placement_prior": (str(args.placement_prior) if args.placement_prior else "default")
                       if args.position_decode == "card_prior_legal" else None,
    "placement_prior_beta": args.placement_prior_beta if args.position_decode == "card_prior_legal" else None,
    "timer_ocr_schedule": args.timer_ocr_schedule,
    "enemy_half_target_cards": sorted(ENEMY_HALF_TARGET_CARDS),
    "author_full_elixir_release": args.author_full_elixir_release,
    "elixir_release_threshold": args.elixir_release_threshold,
    "reward_mode": "fixed_zero_rtg_target_no_live_tower_hp_ocr",
    "started_at": datetime.now(timezone.utc).isoformat(),
  }
  if getattr(args, "nonblocking_confirmation", False):   # opt-in only: the default summary keeps its keys
    summary["play_pipeline"] = {
      "nonblocking_confirmation": True, "early_play_proof": bool(args.early_play_proof),
      "pipelined_plays": bool(args.pipelined_plays),
      "pending_min_interval": 0.5 if args.pending_min_interval is None else args.pending_min_interval,
      "merged_play_gesture": args.merged_play_gesture,
    }
  if summary["event_policy"] is not None and args.event_opp_detector != "v2":   # opt-in only: default keys kept
    summary["event_policy"]["opp_detector"] = args.event_opp_detector
    summary["event_policy"]["opp_raw_impl"] = args.event_opp_raw_impl
  _atomic_json(summary_path, summary)
  client = RestrictedWDAClient(args.wda_url)
  source = None
  try:
    client.status()
    client.session()
    _assert_clash_foreground(client, "startup")
    classifier = NavigationClassifier(args.home_proof, args.menu_proof, args.modal_proof)
    navigator = NavigationController(client, classifier, args.output_dir / "navigation")
    with LiveModelRuntime(
      source_root=args.source_root,
      checkpoint_root=args.checkpoints_root,
      paddleocr_root=args.paddleocr_root,
      policy_dir=args.policy_dir,
      policy_epoch=args.policy_epoch,
      rtg=args.rtg,
      torch_device=args.torch_device,
      decision_stride=args.decision_stride,
      policy_prefix_buckets=args.policy_prefix_buckets,
      fast_hand_confirmation=args.fast_hand_confirmation,
      policy_frame_cache=args.policy_frame_cache,
      timer_ocr_schedule=args.timer_ocr_schedule,
      hand_art_veto=args.hand_art_veto,
      next_card_deduction=args.next_card_deduction,
      unit_postprocess=args.unit_postprocess,
      spell_targeting=args.spell_targeting,
      threat_release=args.threat_release,
      policy_backend=args.policy_backend,
      event_arena_looks=args.event_arena_looks,
      event_policy=({"card_ckpt": args.event_card_ckpt, "timing_ckpt": args.event_timing_ckpt,
                     "tau": args.event_tau, "allow_full_arena": args.allow_full_arena,
                     "opp_plays": args.event_opp_plays, "threat_shield": bool(args.event_threat_shield),
                     "opp_detector": args.event_opp_detector, "opp_raw_impl": args.event_opp_raw_impl}
                    if args.policy_backend == "event" else None),
    ) as runtime:
      modal_frame, modal_match = navigator.reach_modal(allow_input=args.live)
      warmup = cv2.imread(str(args.warmup_image), cv2.IMREAD_COLOR)
      if warmup is None:
        raise FileNotFoundError(f"warmup battle image is unreadable: {args.warmup_image}")
      summary["model_prewarm"] = runtime.prewarm(warmup)
      summary["navigation"] = navigator.events
      _atomic_json(summary_path, summary)
      if not args.live:
        summary.update(
          status="dry_run_ready",
          current_state=modal_match.state.value,
          finished_at=datetime.now(timezone.utc).isoformat(),
        )
        _atomic_json(summary_path, summary)
        print(json.dumps(_jsonable(summary), ensure_ascii=False, indent=2))
        return 0

      modal_receipt = navigator.enter_match(
        modal_frame, modal_match, args.output_dir / "modal_receipt", allow_input=True
      )
      modal_sha = _sha256_file(modal_receipt)
      summary["modal_receipt"] = str(modal_receipt)
      summary["modal_receipt_sha256"] = modal_sha

      source = shadow.ReadOnlyMjpegSource(args.mjpeg_url, read_timeout=3.0)
      time.sleep(1.75)
      _last_ocr_frame, confirmation = confirm_trainer_once(
        source, runtime, args.output_dir
      )
      runtime.reset_episode(episode_id=modal_sha)
      initial_tick = _next_ready_tick(
        source, runtime, evidence_dir=args.output_dir / "preflight_evidence"
      )
      episode_evidence = args.output_dir / "episode_ready.png"
      _save_image(episode_evidence, initial_tick.captured.image)
      trainer_event = _build_trainer_event(
        confirmation=confirmation,
        tick=initial_tick,
        modal_receipt_sha256=modal_sha,
        evidence_path=episode_evidence,
      )
      episode_path = one_action.produce_episode_receipt(
        modal_receipt_path=modal_receipt,
        trainer_event=trainer_event,
        trainer_event_base=args.output_dir,
        output_dir=args.output_dir / "episode",
      )
      if args.allow_full_arena:
        # This opt-in is accepted only after the strongest available gate:
        # verified modal receipt, two-frame Trainer identity, foreground app,
        # valid timer/hand/elixir and bound episode evidence.
        episode_payload = json.loads(episode_path.read_text(encoding="utf-8"))
        episode_payload["allow_full_arena"] = True
        episode_payload["full_arena_gate"] = "training_camp_strong/v1"
        _atomic_json(episode_path, episode_payload)
      # Produce-then-hash: every live suggestion is bound to this exact file.
      episode_sha = _sha256_file(episode_path)
      summary.update(
        trainer_confirmation={
          "confirmation_frames": confirmation["confirmation_frames"],
          "trainer_evidence_streak": confirmation["trainer_evidence_streak"],
          "trainer_texts": trainer_event["trainer_texts"],
        },
        episode_receipt=str(episode_path),
        episode_receipt_sha256=episode_sha,
      )
      result_proof = _read_result_proof(args.result_proof)
      ratio = shadow.supported_ratio(initial_tick.captured.image)
      if ratio is None:
        raise LiveGateRejected("episode-ready frame has an unsupported ratio")
      guard = BattleContinuityGuard(
        initial_tick.captured.image, ratio, result_proof,
        max_frame_age_seconds=args.max_frame_age_seconds,
      )
      feedback = ActualActionFeedback(runtime.aligner)
      loop = ResidentBattleLoop(
        client=client,
        source=source,
        runtime=runtime,
        feedback=feedback,
        guard=guard,
        modal_receipt_sha256=modal_sha,
        episode_receipt_sha256=episode_sha,
        output_dir=args.output_dir,
        max_actions=args.max_actions,
        max_seconds=args.max_seconds,
        decision_stride=args.decision_stride,
        allow_full_arena=args.allow_full_arena,
        max_frame_age_seconds=args.max_frame_age_seconds,
        author_full_elixir_release=args.author_full_elixir_release,
        elixir_release_threshold=args.elixir_release_threshold,
        history_include_stale_frames=args.history_include_stale_frames,
        max_predicted_delay=args.max_predicted_delay,
        position_decode=args.position_decode,
        placement_prior_path=args.placement_prior,
        placement_prior_beta=args.placement_prior_beta,
        **({"nonblocking_confirmation": True, "early_play_proof": bool(args.early_play_proof),
            "pipelined_plays": bool(args.pipelined_plays), "pending_min_interval": args.pending_min_interval,
            "merged_play_gesture": args.merged_play_gesture}
           if getattr(args, "nonblocking_confirmation", False) else {}),
      )
      live_result = loop.run(initial_tick)
      goal_reached = live_result["actions"] >= args.max_actions
      summary.update(
        status="passed" if goal_reached else "incomplete",
        live_result=live_result,
        timer_schedule_stats=dict(runtime.timer_schedule_stats),
        actual_action_feedback=feedback.events,
        finished_at=datetime.now(timezone.utc).isoformat(),
      )
      _atomic_json(summary_path, summary)
      print(json.dumps(_jsonable(summary), ensure_ascii=False, indent=2))
      return 0 if goal_reached else 2
  except BaseException as exc:
    summary.update(
      status="failed_closed",
      error_type=type(exc).__name__,
      error=str(exc),
      finished_at=datetime.now(timezone.utc).isoformat(),
    )
    _atomic_json(summary_path, summary)
    raise
  finally:
    os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)
    os.environ["KATACR_CONTROL"] = "none"
    os.environ["KATACR_TAP_MODE"] = "dry"
    if source is not None:
      source.close()
    try:
      client.delete_session()
    except BaseException:
      pass


def main(argv: Optional[Sequence[str]] = None) -> int:
  try:
    return run(parse_args(argv))
  except Exception as exc:
    print(json.dumps({
      "status": "failed_closed", "error_type": type(exc).__name__, "error": str(exc)
    }, ensure_ascii=False, indent=2))
    return 2


if __name__ == "__main__":
  raise SystemExit(main())
