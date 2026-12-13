"""Per-frame perception records for the offline benchmark (no phone, no network).

Two extraction passes, both writing to the local (non-synced) cache:

* ``hand``  -- the live hand reader (author ``CardClassifier`` + this project's
  ``KnownDeckCardCorrector``) on every frame: strict result and reason, raw
  per-slot labels/probabilities over the known deck + ``empty``, cost-badge
  probabilities.  Cheap (~5 ms/frame); also used by the hand variants.
* ``full``  -- the live runner's exact SARBuilder configuration
  (``KataCRRuntimePatches`` + ``configure_sar_runtime``, own-action rediscovery
  and deploy-label OCR disabled, as ``LiveModelRuntime``) at a live-like
  cadence.  Records timer/elixir/cards, raw YOLO boxes with track ids (copied
  before StateBuilder edits them), every fused policy unit with the track ids
  and raw class/side of its body and bars plus the health-bar colour, and the
  per-stage wall times.  Measure-only wrappers; outputs are unchanged.

Frames: user HDR recordings from ``perception_frame_cache.py``; read-only
MJPEG recorder parts are read directly.  All model code runs in this process
only; the KataCR checkout and the weights are not modified.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

IOS = Path(__file__).resolve().parent


def offline_environment() -> None:
  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry",
                    MPLCONFIGDIR="/private/tmp/katacr-perception-bench-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)

  def refuse(*_a, **_k):
    raise OSError("offline perception benchmark forbids network/device access")
  socket.socket.connect = refuse
  socket.create_connection = refuse
  if str(IOS) not in sys.path:
    sys.path.insert(0, str(IOS))


# ---- frame sources ------------------------------------------------------
def cached_frames(cache: Path, wall0: float, wall1: float, every: int = 1) -> Iterator[Tuple[float, Any]]:
  import cv2
  rows = [json.loads(line) for line in (cache / "index.jsonl").open()]
  rows = [r for r in rows if wall0 <= r["wall"] <= wall1]
  for i, row in enumerate(rows):
    if i % every:
      continue
    image = cv2.imread(str(cache / "frames" / row["file"]), cv2.IMREAD_COLOR)
    if image is None:
      raise RuntimeError(f"unreadable cached frame {row['file']}")
    yield row["wall"], image


def mjpeg_frames(dirs: Sequence[str], wall0: float, wall1: float, *, fps: float, every: int = 1):
  from recorded_frames import mjpeg_frames as read
  for i, (pts, image) in enumerate(read(dirs, fps=fps, start=wall0, end=wall1)):
    if i % every:
      continue
    yield pts, image


# ---- hand reader --------------------------------------------------------
class HandReader:
  def __init__(self):
    offline_environment()
    import training_camp_shadow as shadow
    shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
    from katacr.classification.predict import CardClassifier
    from katacr.classification.elixir.predict import ElixirClassifier
    from katacr.build_dataset.utils.split_part import process_part
    self.shadow = shadow
    self.process_part = process_part
    card = CardClassifier(shadow.DEFAULT_CHECKPOINT_ROOT / "CardClassification-checkpoints")
    cost = ElixirClassifier(shadow.DEFAULT_CHECKPOINT_ROOT / "ElixirClassification-checkpoints")
    self.corrector = shadow.KnownDeckCardCorrector(card, cost)
    self.deck = list(self.corrector.deck)

  def read(self, image) -> Dict[str, Any]:
    import numpy as np
    part3 = self.process_part(image, 3)
    started = time.perf_counter()
    cards = self.corrector.process_part3(part3, pil=False)
    ms = (time.perf_counter() - started) * 1000.0
    d = self.corrector.last_diagnostics
    deck_probs, raw_labels, empty_probs = self.corrector._card_probabilities(part3, False)
    cost_probs = self.corrector._cost_probabilities(part3, False)
    raw_argmax = np.argmax(np.concatenate((deck_probs, empty_probs[:, None]), axis=1), axis=1)
    return {
      "accepted": bool(d.get("accepted")), "reason": d.get("reason"),
      "cards": list(cards) if d.get("accepted") else None,
      "best_cards": d.get("cards") or d.get("raw_assigned_cards"),
      "score_margin": d.get("score_margin"), "hand_score_margin": d.get("hand_score_margin"),
      "hand_costs": d.get("hand_costs"), "hand_cost_confidence": d.get("hand_cost_confidence"),
      "raw_labels": list(raw_labels),
      "slot_argmax": [("empty" if int(i) == len(self.deck) else self.deck[int(i)]) for i in raw_argmax],
      "deck_probs": deck_probs.round(5).tolist(), "empty_probs": empty_probs.round(5).tolist(),
      "cost_probs": cost_probs.round(5).tolist(), "ms": ms,
    }


def run_hand(frames: Iterator[Tuple[float, Any]], out_path: Path, meta: Dict[str, Any]) -> int:
  reader = HandReader()
  n = 0
  with out_path.open("x") as out:
    out.write(json.dumps({"meta": {**meta, "deck": reader.deck, "phone_used": False}}) + "\n")
    for wall, image in frames:
      row = reader.read(image)
      row["wall"] = wall
      out.write(json.dumps(row) + "\n")
      n += 1
  return n


# ---- full live-configured SAR ------------------------------------------
def bar_colour(crop) -> Optional[Dict[str, float]]:
  """Fraction of saturated red vs blue pixels in an RGB health-bar crop."""
  import numpy as np
  if crop is None:
    return None
  a = np.asarray(crop)
  if a.ndim != 3 or a.shape[0] == 0 or a.shape[1] == 0:
    return None
  rgb = a[..., :3].astype(np.float32)
  r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
  sat = rgb.max(-1) - rgb.min(-1)
  red = (r > g + 40) & (r > b + 40) & (sat > 60)
  blue = (b > r + 40) & (b > g - 10) & (sat > 60)
  n = float(r.size)
  return {"red": float(red.sum() / n), "blue": float(blue.sum() / n),
          "mean_rgb": [float(v) for v in rgb.reshape(-1, 3).mean(0)]}


class FullSarRecorder:
  """Live-configured SARBuilder + measure-only hooks."""

  def __init__(self, torch_device: str = "auto"):
    offline_environment()
    import numpy as np
    import training_camp_live as live
    self.np = np
    self.live = live
    live._prepare_full_katacr(live.DEFAULT_SOURCE_ROOT)
    self.patches = live.shadow.KataCRRuntimePatches(live.DEFAULT_CHECKPOINT_ROOT, live.DEFAULT_PADDLEOCR_ROOT)
    self.patches.__enter__()
    from katacr.policy.perceptron.sar_builder import SARBuilder
    from katacr.policy.perceptron import state_builder as sb
    from katacr.constants.label_list import idx2unit
    self.idx2unit = idx2unit
    self.sar = SARBuilder(verbose=False)
    self.runtime_info = live.shadow.configure_sar_runtime(self.sar, torch_device)
    # identical to LiveModelRuntime.__enter__
    self.sar.action_builder._find_action = lambda: None

    def skip_known_deploy_text(_deploy_cards):
      self.sar.state_builder.text_info = np.empty((0, 3), np.int32)
    self.sar.state_builder._find_text_info = skip_known_deploy_text
    self.stage_ms: Dict[str, float] = {}
    vf = self.sar.visual_fusion
    for owner, name, label in ((vf.ocr, "process_part1", "timer_ocr"), (vf.yolo, "infer", "yolo"),
                               (vf.classifier, "process_part3", "cards"), (vf.ocr, "process_part3_elixir", "elixir")):
      self._time(owner, name, label)
    for k, model in enumerate(vf.yolo.models):
      self._time(model, "predict", f"yolo_model{k + 1}")
    self.raw_boxes = None
    original_infer = vf.yolo.infer

    def infer_and_copy(*args, **kwargs):
      result = original_infer(*args, **kwargs)
      self.raw_boxes = np.array(result.get_data(), dtype=np.float64, copy=True)
      return result
    vf.yolo.infer = infer_and_copy
    original_unit_info = sb.BarItem.get_unit_info
    self._restore_unit_info = (sb.BarItem, original_unit_info)

    def unit_info_with_ids(item, verbose=False):
      info = original_unit_info(item, verbose=verbose)
      if info is None:
        return None
      def box(b):
        return None if b is None else {"id": int(b[-4]), "cls": int(b[-2]), "bel": int(b[-1]), "conf": float(b[-3])}
      info = dict(info)
      info["_bench"] = {"body": box(item.body), "bar1": box(item.bar1), "bar_level": box(item.bar_level),
                        "bar2": box(item.bar2), "bar1_colour": bar_colour(info.get("bar1"))}
      return info
    sb.BarItem.get_unit_info = unit_info_with_ids
    for k in ("timer_ocr", "yolo", "cards", "elixir"):
      self.stage_ms.setdefault(k, 0.0)

  def _time(self, owner, name, label):
    original = getattr(owner, name)

    def timed(*args, _original=original, _label=label, **kwargs):
      started = time.perf_counter()
      try:
        return _original(*args, **kwargs)
      finally:
        self.stage_ms[_label] = (time.perf_counter() - started) * 1000.0
    setattr(owner, name, timed)

  def close(self):
    owner, original = self._restore_unit_info
    owner.get_unit_info = original
    self.patches.__exit__(None, None, None)

  def reset(self):
    self.sar.reset()
    self.sar.known_deck_card_corrector.set_expected_hand(None)

  def process(self, image) -> Dict[str, Any]:
    np = self.np
    from policy_unit_filter import filter_policy_units
    self.stage_ms.clear()
    started = time.perf_counter()
    updated = self.sar.update(image)
    perception_ms = (time.perf_counter() - started) * 1000.0
    row: Dict[str, Any] = {"perception_ms": perception_ms}
    if updated is None:
      row["reason"] = "sar_update_none"
      return row
    info, _ = updated
    detections = int(len(info["arena"].get_data()))
    ready, reason = self.live.shadow._frame_readiness(info, detections)
    t1 = time.perf_counter()
    state = self.sar.state_builder.get_state(verbose=False)
    state, unit_filter = filter_policy_units(state, idx2unit=self.idx2unit)
    row["sar_ms"] = (time.perf_counter() - t1) * 1000.0
    cc = info.get("card_correction") or {}
    t = info.get("time")
    units = []
    for u in state["unit_infos"]:
      xy = u.get("xy")
      units.append({"cls": None if u.get("cls") is None else int(u["cls"]),
                    "bel": None if u.get("bel") is None else int(u["bel"]),
                    "xy": None if xy is None else [round(float(v), 3) for v in xy],
                    "has_bar1": u.get("bar1") is not None, **(u.get("_bench") or {})})
    boxes = self.raw_boxes if self.raw_boxes is not None else np.zeros((0, 8))
    row.update(
      ready=bool(ready), reason=reason,
      time=None if t is None or not np.isfinite(t) else int(t),
      elixir=info.get("elixir"), cards=list(info.get("cards") or []),
      card_reason=cc.get("reason"), card_accepted=bool(cc.get("accepted")),
      raw_boxes=[[round(float(v), 2) for v in b] for b in boxes],
      units=units, unit_filter_excluded=unit_filter.get("excluded_unit_count"),
      stage_ms=dict(self.stage_ms),
    )
    return row


def run_full(segments: Sequence[Tuple[str, Iterator[Tuple[float, Any]]]], out_path: Path,
             meta: Dict[str, Any]) -> int:
  """``segments``: (name, frames); the tracker/builders reset per segment."""
  rec = FullSarRecorder()
  n = 0
  try:
    with out_path.open("x") as out:
      out.write(json.dumps({"meta": {**meta, "runtime": {k: rec.runtime_info.get(k) for k in (
        "torch_device", "known_deck", "card_profile_sha256", "yolo_models")}, "phone_used": False}}) + "\n")
      for name, frames in segments:
        rec.reset()
        for wall, image in frames:
          row = rec.process(image)
          row.update(segment=name, wall=wall)
          out.write(json.dumps(row, default=float) + "\n")
          n += 1
          if n % 200 == 0:
            print(json.dumps({"segment": name, "frames": n}), flush=True)
  finally:
    rec.close()
  return n
