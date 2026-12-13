"""Read-only tap on KataCR's post-NMS detector boxes (opt-in ``--event-opp-detector raw``, 2026-11-19).

``ComboDetector.infer`` (``katacr/yolov8/combo_detect.py:55-74``) runs both YOLO models, concatenates their boxes,
applies the combo NMS (line 66-67) and builds ``self.result = CRResults(x, path="", names=idx2unit, boxes=preds)``
(line 69) before ByteTrack rewrites the result.  ``preds`` is the only place the raw post-NMS boxes exist, so the
tap replaces the name ``CRResults`` inside the ``combo_detect`` module by a function that copies ``boxes`` and then
calls the real ``CRResults`` with the unchanged arguments (the returned object is the original class).  It records
only while ``infer`` of the ONE tapped detector instance is running (instance-level ``infer`` wrapper), so nothing
else that builds a ``CRResults`` is affected.  No KataCR file is edited, no extra inference is run, the boxes handed
to the tracker are the same tensor object, and a failure while copying is counted and swallowed (the frame then
simply has no raw boxes).  ``uninstall()`` restores both names.

Each ``infer`` leaves ``(N, 7) float32`` rows ``x1, y1, x2, y2, conf, cls, bel`` (arena-crop pixels 576 x 896,
KataCR unit index, 0 ours / 1 enemy) for ``take()``; ``take()`` returns them once and then None, so boxes of one
frame are never reused for another.
"""
from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np

_MARK = "_katacr_raw_box_tap"


class RawBoxTap:
  def __init__(self, detector: Any, combo_module: Any = None):
    if combo_module is None:
      from katacr.yolov8 import combo_detect as combo_module
    if getattr(combo_module.CRResults, _MARK, False):
      raise RuntimeError("a RawBoxTap is already installed on katacr.yolov8.combo_detect")
    self.detector, self.module = detector, combo_module
    self._orig_results = combo_module.CRResults
    self._instance_infer = "infer" in vars(detector)
    self._orig_infer = detector.infer
    self._armed = False
    self._seen = False
    self._last: Optional[np.ndarray] = None
    self.stats = {"infer_calls": 0, "captured": 0, "missing": 0, "errors": 0, "taken": 0,
                  "capture_ms_total": 0.0, "capture_ms_max": 0.0}
    tap, orig_results, orig_infer = self, self._orig_results, self._orig_infer

    def results(*args, **kwargs):
      if tap._armed and not tap._seen:
        tap._seen = True
        tap._record(kwargs.get("boxes", args[3] if len(args) > 3 else None))
      return orig_results(*args, **kwargs)

    setattr(results, _MARK, True)

    def infer(*args, **kwargs):
      tap.stats["infer_calls"] += 1
      tap._last, tap._seen, tap._armed = None, False, True
      try:
        return orig_infer(*args, **kwargs)
      finally:
        tap._armed = False

    combo_module.CRResults = results
    detector.infer = infer
    self.installed = True

  def _record(self, boxes: Any) -> None:
    started = time.perf_counter()
    try:
      if boxes is None:
        self.stats["missing"] += 1
        return
      b = boxes.detach() if hasattr(boxes, "detach") else boxes
      if hasattr(b, "cpu"):
        b = b.cpu().numpy()
      self._last = np.array(b, np.float32, copy=True).reshape(-1, 7)
      self.stats["captured"] += 1
    except Exception:                                # never let the tap change the perception result
      self._last = None
      self.stats["errors"] += 1
    finally:
      ms = (time.perf_counter() - started) * 1000.0
      self.stats["capture_ms_total"] += ms
      self.stats["capture_ms_max"] = max(self.stats["capture_ms_max"], ms)

  def take(self) -> Optional[np.ndarray]:
    """The boxes of the last ``infer`` (once), else None."""
    out, self._last = self._last, None
    if out is not None:
      self.stats["taken"] += 1
    return out

  def uninstall(self) -> None:
    if not getattr(self, "installed", False):
      return
    self.module.CRResults = self._orig_results
    if self._instance_infer:
      self.detector.infer = self._orig_infer
    else:
      try:
        del self.detector.infer
      except AttributeError:
        pass
    self.installed = False
