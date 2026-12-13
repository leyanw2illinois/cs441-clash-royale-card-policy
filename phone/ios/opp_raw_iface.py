"""Raw-box opponent-play detector interface of the event backend (opt-in ``--event-opp-detector raw``, 2026-11-19).

The default live path feeds ``OppPlayDetectorV2`` with the ByteTrack-tracked units only.  In raw mode the runtime
captures, for every perceived frame, the boxes that KataCR's ``ComboDetector.infer`` produced right after its combo
NMS (``katacr/yolov8/combo_detect.py:66-67``, captured by ``raw_box_tap.RawBoxTap`` without any extra inference) and
hands them to a detector object with this interface:

    det = make_raw_detector(name, unit_list)          # name: a key of RAW_DETECTORS
    events = det.update(t, cls, bel, conf, xyxy, own_plays)
    # events: list of (t0, card, pos)  -- exactly what the backend consumes from OppPlayDetectorV2 today:
    #   t0   float, match seconds on the same clock as ``t`` (when the play happened / was first seen), t0 <= t
    #   card str, base card name as the event policy knows it ("hog-rider", "spear-goblins", "goblin-gang", ...)
    #   pos  (x, y) floats in GRID CELLS (see below) of the play, or None (the backend then uses (8.5, 8.0))
    # The backend clips pos to the grid, rounds down to int and calls policy.opp_play(t0, card, x, y).

Arguments of ``update`` (one call per perceived frame, in capture order; frames with zero boxes are still passed):
  t         float, match seconds = ``EventPolicyBackend.clock.game_time(captured_monotonic)``: the backend's
            ``GameClock`` (on-screen integer timer + capture clock, sub-second, running-min offset).  This is the
            FRAME / SCREEN clock: an opponent unit and its deploy clock appear on it ~1.4 s after the RoyaleAPI replay
            time of the play (memory note 2026-11-17), our own elixir drop ~0.35 s after.  It is the same clock as
            ``own_plays`` times, as the t0 of the events and as every decision of the policy.  Non-decreasing.
  cls       int64 (N,)  KataCR unit index (``katacr.constants.label_list.unit_list``; includes the ``clock`` class).
  bel       int64 (N,)  belonging as the detector printed it: 0 = ours, 1 = enemy (raw, no side corrections).
  conf      float32 (N,) detector confidence, all > 0.1 (``ComboDetector.conf`` with ByteTrack).
  xyxy      float32 (N,4) box corners x1, y1, x2, y2 in PIXELS of the 576 x 896 arena crop (the image the detector
            sees, ``process_part(image, 2)``; x right, y down) -- the same numbers as columns x1..y2 of the offline
            ``rawboxes.npz`` dumps (rows with orig_kept_combo = 1).  Rows are in the NMS output order (conf desc).
  own_plays tuple of (t_tap, card, x, y), sorted by t_tap: every own play of this episode the runtime has confirmed
            so far (``EventPolicyBackend.own_plays``) PLUS the taps already sent but not confirmed yet
            (``note_sent_own_play``; the card and cell the bot chose), t_tap = the backend-clock time of the end
            of our tap gesture, x, y = the int grid cell we tapped.  Our own deploy clock appears ~1.0 s after
            t_tap.  (The non-blocking pipeline confirms -- note_own_play -- already at the end of the gesture.)

Grid cells: 18 x 32, x right, y down, y = 0 at the opponent king row (same grid as the runner and the event policy).
``OppPlayDetectorV4.update`` (``server_training/opp_clock.py``) works in grid cells of the BOX CENTRE:
``centre_cells(xyxy)`` below gives exactly that (bit-identical to KataCR ``pixel2cell`` of the centre and to the
``cell_x, cell_y`` columns of ``rawboxes.npz``, which ``run_v4.py`` fed to V4).  Its ``own_plays`` are deploy-clock
times; ``V4RawAdapter`` therefore shifts our tap times by ``OWN_TAP_TO_CLOCK_S``.

Optional extension: a detector class with ``wants_tracked = True`` also gets ``tracked=(cls, bel, xy)`` -- the
tracker's unit list of the same frame (``state["unit_infos"]``, xy in cells as the V2 path uses) -- on frames the
runtime found ready, and ``tracked=None`` on the other frames.  Detectors without that attribute never see it.

Registered detectors (``--event-opp-detector raw --event-opp-raw-impl NAME``; the runner needs no change for a new one):
  v4_clock / v4_full  opp_clock.OppPlayDetectorV4 (stand-in, own tap times + OWN_TAP_TO_CLOCK_S)
  v5 / v51            opp_v5.OppPlayDetectorV5 / opp_v51.OppPlayDetectorV51 (2026-11-19; v51 = the one chosen for
                      live).  Same input frame as V4 (centre cells), own plays = EXACT tap time, unshifted.  Their rows
                      (t_seen, card, x, y) become (t_seen, card, (x, y)): t_seen = clock onset / first box = the time
                      of the play, exactly what the V2 path passes to ``policy.opp_play`` (its first-seen time, not the
                      confirmation time); "known" is implicit = the frame the event is returned on.  A V5 correction
                      (``det.events[i]["replaces"]``) comes back as a normal row with the original t_seen and is
                      forwarded like any other row (as the offline V5 streams / policy evaluation treat it): the
                      earlier, wrongly named row stays in the policy's history.  Card names are the event policy's
                      card table (opp_v51.POLICY_CARDS = frozen pre_v3 vocabulary, checked in tests).
Pure numpy; no device access.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
SERVER_TRAINING = HERE / "server_training"

# KataCR katacr/policy/perceptron/utils.py: xyxy_grids = (4, 82, 574, 884), cell_size = ((574-4)/18, (884-82)/32)
GRID_ORIGIN_PX = (4, 82)
CELL_SIZE_PX = np.array([(574 - 4) / 18, (884 - 82) / 32])
ARENA_CROP_PX = (576, 896)                        # width, height of the arena part the detector sees
# tap -> own deploy clock on the frame clock: unit + clock ~1.37 s and elixir drop ~0.35 s after the replay time
# (own plays, 8 recorded games, memory note 2026-11-17)
OWN_TAP_TO_CLOCK_S = 1.0


def centre_cells(xyxy: Any) -> np.ndarray:
  """(N,4) arena-crop pixel boxes -> (N,2) float32 grid cells of the box centre (KataCR pixel2cell)."""
  a = np.asarray(xyxy, np.float32).reshape(-1, 4)
  cen = np.stack([(a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2], 1)
  return ((cen - np.asarray(GRID_ORIGIN_PX)) / CELL_SIZE_PX).astype(np.float32)


def _server_class(module: str, name: str):
  """Import ``name`` from ``ios/server_training/<module>.py`` (opp_features / opp_clock live there)."""
  for p in (HERE, SERVER_TRAINING):
    if str(p) not in sys.path:
      sys.path.insert(0, str(p))
  return getattr(importlib.import_module(module), name)


class V4RawAdapter:
  """Stand-in until V5 exists: ``opp_clock.OppPlayDetectorV4`` (frozen 2026-11-17 DEFAULTS) on this interface."""

  wants_tracked = True                            # v4 spell fallback (OppPlayDetectorV3) runs on the tracked units

  def __init__(self, unit_list: Sequence[str], variant: str = "clock", own_shift_s: float = OWN_TAP_TO_CLOCK_S, **params):
    self.det = _server_class("opp_clock", "OppPlayDetectorV4")(list(unit_list), variant=variant, **params)
    self.own_shift_s = float(own_shift_s)

  def update(self, t, cls, bel, conf, xyxy, own_plays=(), tracked=None):
    own = [(float(o[0]) + self.own_shift_s, o[1], o[2], o[3]) for o in own_plays]
    rows = self.det.update(float(t), cls, bel, conf, centre_cells(xyxy), own_plays=own, tracked=tracked)
    return [(float(ts), str(card), (float(x), float(y))) for ts, card, x, y in rows]


class CellsRawAdapter:
  """Thin adapter for detectors with V5's signature ``update(t, cls, bel, conf, xy, own_plays) -> [(t_seen, card,
  x, y)]`` (xy = centre cells; own_plays = (t_tap, card, x, y), tap time unshifted)."""

  def __init__(self, det: Any, own_shift_s: float = 0.0):
    self.det, self.own_shift_s = det, float(own_shift_s)

  def update(self, t, cls, bel, conf, xyxy, own_plays=()):
    own = [(float(o[0]) + self.own_shift_s, o[1], o[2], o[3]) for o in own_plays] if self.own_shift_s else list(own_plays)
    rows = self.det.update(float(t), cls, bel, conf, centre_cells(xyxy), own_plays=own)
    return [(float(ts), str(card), (float(x), float(y))) for ts, card, x, y in rows]


# name -> factory(unit_list).  One line per detector.
RAW_DETECTORS: Dict[str, Callable[[Sequence[str]], Any]] = {
  "v4_clock": lambda names: V4RawAdapter(names, variant="clock"),
  "v4_full": lambda names: V4RawAdapter(names, variant="full"),
  "v5": lambda names: CellsRawAdapter(_server_class("opp_v5", "OppPlayDetectorV5")(names)),
  "v51": lambda names: CellsRawAdapter(_server_class("opp_v51", "OppPlayDetectorV51")(names)),
  # lazy: opp_v52.py is imported only when this entry is selected (fails then, at load time, if the file is absent)
  "v52": lambda names: CellsRawAdapter(_server_class("opp_v52", "OppPlayDetectorV52")(names)),
}
DEFAULT_RAW_DETECTOR = "v4_clock"


def make_raw_detector(name: str, unit_list: Sequence[str]) -> Any:
  if name not in RAW_DETECTORS:
    raise ValueError(f"unknown raw opponent detector {name!r}; known: {sorted(RAW_DETECTORS)}")
  det = RAW_DETECTORS[name](list(unit_list))
  if not callable(getattr(det, "update", None)):
    raise TypeError(f"raw opponent detector {name!r} has no update()")
  return det


def frame_arrays(boxes: Any):
  """Raw (N,7) rows x1, y1, x2, y2, conf, cls, bel (the post-NMS tensor layout) -> cls, bel, conf, xyxy."""
  b = np.asarray(boxes, np.float32).reshape(-1, 7)
  return b[:, 5].astype(np.int64), b[:, 6].astype(np.int64), b[:, 4].copy(), b[:, :4].copy()


def valid_event(ev: Any, t: float) -> bool:
  """An event the backend may forward: (t0 finite, <= t + 1e-6; card non-empty str; pos None or 2 finite floats)."""
  try:
    t0, card, pos = ev
    if not isinstance(card, str) or not card or not np.isfinite(float(t0)) or float(t0) > float(t) + 1e-6:
      return False
    if pos is not None:
      x, y = pos
      return bool(np.isfinite(float(x)) and np.isfinite(float(y)))
    return True
  except (TypeError, ValueError):
    return False
