"""Second policy backend for the live runner: the event policy of ``CR re/event_policy``.

The StARformer backend (``training_camp_shadow.PolicyRuntime``) reads perception frames.  This backend instead keeps
a list of PLAYS of both sides (our own confirmed plays are exact; the opponent's come from the unit detections via
``OppPlayDetectorV2``) and asks the frozen event policy "play or wait, which card, which cell".

It implements the same surface the runtime already uses (``reset_episode``, ``add_observation``, ``replace_action``,
``history_steps``, ``suggest``), so every gate between a suggestion and a tap stays exactly as it is: a suggestion
is ``{"slot": 1..4, "x": 0..17, "y": 0..31, "delay": 0, ...}`` and "wait" is ``None``.  Nothing here touches the
device; it is opt-in (``--policy-backend event``) and the default backend is unchanged.

Grid: 18 x 32 cells, y = 0 opponent king row, y = 31 our king row (same as the runner and the event policy).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

GRID_W, GRID_H = 18, 32
DEFAULT_EVENT_POLICY_ROOT = Path(__file__).resolve().parents[2] / "event_policy"


class GameClock:
  """Match time with sub-second resolution from the integer on-screen timer and the capture clock.

  The timer shows floor(t).  For every frame, capture_clock - timer is an upper bound of the offset between the two
  clocks, tight just after the timer ticks; the running minimum is the estimate.  Until the timer has been seen to
  tick once the estimate can be up to one second late."""

  def __init__(self):
    self.offset: Optional[float] = None

  def reset(self) -> None:
    self.offset = None

  def observe(self, captured_monotonic: float, timer_seconds: int) -> float:
    bound = float(captured_monotonic) - float(timer_seconds)
    self.offset = bound if self.offset is None else min(self.offset, bound)
    return self.game_time(captured_monotonic)

  def game_time(self, monotonic: float) -> float:
    if self.offset is None:
      raise RuntimeError("game clock has not observed a frame yet")
    return max(0.0, float(monotonic) - self.offset)


def _opp_features():
  here = Path(__file__).resolve().parent
  for p in (here, here / "server_training"):
    if str(p) not in sys.path:
      sys.path.insert(0, str(p))
  import opp_features as of
  return of


def make_opp_detector(unit_list: Sequence[str], version: int = 2):
  """OppPlayDetectorV2 that also reports WHERE the played unit was first seen.  ``version=3``: the same on
  ``OppPlayDetectorV3`` (opt-in ``--event-opp-detector v3``); the default 2 is unchanged."""
  of = _opp_features()
  base = {2: of.OppPlayDetectorV2, 3: of.OppPlayDetectorV3}[int(version)]

  class OppPlayDetectorXY(base):
    def __init__(self, names):
      super().__init__(names)
      self._first_xy: Dict[tuple, Any] = {}       # (track start time, card of the unit) -> first seen cell
      self.plays_xy: List[tuple] = []

    def _new_track(self, c, p, t, i, present, spawned_by, tracks, own):
      tr = super()._new_track(c, p, t, i, present, spawned_by, tracks, own)
      if p is not None:
        self._first_xy.setdefault((float(t), self._card(self.names[c])), np.array(p, np.float32).copy())
      return tr

    def _emit(self, out, t0, card):
      n = len(out)
      super()._emit(out, t0, card)
      if len(out) > n:
        xy = self._first_xy.get((float(t0), card))
        if xy is None:                            # cards named after a group (Goblin Barrel / Gang, Barbarian Barrel)
          xy = next((v for (ts, _c), v in self._first_xy.items() if ts == float(t0)), None)
        self.plays_xy.append((float(t0), card, None if xy is None else (float(xy[0]), float(xy[1]))))

    def update(self, t, cls, bel, xy=None):
      self.plays_xy = []
      super().update(t, cls, bel, xy)
      self._first_xy = {k: v for k, v in self._first_xy.items() if t - k[0] <= 10.0}
      return list(self.plays_xy)

  return OppPlayDetectorXY(list(unit_list))


class OppFeed:
  """Opponent plays for the event policy: the detector's confirmed plays plus, optionally, a presence fallback.

  The detector is precision-minded (three sightings, the unit must first be seen on the enemy half, ...).  The live
  loop only looks at the arena about 1.4 times per second and not at all while one of our own plays is being
  verified, so many plays never get confirmed: in the 2026-11-13 Training Camp games the policy knew 5-12 opponent
  plays per game, believed the opponent sat at full elixir and held its own elixir while a Giant push was on screen.

  Fallback: an enemy troop / building that IS on screen must have been played.  When a card becomes visible (after
  ``gap_s`` unseen), stays for ``hits`` looks and no play of that card was reported within ``same_play_s``, a play is
  reported at the time and cell where it was first seen.  Cards seen on fewer than ``min_frames`` looks in the whole
  game are ignored (mis-recognitions).  Causal: nothing is taken back, and a later detector confirmation of the
  same play is dropped."""

  def __init__(self, unit_list, *, presence: bool = False, hits: int = 2, gap_s: float = 5.0, min_frames: int = 3,
               same_play_s: float = 5.0, version: int = 2):
    self.det = make_opp_detector(unit_list, version=version)
    import opp_features as of
    self.of, self.names = of, list(unit_list)
    self.presence, self.hits, self.gap_s, self.min_frames, self.same_play_s = bool(presence), hits, gap_s, min_frames, same_play_s
    self.episodes: Dict[str, list] = {}           # card -> [first seen, last seen, looks, reported, first cell]
    self.total: Dict[str, int] = {}
    self.reported: Dict[str, List[float]] = {}
    self.sources = {"detector": 0, "presence": 0, "duplicate_dropped": 0}

  def _same_play(self, card: str, t0: float) -> bool:
    return any(abs(t0 - t) <= self.same_play_s for t in self.reported.get(card, ()))

  def update(self, t, cls, bel, xy=None):
    out = []
    for t0, card, pos in self.det.update(t, cls, bel, xy):
      if self.presence and self._same_play(card, t0):
        self.sources["duplicate_dropped"] += 1
        continue
      out.append((t0, card, pos)); self.reported.setdefault(card, []).append(t0); self.sources["detector"] += 1
    if not self.presence or xy is None:
      return out
    of, names = self.of, self.names
    visible: Dict[str, list] = {}
    for j in range(len(cls)):
      if bel[j] != 1 or not 0 <= cls[j] < len(names):
        continue
      name = names[cls[j]]
      if not of.playable(name) or name in of.V2_NEVER_PLAY or (name in of.U and of.U[name][0] == "s"):
        continue
      visible.setdefault(of.card_of(name), []).append(xy[j])
    for card, pts in visible.items():
      self.total[card] = self.total.get(card, 0) + 1
      e = self.episodes.get(card)
      if e is None or t - e[1] > self.gap_s:
        e = self.episodes[card] = [t, t, 0, False, np.mean(np.asarray(pts, np.float32), 0)]
      e[1] = t; e[2] += 1
      if not e[3] and e[2] >= self.hits and (self.total[card] >= self.min_frames or card in self.reported):
        e[3] = True
        if not self._same_play(card, e[0]):
          out.append((float(e[0]), card, (float(e[4][0]), float(e[4][1]))))
          self.reported.setdefault(card, []).append(float(e[0])); self.sources["presence"] += 1
    return out


class EventPolicyBackend:
  """Adapter between the live runtime and ``event_policy.live_policy.EventPolicyLive``."""

  event_backend = True

  def __init__(self, policy: Any, *, opp_detector: Any = None, min_own_y: int = 17,
               enemy_half_cards: Sequence[str] = ("fireball",), allow_full_arena: bool = False,
               threat_shield: Optional[Any] = None, unit_names: Optional[Sequence[str]] = None):
    self.policy = policy
    # opt-in (--event-threat-shield): threat_shield.ThreatShield; None = the model alone, exactly as before
    self.threat_shield = threat_shield
    self.unit_names = None if unit_names is None else list(unit_names)
    self.opp_detector_factory: Optional[Callable[[], Any]] = None
    self.opp_detector = opp_detector
    self.min_own_y = int(min_own_y)
    self.enemy_half_cards = frozenset(enemy_half_cards)
    self.allow_full_arena = bool(allow_full_arena)
    self.clock = GameClock()
    self._steps = 0
    self._tick: Optional[Dict[str, Any]] = None
    self.last_decision: Optional[Dict[str, Any]] = None
    self.own_plays: List[tuple] = []
    self.opp_plays: List[tuple] = []
    # opt-in --event-opp-detector raw (opp_raw_iface): fed with the post-NMS boxes of every frame; None = off
    self.raw_opp_detector: Any = None
    self.raw_opp_detector_factory: Optional[Callable[[], Any]] = None
    self.raw_detector_name: Optional[str] = None
    self._raw_tracked: Optional[tuple] = None
    # raw mode only: own taps SENT but not yet confirmed, (gesture-end monotonic, card, x, y); see note_sent_own_play
    self.raw_sent_own: List[tuple] = []
    self.raw_stats = {"frames": 0, "no_clock": 0, "no_boxes": 0, "events": 0, "bad_events": 0,
                      "update_ms_total": 0.0, "update_ms_max": 0.0}

  # ---- construction from files (kept out of __init__ so tests can inject a fake policy)
  @classmethod
  def load(cls, card_ckpt: Path, timing_ckpt: Path, tau: float, *, unit_list: Sequence[str], device: str = "cpu",
           root: Path = DEFAULT_EVENT_POLICY_ROOT, **kw) -> "EventPolicyBackend":
    if str(root) not in sys.path:
      sys.path.insert(0, str(root))
    from live_policy import EventPolicyLive
    use_detector = bool(kw.pop("use_opp_detector", True))
    presence = bool(kw.pop("presence_fallback", False))
    version = str(kw.pop("opp_detector_version", "v2"))         # opt-in --event-opp-detector; "v2" = unchanged
    raw_name = kw.pop("raw_detector", None)
    if version not in ("v2", "v3", "raw"):
      raise ValueError(f"unknown opponent detector {version!r}")
    if version != "v2" and not use_detector:
      raise ValueError(f"opponent detector {version!r} needs opponent plays from the detector")
    if version == "raw" and presence:
      raise ValueError("the raw opponent detector was not validated together with the presence fallback")
    if raw_name is not None and version != "raw":
      raise ValueError("a raw detector name needs opponent detector 'raw'")
    if bool(kw.pop("threat_shield", False)):     # opt-in --event-threat-shield
      from threat_shield import ThreatShield
      kw["threat_shield"], kw["unit_names"] = ThreatShield(), list(unit_list)
    backend = cls(EventPolicyLive(str(card_ckpt), str(timing_ckpt), float(tau), device=device), **kw)
    if use_detector and version == "raw":          # opt-in: post-NMS boxes of every frame (opp_raw_iface)
      import opp_raw_iface as ori
      name = ori.DEFAULT_RAW_DETECTOR if raw_name is None else str(raw_name)
      ori.make_raw_detector(name, unit_list)       # fail at load time on an unknown / broken entry
      backend.raw_detector_name = name
      backend.raw_opp_detector_factory = lambda: ori.make_raw_detector(name, unit_list)
      backend.raw_opp_detector = backend.raw_opp_detector_factory()
    elif use_detector:                             # False: the policy only ever hears about our own plays
      v = 3 if version == "v3" else 2
      backend.opp_detector_factory = ((lambda: OppFeed(unit_list, presence=True, version=v)) if presence
                                      else (lambda: make_opp_detector(unit_list, version=v)))
      backend.opp_detector = backend.opp_detector_factory()
    return backend

  # ---- PolicyRuntime surface
  @property
  def history_steps(self) -> int:
    return self._steps

  def reset_episode(self) -> None:
    self.policy.reset()
    self.clock.reset()
    self._steps = 0
    self._tick = None
    self.last_decision = None
    self.own_plays, self.opp_plays = [], []
    if self.opp_detector_factory is not None:
      self.opp_detector = self.opp_detector_factory()
    if self.raw_opp_detector_factory is not None:  # opt-in raw mode only
      self.raw_opp_detector = self.raw_opp_detector_factory()
      self._raw_tracked = None
      self.raw_sent_own = []
    if self.threat_shield is not None:
      self.threat_shield.reset()

  def add_observation(self, state: Any, previous_action: Any, reward: Any) -> int:
    self._steps += 1
    return self._steps

  def replace_action(self, index: int, action: Any) -> None:    # frame-history repair of the StARformer: not needed
    return None

  # ---- event bookkeeping
  def observe_tick(self, info: Dict[str, Any], state: Dict[str, Any], captured_monotonic: float) -> None:
    """Called once per usable perception frame, before ``suggest``."""
    game_t = self.clock.observe(captured_monotonic, int(info["time"]))
    cards = [str(c) for c in info["cards"]]                       # [next, h1, h2, h3, h4]
    self._tick = {"t": game_t, "next": cards[0], "hand": cards[1:5], "elixir": int(info["elixir"])}
    if self.opp_detector is not None:
      cls, bel, xy = [], [], []
      for u in state.get("unit_infos") or ():
        p = u.get("xy")
        if p is None or len(p) != 2 or u.get("cls") is None:
          continue
        cls.append(int(u["cls"])); bel.append(1 if int(u["bel"]) == 1 else 0); xy.append([float(p[0]), float(p[1])])
      plays = self.opp_detector.update(game_t, np.array(cls, np.int64), np.array(bel, np.int64),
                                       np.array(xy, np.float32).reshape(-1, 2))
      for t0, card, pos in plays:
        x, y = (8.5, 8.0) if pos is None else pos
        x, y = int(np.clip(x, 0, GRID_W - 1)), int(np.clip(y, 0, GRID_H - 1))
        self.policy.opp_play(t0, card, x, y)
        self.opp_plays.append((t0, card, x, y))
    if self.threat_shield is not None:              # opt-in: this tick's enemy units + persistence counts
      self.threat_shield.observe(self._enemy_units(state), game_t)
    if self.raw_opp_detector is not None and getattr(self.raw_opp_detector, "wants_tracked", False):
      self._raw_tracked = (float(captured_monotonic), self._tracked_arrays(state))   # opt-in raw mode only

  @staticmethod
  def _tracked_arrays(state: Dict[str, Any]) -> tuple:
    """cls, bel, xy of the tracked units of a tick (the same selection observe_tick feeds the V2 detector)."""
    cls, bel, xy = [], [], []
    for u in state.get("unit_infos") or ():
      p = u.get("xy")
      if p is None or len(p) != 2 or u.get("cls") is None:
        continue
      cls.append(int(u["cls"])); bel.append(1 if int(u["bel"]) == 1 else 0); xy.append([float(p[0]), float(p[1])])
    return np.array(cls, np.int64), np.array(bel, np.int64), np.array(xy, np.float32).reshape(-1, 2)

  def observe_raw_frame(self, boxes: Any, captured_monotonic: float) -> int:
    """Opt-in raw mode (``--event-opp-detector raw``): the post-NMS boxes of one perceived frame (``raw_box_tap``,
    rows x1, y1, x2, y2, conf, cls, bel) go to the raw detector (``opp_raw_iface`` interface) together with our
    confirmed plays; its events are forwarded exactly like the V2 detector's.  Called after ``observe_tick`` of the
    same frame (when there is one), so the clock already includes this frame's timer.  Returns the number of plays."""
    det = self.raw_opp_detector
    if det is None:
      return 0
    st = self.raw_stats
    tracked = None
    if self._raw_tracked is not None:
      mono, arrays = self._raw_tracked
      self._raw_tracked = None
      if mono == float(captured_monotonic):
        tracked = arrays
    if boxes is None:
      st["no_boxes"] += 1
      return 0
    if self.clock.offset is None:
      st["no_clock"] += 1
      return 0
    import opp_raw_iface as ori
    game_t = self.clock.game_time(captured_monotonic)
    cls, bel, conf, xyxy = ori.frame_arrays(boxes)
    own = tuple(self.own_plays)
    if self.raw_sent_own:                          # + taps sent but not confirmed yet (same clock, gesture end)
      own = tuple(sorted(own + tuple((self.clock.game_time(m), c, x, y) for m, c, x, y in self.raw_sent_own),
                         key=lambda o: o[0]))
    started = time.perf_counter()
    if getattr(det, "wants_tracked", False):
      events = det.update(game_t, cls, bel, conf, xyxy, own, tracked=tracked)
    else:
      events = det.update(game_t, cls, bel, conf, xyxy, own)
    ms = (time.perf_counter() - started) * 1000.0
    st["frames"] += 1
    st["update_ms_total"] += ms
    st["update_ms_max"] = max(st["update_ms_max"], ms)
    n = 0
    for ev in events or ():
      if not ori.valid_event(ev, game_t):
        st["bad_events"] += 1
        continue
      t0, card, pos = ev
      x, y = (8.5, 8.0) if pos is None else pos
      x, y = int(np.clip(x, 0, GRID_W - 1)), int(np.clip(y, 0, GRID_H - 1))
      self.policy.opp_play(float(t0), card, x, y)
      self.opp_plays.append((float(t0), card, x, y))
      n += 1
    st["events"] += n
    return n

  def _enemy_units(self, state: Dict[str, Any]) -> List[tuple]:
    """Enemy-labelled units of this tick as (class name, x, y); the shield drops towers, spells and own-deck cards."""
    names = self.unit_names or ()
    out = []
    for u in state.get("unit_infos") or ():
      p = u.get("xy")
      if p is None or len(p) != 2 or u.get("cls") is None or int(u.get("bel", 0)) != 1:
        continue
      c = int(u["cls"])
      if 0 <= c < len(names):
        out.append((str(names[c]), float(p[0]), float(p[1])))
    return out

  def observe_boxes(self, boxes: Any, names: Sequence[str], captured_monotonic: float, *, own_cards: Sequence[str] = (),
                    min_conf: float = 0.5, arena_origin=(4.0, 82.0), cell_px=(570.0 / 18, 802.0 / 32)) -> int:
    """Arena-only look between decision frames (e.g. while one of our own plays is being verified): raw detector
    rows ``x0, y0, x1, y1, track, conf, cls, bel`` feed the opponent-play feed, nothing else.  Raw rows have not
    been through the side corrections of the full pipeline, so enemy-labelled units of our OWN deck cards are
    ignored here.  Returns the number of opponent plays this look produced."""
    if self.opp_detector is None or self.clock.offset is None:
      return 0
    game_t = self.clock.game_time(captured_monotonic)
    own = set(own_cards)
    card_of = _opp_features().card_of
    cls, bel, xy = [], [], []
    for row in np.asarray(boxes, np.float32).reshape(-1, 8):
      c, b = int(row[6]), int(row[7])
      if row[5] < min_conf or not 0 <= c < len(names):
        continue
      if b == 1 and card_of(names[c]) in own:
        continue
      cls.append(c); bel.append(1 if b == 1 else 0)
      xy.append([((row[0] + row[2]) / 2 - arena_origin[0]) / cell_px[0], (row[3] - arena_origin[1]) / cell_px[1]])
    plays = self.opp_detector.update(game_t, np.array(cls, np.int64), np.array(bel, np.int64),
                                     np.array(xy, np.float32).reshape(-1, 2))
    for t0, card, pos in plays:
      x, y = (8.5, 8.0) if pos is None else pos
      x, y = int(np.clip(x, 0, GRID_W - 1)), int(np.clip(y, 0, GRID_H - 1))
      self.policy.opp_play(t0, card, x, y)
      self.opp_plays.append((t0, card, x, y))
    self.arena_only_looks = getattr(self, "arena_only_looks", 0) + 1
    return len(plays)

  def note_own_play(self, card: str, xy: Sequence[int], placed_monotonic: float) -> None:
    t = self.clock.game_time(placed_monotonic)
    self.policy.own_play(t, str(card), int(xy[0]), int(xy[1]))
    self.own_plays.append((t, str(card), int(xy[0]), int(xy[1])))
    if self.raw_sent_own:                          # raw mode only: the sent entry is now a confirmed play
      key = (float(placed_monotonic), str(card), int(xy[0]), int(xy[1]))
      self.raw_sent_own = [e for e in self.raw_sent_own if e != key]

  def note_sent_own_play(self, card: str, xy: Sequence[int], gesture_end_monotonic: float) -> None:
    """Opt-in raw mode only: our tap was SENT (end of the gesture) but is not confirmed yet.  Until it is confirmed
    (``note_own_play`` with the same gesture-end time, card and cell) it is passed to the raw detector as an own
    play, so our own deploy clock / unit, which appear ~1 s after the tap, are not reported as the opponent's.  The
    policy does not hear about it.  An entry of a play that is never confirmed is kept: every such case stops the
    run (blocking: LiveGateRejected "did not confirm the model placement"), and a short false exclusion is cheaper
    than reporting our card as an opponent play."""
    if self.raw_opp_detector_factory is None or self.clock.offset is None:
      return
    key = (float(gesture_end_monotonic), str(card), int(xy[0]), int(xy[1]))
    if key not in self.raw_sent_own:
      self.raw_sent_own.append(key)

  # ---- decision
  def _legal(self, card: str) -> np.ndarray:
    mask = np.ones((GRID_H, GRID_W), bool)
    if not self.allow_full_arena and card not in self.enemy_half_cards:
      mask[: self.min_own_y] = False
    return mask

  def suggest(self) -> Optional[Dict[str, Any]]:
    if self._tick is None:
      return None
    tk = self._tick
    # opt-in --nonblocking-confirmation: hand slots (1..4) whose play is not settled yet; empty = unchanged call
    blocked = tuple(getattr(self, "blocked_slots", ()) or ())
    extra = {"blocked": [slot - 1 for slot in blocked]} if blocked else {}
    d = self.policy.decide(tk["t"], tk["hand"], tk["next"], elixir=tk["elixir"], legal=self._legal, **extra)
    self.last_decision = {k: d.get(k) for k in ("t", "p_play", "tau", "play", "card", "x", "y", "reason", "top_card",
                                                "card_probs", "e_opp", "history")}
    if blocked:
      self.last_decision["blocked_slots"] = list(blocked)
    if self.threat_shield is not None:
      return self._shielded(d, tk)
    if not d.get("play"):
      return None
    slot = int(d["slot_index"]) + 1                                # info["cards"][slot] is that hand card
    x, y = int(d["x"]), int(d["y"])
    probs = [float(d["card_probs"][c]) for c in tk["hand"]]
    return {
      "slot": slot, "x": x, "y": y, "delay": 0, "safe_own_half": y >= 16,
      "confidence": {"slot": probs[slot - 1], "x": float(d["x_probabilities"][x]), "y": float(d["y_probabilities"][y]),
                     "delay": float(d["p_play"])},
      "spatial_statistics": {"x_probabilities": list(d["x_probabilities"]), "y_probabilities": list(d["y_probabilities"]),
                             "slot_probabilities": probs},
      "event_policy": dict(self.last_decision),
      "history_steps": self._steps,
    }

  def _shielded(self, d: Dict[str, Any], tk: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Opt-in threat shield on top of the model decision ``d`` (already logged in last_decision).
    play -> that card / cell even if the model said wait; wait_for -> None; pass / inactive -> the model unchanged."""
    probs = d.get("card_probs") or {}
    sd = self.threat_shield.decide(tk["hand"], tk["elixir"], probs, tk["t"])
    if sd["kind"] == "play":
      card, x, y = sd["card"], int(sd["x"]), int(sd["y"])
      if card not in tk["hand"] or not (0 <= x < GRID_W and 0 <= y < GRID_H) or not bool(self._legal(card)[y, x]):
        sd = dict(sd, kind="pass", reason="illegal_cell_" + str(sd.get("reason")))
      elif tk["hand"].index(card) + 1 in tuple(getattr(self, "blocked_slots", ()) or ()):
        sd = dict(sd, kind="pass", reason="blocked_slot_" + str(sd.get("reason")))    # opt-in non-blocking only
    summary = {k: sd.get(k) for k in ("kind", "card", "x", "y", "value", "lane", "lead", "lead_bt", "scores",
                                      "eligible", "reason", "threat_cards")}
    self.last_decision["threat_shield"] = summary
    if sd["kind"] == "wait_for":
      return None
    if sd["kind"] != "play":
      return self._model_suggestion(d, tk)
    slot = tk["hand"].index(card) + 1
    hand_probs = [float(probs.get(c, 0.0)) for c in tk["hand"]]
    xp, yp = d.get("x_probabilities"), d.get("y_probabilities")
    if xp is None or yp is None:                                   # the model had no cell (e.g. nothing affordable)
      xp = [1.0 if i == x else 0.0 for i in range(GRID_W)]
      yp = [1.0 if i == y else 0.0 for i in range(GRID_H)]
    return {
      "slot": slot, "x": x, "y": y, "delay": 0, "safe_own_half": y >= 16,
      "confidence": {"slot": hand_probs[slot - 1], "x": float(xp[x]), "y": float(yp[y]), "delay": float(d["p_play"])},
      "spatial_statistics": {"x_probabilities": list(xp), "y_probabilities": list(yp), "slot_probabilities": hand_probs},
      "event_policy": dict(self.last_decision),
      "history_steps": self._steps,
      "threat_shield": dict(summary, model_play=bool(d.get("play")), model_card=d.get("card")),
    }

  def _model_suggestion(self, d: Dict[str, Any], tk: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The model's own suggestion (same construction as in ``suggest``)."""
    if not d.get("play"):
      return None
    slot = int(d["slot_index"]) + 1
    x, y = int(d["x"]), int(d["y"])
    probs = [float(d["card_probs"][c]) for c in tk["hand"]]
    return {
      "slot": slot, "x": x, "y": y, "delay": 0, "safe_own_half": y >= 16,
      "confidence": {"slot": probs[slot - 1], "x": float(d["x_probabilities"][x]), "y": float(d["y_probabilities"][y]),
                     "delay": float(d["p_play"])},
      "spatial_statistics": {"x_probabilities": list(d["x_probabilities"]), "y_probabilities": list(d["y_probabilities"]),
                             "slot_probabilities": probs},
      "event_policy": dict(self.last_decision),
      "history_steps": self._steps,
    }

  def event_prewarm(self) -> bool:
    """One forward pass on an empty history so the first live decision is not the slow one."""
    self.policy.reset()
    d = self.policy.decide(30.0, ["cannon", "hog-rider", "ice-golem", "the-log"], "fireball", elixir=6, legal=self._legal)
    self.policy.reset()
    return isinstance(d, dict) and "p_play" in d
