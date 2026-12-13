"""Ground truth and weak constraints for the offline perception benchmark.

Pure Python + numpy (no models, phone or network).  Three data families:

* ``U`` -- the user's 8 recorded games with RoyaleAPI replay truth
  (``build_replay_dataset.py`` episodes: per-frame wall clock, the replay-driven
  8-card cycle hand, both players' plays with time and cell).
* ``B`` -- the bot's own October read-only MJPEG recordings, paired with the
  live run that played them; between two bot plays the hand cannot change.
* ``L`` -- November live Training Camp runs (``events.jsonl`` + ``.log``).

The split is fixed here, before any measurement, and never tuned: holdout
games/runs are only used for the final report.
"""
from __future__ import annotations

import bisect
import io
import json
import lzma
import math
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

IOS = Path(__file__).resolve().parent
PROJECT = IOS.parent
WORKSPACE = PROJECT.parent
TEST_OUT = IOS / "test_out"
DATASET = TEST_OUT / "dataset_20261107"
REPLAYS = WORKSPACE / "royaleapi_replays_UR9QUY0YQ_20261107.json"
PHONE_DATA = Path("/Users/leyanwang/tools/KataCR-phone-data")
DEFAULT_CACHE = Path("/Users/leyanwang/tools/KataCR-perception-cache/20261108")

# ---- fixed split (decided before the baseline was computed) -------------
U_GAMES = {
  # episode stem -> (split, source)
  "00GYYPUY2LRC_Atlas": ("dev", "rec2"),
  "00YYYY9QPUPV_mnr.silva": ("dev", "mjpeg_demo"),
  "00YYYY9RLGGV_pompas": ("dev", "rec2"),
  "00YYYY9RYPJU__EDO_": ("dev", "rec2"),
  "089Y9898YYQY_Steve-Stranger": ("dev", "rec2"),
  "09QPPRV99YVL_GoatedDude67": ("dev", "rec1"),
  "08PY92C2CQGP_Nicolas": ("holdout", "rec1"),
  "00YYYY9R99J0_chinoantraxzzz": ("holdout", "rec2"),
}
U_SOURCES = {
  "rec1": {"kind": "video", "video": "/Users/leyanwang/Downloads/ScreenRecording_11-07-2026 13-33-39_1.MP4",
           "sdr_white_nits": 203.0, "cache": "frames_rec1", "sar": DATASET / "sar_rec1"},
  "rec2": {"kind": "video", "video": "/Users/leyanwang/Downloads/ScreenRecording_11-07-2026 13-40-56_1.MP4",
           "sdr_white_nits": 203.0, "cache": "frames_rec2", "sar": DATASET / "sar_rec2"},
  "mjpeg_demo": {"kind": "mjpeg", "dirs": [str(PHONE_DATA / "20261107-demo-01"), str(PHONE_DATA / "20261107-demo-02")],
                 "sar": TEST_OUT / "demo_20261107_rec/sar"},
}
B_PAIRS = {
  "20261015-session01": ("dev", TEST_OUT / "phone_collection_20261015/live01"),
  "20261015-session02": ("dev", TEST_OUT / "phone_collection_20261015/live02"),
  "20261015-friendly-zrqquq-01": ("dev", TEST_OUT / "friendly_zrqquq_20261015/run"),
  "20261015-force9-session03": ("holdout", TEST_OUT / "training_camp_force9_20261015_run"),
  # 2026-11-08 Training Camp A/B games (user-authorised), recorded read-only
  # alongside the live run; scored separately, never used for tuning.
  "20261108_pc_off": ("phone_ab", TEST_OUT / "training_camp_live_20261108_pc_off"),
  "20261108_pc_on": ("phone_ab", TEST_OUT / "training_camp_live_20261108_pc_on"),
  "20261108_pc_on2": ("phone_ab", TEST_OUT / "training_camp_live_20261108_pc_on2"),
  "20261108_pc_off2": ("phone_ab", TEST_OUT / "training_camp_live_20261108_pc_off2"),
  # 2026-11-08 night: Training Camp with --hand-art-veto --unit-postprocess
  # anchor_deck --spell-targeting both (user-authorised); scoring only.
  "20261108_sp1": ("phone_spell", TEST_OUT / "training_camp_live_20261108_sp1"),
  "20261108_sp2": ("phone_spell", TEST_OUT / "training_camp_live_20261108_sp2"),
}
L_RUNS = {
  "training_camp_live_20261107_r2": "dev",
  "training_camp_live_20261107_r3c": "dev",
  "training_camp_live_20261107_r4": "dev",
  "training_camp_live_20261108_ft5_off": "dev",
  "training_camp_live_20261108_ft5_on": "holdout",
  "training_camp_live_20261108_pc_off": "phone_ab",
  "training_camp_live_20261108_pc_on": "phone_ab",
  "training_camp_live_20261108_pc_on2": "phone_ab",
  "training_camp_live_20261108_pc_off2": "phone_ab",
  "training_camp_live_20261108_sp1": "phone_spell",
  "training_camp_live_20261108_sp2": "phone_spell",
}

OUR_DECK = ("hog-rider", "musketeer", "cannon", "ice-golem", "ice-spirit", "skeletons", "fireball", "the-log")
OUR_COSTS = {"hog-rider": 4, "musketeer": 4, "cannon": 3, "ice-golem": 2, "ice-spirit": 1,
             "skeletons": 1, "fireball": 4, "the-log": 2}

# Card -> unit classes of the 2024 KataCR detector (first = primary).  Cards
# released after the checkpoint (no label) map to [] and are excluded.
CARD_UNITS: Dict[str, Tuple[str, ...]] = {
  "hog-rider": ("hog-rider",), "musketeer": ("musketeer",), "cannon": ("cannon",),
  "ice-golem": ("ice-golem",),
  "ice-spirit": ("ice-spirit", "ice-spirit-evolution", "ice-spirit-evolution-symbol"),
  "skeletons": ("skeleton", "skeleton-evolution"), "fireball": ("fireball",), "the-log": ("the-log",),
  "elite-barbarians": ("elite-barbarian",), "wizard": ("wizard",), "zap": ("zap", "zap-evolution"),
  "guards": ("guard",), "miner": ("miner", "dirt"), "arrows": ("arrows",), "balloon": ("balloon", "bomb"),
  "giant-skeleton": ("giant-skeleton", "bomb"), "firecracker": ("firecracker", "firecracker-evolution"),
  "little-prince": ("little-prince", "royal-guardian"), "goblin-barrel": ("goblin-barrel", "goblin"),
  "dark-prince": ("dark-prince",), "ronin": (), "giant-snowball": ("giant-snowball",),
  "barbarian-barrel": ("barbarian-barrel", "barbarian"), "bomb-tower": ("bomb-tower", "bomb"),
  "pekka": ("pekka",), "mini-pekka": ("mini-pekka",), "archers": ("archer", "archer-evolution"),
  "mirror": (), "dart-goblin": ("dart-goblin",), "goblin-curse": (),
  "witch": ("witch", "skeleton"), "tombstone": ("tombstone", "skeleton"), "ice-wizard": ("ice-wizard",),
  "vines": (), "knight": ("knight", "knight-evolution"), "graveyard": ("graveyard", "skeleton"),
  "poison": ("poison",), "royal-delivery": ("royal-delivery", "royal-recruit"), "rocket": ("rocket",),
  "electro-spirit": ("electro-spirit",),
  "battle-ram": ("battle-ram", "battle-ram-evolution", "barbarian", "barbarian-evolution"),
  "electro-wizard": ("electro-wizard",), "lumberjack": ("lumberjack", "rage"), "heal-spirit": ("heal-spirit",),
  "furnace": ("furnace", "fire-spirit"), "bandit": ("bandit",),
  "skeleton-barrel": ("skeleton-barrel", "skeleton"), "goblin-gang": ("goblin", "spear-goblin"),
  # other common cards (Training Camp trainers, ladder); no replay truth needed
  "giant": ("giant",), "royal-giant": ("royal-giant", "royal-giant-evolution"), "mega-knight": ("mega-knight",),
  "royal-recruits": ("royal-recruit", "royal-recruit-evolution"), "prince": ("prince",),
  "valkyrie": ("valkyrie", "valkyrie-evolution"), "baby-dragon": ("baby-dragon",), "minions": ("minion",),
  "minion-horde": ("minion",), "mega-minion": ("mega-minion",), "bats": ("bat", "bat-evolution"),
  "barbarians": ("barbarian", "barbarian-evolution"), "golem": ("golem", "golemite"),
  "electro-giant": ("electro-giant",), "goblin-giant": ("goblin-giant", "spear-goblin"),
  "lava-hound": ("lava-hound", "lava-pup"), "sparky": ("sparky",), "x-bow": ("x-bow",), "mortar": ("mortar", "mortar-evolution"),
  "tesla": ("tesla", "tesla-evolution"), "inferno-tower": ("inferno-tower",), "goblin-hut": ("goblin-hut", "spear-goblin"),
  "barbarian-hut": ("barbarian-hut", "barbarian"), "elixir-collector": ("elixir-collector",),
  "executioner": ("executioner", "axe"), "bowler": ("bowler",), "night-witch": ("night-witch", "bat"),
  "electro-dragon": ("electro-dragon",), "inferno-dragon": ("inferno-dragon",), "hunter": ("hunter",),
  "princess": ("princess",), "magic-archer": ("magic-archer",), "royal-hogs": ("royal-hog",),
  "royal-ghost": ("royal-ghost",), "ram-rider": ("ram-rider",), "goblins": ("goblin",), "spear-goblins": ("spear-goblin",),
  "fire-spirit": ("fire-spirit",), "bomber": ("bomber", "bomber-evolution"), "wall-breakers": ("wall-breaker", "wall-breaker-evolution"),
  "skeleton-army": ("skeleton",), "skeleton-dragons": ("skeleton-dragon",), "cannon-cart": ("cannon-cart",),
  "flying-machine": ("flying-machine",), "zappies": ("zappy",), "rascals": ("rascal-boy", "rascal-girl"),
  "battle-healer": ("battle-healer",), "elixir-golem": ("elixir-golem-big", "elixir-golem-mid", "elixir-golem-small"),
  "mother-witch": ("mother-witch",), "fisherman": ("fisherman",), "golden-knight": ("golden-knight",),
  "skeleton-king": ("skeleton-king",), "archer-queen": ("archer-queen",), "mighty-miner": ("mighty-miner",),
  "monk": ("monk",), "phoenix": ("phoenix-big", "phoenix-egg", "phoenix-small"), "goblin-cage": ("goblin-cage", "goblin-brawler"),
  "goblin-drill": ("goblin-drill", "goblin"), "earthquake": ("earthquake",), "lightning": ("lightning",),
  "tornado": ("tornado",), "freeze": ("freeze",), "clone": ("clone",), "rage": ("rage",),
  "three-musketeers": ("musketeer",),
}
SPELL_CARDS = {"fireball", "the-log", "zap", "arrows", "poison", "rocket", "giant-snowball", "barbarian-barrel",
               "goblin-barrel", "graveyard", "royal-delivery", "mirror", "goblin-curse", "vines"}
TOWER_CLASSES = {"king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower"}
NON_UNIT_CLASSES = {"dagger-duchess-tower-bar", "tower-bar", "king-tower-bar", "bar", "bar-level", "clock",
                    "emote", "text", "elixir", "selected", "skeleton-king-bar", "evolution-symbol",
                    "ice-spirit-evolution-symbol"}


def base_card(name: Optional[str]) -> Optional[str]:
  if name is None:
    return None
  name = str(name).strip().casefold()
  for suffix in ("-evolution", "-ev1", "-hero"):
    if name.endswith(suffix):
      name = name[: -len(suffix)]
  return name


def deck_units(deck: Sequence[str]) -> set:
  units = set()
  for card in deck:
    units.update(CARD_UNITS.get(base_card(card), ()))
  return units


def iso(value: str) -> float:
  return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


# ---- user games (U) ------------------------------------------------------
@dataclass
class Play:
  side: str            # "team" | "opponent"
  card: str            # base card name
  wall: float          # registered deploy, wall clock seconds
  t_sec: float
  cell: Optional[Tuple[int, int]]


@dataclass
class UserGame:
  stem: str
  split: str
  source: str
  battle_tag: str
  opponent: str
  team_deck: List[str]
  opponent_deck: List[str]
  offset: float                       # wall = offset + game seconds
  walls: List[float]                  # episode frame wall clocks (5 fps)
  hand_truth: List[Optional[List[str]]]  # replay-driven [next, h1..h4] or None
  plays: List[Play] = field(default_factory=list)
  sar_steps: Optional[list] = None    # aligned original 5 fps SAR steps (baseline outputs)

  def team_plays(self):
    return [p for p in self.plays if p.side == "team"]

  def game_time(self, wall: float) -> float:
    return wall - self.offset

  def hand_at(self, wall: float, tolerance: float = 0.15) -> Optional[List[str]]:
    i = bisect.bisect_left(self.walls, wall)
    best = min((j for j in (i - 1, i) if 0 <= j < len(self.walls)),
               key=lambda j: abs(self.walls[j] - wall), default=None)
    if best is None or abs(self.walls[best] - wall) > tolerance:
      return None
    return self.hand_truth[best]


def _idx2card_from_steps(steps) -> Dict[int, str]:
  out: Dict[int, str] = {}
  for step in steps:
    if step.get("ready") and step.get("cards"):
      for name, index in zip(step["cards"], step["state"]["cards"]):
        out.setdefault(int(index), name)
  return out


def load_episode(path: Path):
  import numpy as np
  return np.load(io.BytesIO(lzma.open(path).read()), allow_pickle=True).item()


def load_user_games(*, with_sar: bool = True, splits: Sequence[str] = ("dev", "holdout")) -> List[UserGame]:
  replays = {b["battle_tag"]: b for b in json.loads(REPLAYS.read_text())["battles"]}
  steps_cache: Dict[str, list] = {}
  games = []
  for stem, (split, source) in U_GAMES.items():
    if split not in splits:
      continue
    ep = load_episode(DATASET / "episodes" / f"{stem}.npy.xz")
    src = U_SOURCES[source]
    if source not in steps_cache:
      steps = pickle.loads((Path(src["sar"]) / "steps.pkl").read_bytes())
      steps.sort(key=lambda s: s["index"])
      steps_cache[source] = steps
    steps = steps_cache[source]
    idx2card = _idx2card_from_steps(steps)
    flags = ep["frame_flags"]
    hands = []
    for flag, state in zip(flags, ep["state"]):
      if flag["cards_source"] == "cycle_sim":
        hands.append([base_card(idx2card[int(c)]) for c in state["cards"]])
      else:
        hands.append(None)
    meta = ep["meta"]
    battle = replays[meta["battle_tag"]]
    offset = float(meta["clock_offset_wall_minus_game"])
    plays = []
    for e in battle["events"]:
      if e.get("card") is None or e.get("is_ability"):
        continue
      cell = None if e.get("cell_x") is None else (int(e["cell_x"]), int(e["cell_y"]))
      plays.append(Play(e["side"], base_card(e["card"]), offset + float(e["t_sec"]), float(e["t_sec"]), cell))
    plays.sort(key=lambda p: p.wall)
    walls = [float(f["wall"]) for f in flags]
    game = UserGame(stem, split, source, meta["battle_tag"], meta["opponent"],
                    list(meta["team_deck"]), list(meta["opponent_deck"]), offset, walls, hands, plays)
    if with_sar:
      game.sar_steps = align_sar_steps(ep, steps)
    games.append(game)
  return games


def align_sar_steps(episode, steps) -> list:
  """The episode is a contiguous slice of the source steps.pkl (same order);
  find it by unit positions and return the aligned original steps."""
  import numpy as np
  first = episode["state"][0]["unit_infos"]
  n = len(episode["state"])
  for i0 in range(len(steps) - n + 1):
    cand = steps[i0]["state"]["unit_infos"]
    if len(cand) != len(first):
      continue
    if all(np.allclose(a["xy"], b["xy"]) for a, b in zip(cand, first)):
      last = steps[i0 + n - 1]["state"]["unit_infos"]
      if len(last) == len(episode["state"][-1]["unit_infos"]):
        return steps[i0:i0 + n]
  raise ValueError("episode does not align with its source SAR steps")


def play_phase(wall: float, team_walls: Sequence[float], *, held_s: float = 2.0, refill_s: float = 1.5) -> str:
  """'refill' after an own play (slot legitimately empty/animating),
  'held' before it (human drag: raised/greyed card), else 'steady'."""
  i = bisect.bisect_right(team_walls, wall)
  if i > 0 and wall - team_walls[i - 1] < refill_s:
    return "refill"
  if i < len(team_walls) and team_walls[i] - wall <= held_s:
    return "held"
  return "steady"


# ---- elixir --------------------------------------------------------------
ELIXIR_RATE_BOUNDARIES = (120.0, 240.0)


def elixir_rate(game_seconds: float) -> float:
  """Elixir per second: single until 2:00 elapsed, double in the last
  regulation minute and the first overtime minute, triple from 4:00 elapsed.
  The 240 s onset was fitted on dev games only (overtime frames consistent:
  64% with double throughout, 81% with triple from 240 s; 180 s / 210 s
  onsets read far too low)."""
  if game_seconds < 120.0:
    return 1.0 / 2.8
  return (2.0 if game_seconds < 240.0 else 3.0) / 2.8


def simulate_elixir(team_plays: Sequence[Play], offset: float, walls: Sequence[float], *,
                    start_elixir: float = 5.0) -> List[float]:
  """Continuous elixir at each wall time from the replay's own plays (costs of
  the known deck).  Values are exact up to the replay/clock alignment."""
  events = sorted((p.t_sec, OUR_COSTS.get(p.card, 0)) for p in team_plays)
  out = []
  e, t, k = float(start_elixir), 0.0, 0
  for wall in walls:
    target = wall - offset
    if target < t:            # walls are sorted; never runs backwards
      out.append(e)
      continue
    while True:
      t_next = events[k][0] if k < len(events) and events[k][0] <= target else target
      # integrate piecewise between rate changes
      while t < t_next:
        step_end = min([t_next] + [b for b in ELIXIR_RATE_BOUNDARIES if b > t])
        e = min(10.0, e + elixir_rate(t) * (step_end - t))
        t = step_end
      if k < len(events) and events[k][0] <= target:
        e = max(0.0, e - events[k][1])
        k += 1
      else:
        break
    out.append(e)
  return out


# ---- timer ---------------------------------------------------------------
def expected_timer(wall: float, offset: float) -> float:
  """Displayed elapsed seconds (OCR convention) at a wall time: the clock fit
  of build_replay_dataset (offset = median(wall - timer - 0.5))."""
  return wall - offset - 0.5


# ---- bot recordings (B) --------------------------------------------------
@dataclass
class BotPlay:
  source_wall: float      # model source frame capture
  place_wall: float       # second tap (card placed)
  confirm_wall: float     # confirmation finished
  card: Optional[str]
  slot: Optional[int]
  cell: Optional[Tuple[int, int]] = None


def load_bot_plays(live_dir: Path) -> Tuple[float, float, List[BotPlay]]:
  events = [json.loads(line) for line in (live_dir / "events.jsonl").open()]
  ticks = [e for e in events if e.get("event") == "decision_tick" and e.get("captured_at")]
  summary = json.loads((live_dir / "summary.json").read_text())
  t0 = iso(ticks[0]["captured_at"])
  t1 = iso(summary["finished_at"]) if summary.get("finished_at") else iso(ticks[-1]["captured_at"])
  plays = []
  for path in sorted(live_dir.glob("action_*")):
    result_path = path / "result.json"
    if not result_path.exists():
      plays.append(BotPlay(iso(ticks[-1]["captured_at"]), iso(ticks[-1]["captured_at"]) + 1, t1 + 1, None, None))
      continue
    r = json.loads(result_path.read_text())
    start = iso(r["model_source_frame"]["captured_at"])
    place = start + (r.get("source_frame_to_place_ms") or 0) / 1000.0
    confirm = place + (r.get("verification_ms") or 0) / 1000.0
    action = r.get("action") or [None]
    cell = (int(action[1]), int(action[2])) if len(action) >= 3 and None not in action[1:3] else None
    plays.append(BotPlay(start, place, confirm, base_card(r.get("recognized_card")),
                         int(action[0]) if action and action[0] is not None else None, cell))
  plays.sort(key=lambda p: p.source_wall)
  return t0, t1, plays


def finite(value) -> bool:
  try:
    return math.isfinite(float(value))
  except (TypeError, ValueError):
    return False
