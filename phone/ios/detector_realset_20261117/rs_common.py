"""Shared loaders for the clock-anchored real-frame detector set (2026-11-17).  Read-only on every input.

Games: 8 user games of 2026-11-07 (cache 20261117_rawboxes, truth event_policy/out/user8_events.json) and 5 BBD games of
2026-10-14 (cache 20261117_bbd5, sar_base / episodes_base, truth analysis_bbd5_20261117/bbd5_events.json).
Time convention = analysis_opp_clock_20261117/common.py (build_streams --time wall): per episode step
T_i = wall_i - wall_0 + off_w, off_w = median over opponent_plays_by_step of (t_sec - (wall[step] - wall_0)); this is
also the convention of the per-game clock offsets delta.json / partA_base_delta.json (clock ~ t_replay + 1.37 s), and it
handles the MJPEG game 00YYYY9QPUPV (per-frame wall clock).
Unlike common.load_game, ALL recorded raw boxes are returned (pre-NMS, conf >= 0.05), with the step index.
"""
import io
import json
import lzma
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
IOS = HERE.parent
ROOT = IOS.parents[1]
KATACR = "/Users/leyanwang/tools/KataCR"
sys.path.insert(0, str(IOS / "server_training")); sys.path.insert(0, KATACR)
import opp_features as of  # noqa: E402
from katacr.constants import label_list as L  # noqa: E402

PC = Path("/Users/leyanwang/tools/KataCR-perception-cache")
C1107 = PC / "20261117_rawboxes"
CBBD = PC / "20261117_bbd5"
DL = Path("/Volumes/TOSHIBA EXT/CR/Downloads-CR")
COLS = ["frame", "x1", "y1", "x2", "y2", "conf", "cls", "bel", "model", "kept_combo", "to_tracker",
        "region_masked", "cell_x", "cell_y", "orig_kept_combo"]
# sar dir -> (cache, recording start (unix s, frame pts = wall - start), frame source)
SOURCES = {
  "sar_rec1": (C1107, datetime.fromisoformat("2026-11-07T19:33:39+00:00").timestamp(),
               {"video": str(DL / "ScreenRecording_11-07-2026 13-33-39_1.MP4"), "nits": 203.0}),
  "sar_rec2": (C1107, datetime.fromisoformat("2026-11-07T19:40:56+00:00").timestamp(),
               {"video": str(DL / "ScreenRecording_11-07-2026 13-40-56_1.MP4"), "nits": 203.0}),
  "sar": (C1107, 0.0, {"mjpeg": ["/Volumes/TOSHIBA EXT/CR/tools/KataCR-phone-data/20261107-demo-01",
                                 "/Volumes/TOSHIBA EXT/CR/tools/KataCR-phone-data/20261107-demo-02"]}),
  "sar_base": (CBBD, datetime.fromisoformat("2026-10-14T21:15:11+00:00").timestamp(),
               {"video": str(DL / "battle_of_BBD.MP4"), "nits": 203.0}),
}
TRUTH = {**{g["battle"]: g for g in json.load(open(ROOT / "event_policy/out/user8_events.json"))},
         **{g["battle"]: g for g in json.load(open(IOS / "analysis_bbd5_20261117/bbd5_events.json"))}}
DELTA = {**{k: v["clock"] for k, v in json.load(open(IOS / "analysis_opp_clock_20261117/delta.json")).items()},
         **{k: v["clock"] for k, v in json.load(open(IOS / "analysis_bbd5_20261117/partA_base_delta.json")).items()}}
REPLAYS = {**{b["battle_tag"]: b for b in json.load(open(ROOT / "royaleapi_replays_UR9QUY0YQ_20261107.json"))["battles"]},
           **{b["battle_tag"]: b for b in json.load(open(IOS / "analysis_bbd5_20261117/bbd_replays_20261014.json"))["battles"]}}
SPELLS = {"fireball", "the-log", "zap", "arrows", "poison", "rocket", "lightning", "earthquake", "giant-snowball",
          "barbarian-barrel", "tornado", "freeze", "rage", "graveyard", "goblin-barrel", "royal-delivery", "void",
          "goblin-curse", "vines", "clone", "mirror"}
NAMES = list(L.unit_list)
U2I = {n: i for i, n in enumerate(NAMES)}
CLOCK = U2I["clock"]


def episode_files():
  out = []
  for f in sorted((C1107 / "episodes").glob("*.npy.xz")):
    out.append(f)
  for f in sorted((CBBD / "episodes_base").glob("*.npy.xz")):
    out.append(f)
  return out


def split_card(c):
  for s, k in (("-ev1", "evo"), ("-ev2", "evo"), ("-hero", "hero")):
    if c.endswith(s):
      return c[: -len(s)], k
  return c, ""


_raw = {}


def load_game(f):
  d = np.load(io.BytesIO(lzma.open(f).read()), allow_pickle=True).item()
  tag = d["meta"]["battle_tag"]
  sar = Path(d["meta"]["source_sar"]).name
  cache, start, src = SOURCES[sar]
  wall = np.array([x["wall"] for x in d["frame_flags"]], float)
  off_w = float(np.median([p["t_sec"] - (wall[st] - wall[0]) for st, ps in d["opponent_plays_by_step"].items()
                           for p in ps if p.get("t_sec") is not None]))
  T = wall - wall[0] + off_w
  if sar not in _raw:
    r = np.load(cache / sar / "rawboxes.npz")
    _raw[sar] = (r["boxes"], r["frames"])
  Bf, F = _raw[sar]
  pts_ep = wall - start
  order = np.argsort(F[:, 1]); fp = F[order, 1]
  j = np.clip(np.searchsorted(fp, pts_ep), 1, len(fp) - 1)
  j = np.where(np.abs(fp[j - 1] - pts_ep) < np.abs(fp[j] - pts_ep), j - 1, j)
  assert np.max(np.abs(fp[j] - pts_ep)) < 1e-3
  frame_of_step = F[order[j], 0].astype(int)
  pts_of_step = F[order[j], 1]
  lut = -np.ones(int(F[:, 0].max()) + 2, int)
  lut[frame_of_step] = np.arange(len(frame_of_step))
  st = lut[Bf[:, 0].astype(int)]
  m = st >= 0
  B = Bf[m]; st = st[m]
  o = np.lexsort((-B[:, 5], st))
  B, st = B[o], st[o]
  g = TRUTH[tag]
  rep = REPLAYS[tag]
  team_deck = [c for c in d["meta"]["team_deck"] if not c.startswith("tower-")]
  opp_deck = [c for c in d["meta"]["opponent_deck"] if not c.startswith("tower-")]
  return {"tag": tag, "name": f.name.split(".")[0], "d": d, "sar": sar, "src": src, "start": start, "T": T,
          "wall": wall, "off_w": off_w, "B": B, "bstep": st, "frame_of_step": frame_of_step,
          "pts_of_step": pts_of_step, "team_deck": team_deck, "opp_deck": opp_deck,
          "events": g["events"], "delta": DELTA[tag], "replay": rep}
