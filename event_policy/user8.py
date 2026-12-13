"""Our own 8 recorded games with the REAL detector: how much does each pipeline lose to perception?

  events : (Mac, needs the KataCR checkout and the recorded episodes) run OppPlayDetectorV2 on the perceived units of
           every recorded game and store, per game, the true plays (RoyaleAPI) and the detected opponent plays with
           the time they were first seen, the time they became known (confirmation) and the cell  -> out/user8_events.json
  eval   : card / placement accuracy at the human's decisions and timing metrics on the 0.5 s grid when the
           opponent's plays are   oracle (truth) / detected (as the live loop would know them) / none
           Usage: user8.py eval --card C --timing T --name NAME [--own-vars]

These 8 games were used before to compare model versions, so this is a development measurement, not a final test.
"""
import argparse
import glob
import io
import json
import lzma
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from data import H, W, decisions_of, load_battles, side_view, tensorize
from tdata import grid_samples

HERE = Path(__file__).resolve().parent
IOS = HERE.parent / "katacr_phone_io" / "ios"
FPS = 5.0


def detected_stream(ep_file, names, of):
  d = np.load(io.BytesIO(lzma.open(ep_file).read()), allow_pickle=True).item()
  det = of.make_detector(names, version=2)
  frames = []
  for i, s in enumerate(d["state"]):
    cls, bel, xy = [], [], []
    for u in s["unit_infos"] or ():
      p = u.get("xy")
      if p is None or len(p) != 2:
        continue
      cls.append(u["cls"] if u["cls"] is not None else -1); bel.append(1 if u["bel"] == 1 else 0); xy.append(p)
    frames.append((i / FPS, np.array(cls, np.int64), np.array(bel, np.int64), np.array(xy, np.float32).reshape(-1, 2)))
  raw = []
  for fr in frames:
    raw += det.update(*fr)
  off = [p["t_sec"] - st / FPS for st, ps in d["opponent_plays_by_step"].items() for p in ps if p.get("t_sec") is not None]
  offset = float(np.median(off)) if off else 0.0
  out = []
  for i_emit, t0, card in raw:
    k = min(int(round(t0 * FPS)), len(frames) - 1)
    pos = None
    for kk in range(k, min(k + 6, len(frames))):           # first frame where a unit of that card is visible
      _, cls, bel, xy = frames[kk]
      sel = [j for j in range(len(cls)) if bel[j] == 1 and 0 <= cls[j] < len(names)
             and (of.card_of(names[cls[j]]) == card or names[cls[j]] == card
                  or (card in ("goblin-barrel", "goblin-gang") and "goblin" in names[cls[j]]))]
      if sel:
        pos = xy[sel].mean(0)
        break
    if pos is None:
      pos = np.array([8.5, 8.0])
    out.append([t0 + offset, i_emit / FPS + offset, card, int(np.clip(pos[0], 0, W - 1)), int(np.clip(pos[1], 0, H - 1))])
  return d["meta"]["battle_tag"], {"detected": out, "presence": add_presence(frames, names, of, out, offset)}


PRESENCE_GAP_S = 4.0       # a card that was not visible for this long and shows up again is a new play
PRESENCE_HITS = 2          # frames a unit must be visible before the fallback reports it


def add_presence(frames, names, of, stream, offset, dt=1.0 / FPS):
  """Fallback for plays the detector did not report: every enemy troop / building that IS on screen must have been
  played.  When a card becomes visible (after >= PRESENCE_GAP_S unseen) and the detector has no play of that card
  around that time, a play is recorded at the time and cell where the unit was first seen."""
  det_times = {}
  for seen, known, card, x, y in stream:
    det_times.setdefault(card, []).append(seen - offset)
  ep = {}                       # card -> [first_t, last_t, hits, reported, xy]
  extra = []
  for t, cls, bel, xy in frames:
    vis = {}
    for j in range(len(cls)):
      if bel[j] != 1 or not (0 <= cls[j] < len(names)):
        continue
      name = names[cls[j]]
      if not of.playable(name) or name in of.V2_NEVER_PLAY or (name in of.U and of.U[name][0] == "s"):
        continue
      vis.setdefault(of.card_of(name), []).append(xy[j])
    for card, pts in vis.items():
      e = ep.get(card)
      if e is None or t - e[1] > PRESENCE_GAP_S:
        e = ep[card] = [t, t, 0, False, np.mean(pts, 0)]
      e[1] = t; e[2] += 1
      if not e[3] and e[2] >= PRESENCE_HITS:
        e[3] = True
        if not any(e[0] - 4.0 <= td <= t + 2.0 for td in det_times.get(card, ())):
          extra.append([e[0] + offset, t + offset, card, int(np.clip(e[4][0], 0, W - 1)), int(np.clip(e[4][1], 0, H - 1))])
  return extra


def make_events(a):
  sys.path.insert(0, str(IOS / "server_training")); sys.path.insert(0, a.katacr)
  import opp_features as of
  from katacr.constants.label_list import unit_list
  det = dict(detected_stream(f, list(unit_list), of) for f in sorted(glob.glob(a.episodes)))
  games = []
  for b in load_battles(a.replays).values():
    v = side_view(b, "team")
    if v is not None and v["is_hog26"] and b["battle_tag"] in det:
      games.append({"battle": v["battle"], "deck": v["deck"], "events": [list(e) for e in v["events"]],
                    "detected": det[b["battle_tag"]]["detected"], "presence": det[b["battle_tag"]]["presence"]})
  (HERE / "out" / "user8_events.json").write_text(json.dumps(games))
  n_truth = sum(sum(1 for e in g["events"] if e[1] == 1) for g in games)
  lag = [d[1] - d[0] for g in games for d in g["detected"]]
  print("games", len(games), "true opponent plays", n_truth, "detected", sum(len(g["detected"]) for g in games),
        "median confirmation lag %.2fs" % float(np.median(lag)))
  for label, key in (("detector", ("detected",)), ("detector + presence fallback", ("detected", "presence"))):
    hit = n_det = 0; late = []
    for g in games:
      truth = [(e[0], e[2]) for e in g["events"] if e[1] == 1]
      used = set()
      stream = sorted(d for k in key for d in g[k])
      n_det += len(stream)
      for seen, known, card, x, y in stream:
        j = next((j for j, (tt, tc) in enumerate(truth) if j not in used and tc == card and -1.0 <= seen - tt <= 10.0), None)
        if j is not None:
          used.add(j); hit += 1; late.append(known - truth[j][0])
    print(f"  {label}: reported {n_det}, matched to a true play of the same card {hit} -> precision {hit / max(n_det, 1):.2f} recall {hit / n_truth:.2f}; "
          f"median delay until the play is known {float(np.median(late)):.1f}s")


def evaluate(a):
  import noisy as N
  import train as T
  import train_t as TT
  from eval_external import load_model
  dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  model, vocab = load_model(a.card, dev)
  ck = torch.load(a.timing, map_location="cpu")
  tm = TT.TimingNet(ck["vocab"], Namespace(**ck["args"])).to(dev)
  tm.load_state_dict(ck["state"]); tm.eval()
  games = json.loads((HERE / "out" / "user8_events.json").read_text())
  V = {"oracle": ([], []), "detected": ([], []), "detected+presence": ([], []), "none": ([], [])}
  for g in games:
    v = {"battle": g["battle"], "side": "team", "player": "user", "deck": g["deck"], "is_hog26": True,
         "events": [tuple(e) for e in g["events"]]}
    own = [e for e in v["events"] if e[1] == 0]
    stream = sorted((tuple(d) for d in g["detected"]), key=lambda d: d[1])
    stream2 = sorted((tuple(d) for d in g["detected"] + g.get("presence", [])), key=lambda d: d[1])
    D, G = decisions_of(v), grid_samples(v, 0.5)
    V["oracle"][0].extend(D); V["oracle"][1].extend(G)
    V["detected"][0].extend(N.apply(d, own, stream) for d in D); V["detected"][1].extend(N.apply(d, own, stream) for d in G)
    V["detected+presence"][0].extend(N.apply(d, own, stream2) for d in D)
    V["detected+presence"][1].extend(N.apply(d, own, stream2) for d in G)
    V["none"][0].extend(N.apply(d, own, []) for d in D); V["none"][1].extend(N.apply(d, own, []) for d in G)
  res = {"card": a.card, "timing": a.timing, "games": len(games)}
  zero = not a.own_vars
  for name, (D, G) in V.items():
    A = tensorize(D, vocab)
    if zero:
      A["h_var"][:] = 0; A["hand_var"][:] = 0
    with torch.no_grad():
      b = T.to_dev(A, np.arange(len(D)), dev)
      logits, lp = model.all_placements(b)
      p = logits.softmax(-1); ar = torch.arange(len(p), device=dev)
      ok = (p.argmax(1) == b["label"]).cpu().numpy()
      x, y = A["x"], A["y"]
      w1 = T.within1(T.window_decode(lp[ar, b["label"]]).cpu().numpy(), x, y)
      both = ok & T.within1(T.window_decode(lp[ar, p.argmax(1)]).cpu().numpy(), x, y)
      At = tensorize(G, vocab)
      if zero:
        At["h_var"][:] = 0; At["hand_var"][:] = 0
      pt = np.concatenate([tm.probs(tm(T.to_dev(At, np.arange(s, min(s + 2048, len(G))), dev))[0])[:, 0].cpu().numpy()
                           for s in range(0, len(G), 2048)])
    yt = np.array([g_["play"] for g_ in G], np.float32)
    res[name] = {"decisions": len(D), "card": round(float(ok.mean()), 4), "pos_given_card": round(float(w1.mean()), 4),
                 "card_and_pos": round(float(both.mean()), 4), "grid_steps": len(G), "timing_auc": round(TT.auc(yt, pt), 4),
                 "timing_ap": round(TT.avg_precision(yt, pt), 4), "timing_logloss": round(TT.logloss(yt, pt), 4)}
    print(name, res[name], flush=True)
  (HERE / "out" / f"user8_{a.name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("mode", choices=["events", "eval"])
  p.add_argument("--replays", default=str(HERE.parent / "royaleapi_replays_UR9QUY0YQ_20261107.json"))
  p.add_argument("--episodes", default=str(IOS / "test_out/dataset_20261107/episodes/*.npy.xz"))
  p.add_argument("--katacr", default="/Users/leyanwang/tools/KataCR")
  p.add_argument("--card", default=str(HERE / "frozen" / "pre_v3.pt"))
  p.add_argument("--timing", default=str(HERE / "frozen" / "t_pre_bin_kin_init.pt"))
  p.add_argument("--name", default="frozen")
  p.add_argument("--own-vars", action="store_true")
  a = p.parse_args()
  make_events(a) if a.mode == "events" else evaluate(a)
