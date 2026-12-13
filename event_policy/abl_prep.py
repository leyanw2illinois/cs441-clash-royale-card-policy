"""Hero-ability cache (additive to fl_hf.npz): decision rows of every FirstLight side whose deck holds a hero card,
with hero ability activations as (a) an extra target, label 4, and (b) history tokens (h_abl = 1).
Same vocabulary (cache/vocab.json), same decision definition and battle_hash split as fl_prep.py. See ABILITY_DATA.md.
Usage: abl_prep.py --out cache/abl_hf.npz [--shards N] [--limit-battles N] [--procs 5] [--fl cache/fl_hf.npz]"""
import argparse, glob, json, time, zlib
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from data import (Vocab, compact_to_battle, side_view, tensorize, shrink, split_card, cost_of, elixir_rate, K_HIST)

HERE = Path(__file__).resolve().parent
FL = Path.home() / "katacr-reproduction/data/hf_firstlight"
V = Vocab(cards=json.loads((HERE / "cache/vocab.json").read_text()))
LIMIT = 0


def decisions(view, abl, heroes):
  """data.decisions_of plus ability events.  abl: list of (t, who, hero_base, ev_index); heroes: own hero bases."""
  deck = view["deck"]
  ev = [(t, who, c, var, x, y, 0, (-1, 0)) for (t, who, c, var, x, y) in view["events"]] + [(t, w, h, 0, -1, -1, 1, (ei, am)) for t, w, h, ei, am in abl]
  ev.sort(key=lambda e: (e[0], e[6]))
  el = [5.0, 5.0]; t_prev = 0.0; own_plays, hist, out = [], [], []; last_t = [0.0, 0.0]
  dep_t = {h: [] for h in heroes}
  for (t, who, card, var, x, y, isab, ei) in ev:
    for k in (0, 1):
      el[k] = min(10.0, el[k] + (t - t_prev) * elixir_rate(t))
    t_prev = t
    recent = own_plays[-4:]
    known = len(own_plays) >= 4 and None not in recent and len(set(recent)) == 4
    def row(label, cell, hand):
      return {"battle": view["battle"], "side": view["side"], "player": view["player"], "is_hog26": view["is_hog26"],
              "t": t, "e_own": el[0], "e_opp": el[1], "dt_own": t - last_t[0], "dt_opp": t - last_t[1],
              "hand": hand, "hand_var": [deck[c] for c in hand], "next": recent[0], "label": label, "card": card,
              "cell": cell, "hist": hist[-K_HIST:], "n_own": len(own_plays), "n_opp": sum(1 for h in hist if h[1] == 1 and not h[6]),
              "abl_hero": card if isab else None, "ev_index": ei[0], "abl_amb": ei[1], "heroes": list(heroes),
              "hero_n": [len(dep_t[h]) for h in heroes], "hero_dt": [t - dep_t[h][-1] if dep_t[h] else -1.0 for h in heroes]}
    if isab:
      if who == 0 and known:
        out.append(row(4, (-1, -1), [c for c in deck if c not in recent]))
      hist.append((t, who, card, 0, -1, -1, 1))
      continue
    if who == 0:
      if card not in deck:
        own_plays.append(None)
      else:
        if known and card not in recent:
          hand = [c for c in deck if c not in recent]
          out.append(row(hand.index(card), (x, y), hand))
        own_plays.append(card)
        if card in dep_t:
          dep_t[card].append(t)
    el[who] = max(0.0, el[who] - cost_of(card))
    last_t[who] = t
    hist.append((t, who, card, var, x, y, 0))
  return out


def work(i):
  st = Counter(); per_hero = Counter(); first_dt = []; per_side_n = []
  rp = sorted(glob.glob(str(FL / "replays/*.parquet")))[i]; ap = sorted(glob.glob(str(FL / "actions/*.parquet")))[i]
  R = pq.read_table(rp, columns=["replay_tag", "payload_json", "team_crowns", "opponent_crowns"]).to_pydict()
  decks, crowns = {}, {}
  for tag, pj, tc, oc in zip(*R.values()):
    b = json.loads(pj)["battle"]
    try:
      decks[tag] = [[c["card_key"] for c in b[s]["players"][0]["deck"]] for s in ("team", "opponent")]
    except Exception:
      continue
    crowns[tag] = (tc, oc)
  A = pq.read_table(ap, columns=["replay_tag", "event_index", "kind", "side", "card_key", "replay_tick_20hz", "native_x", "native_y",
                                 "ability_source_candidates"]).to_pydict()
  ev = defaultdict(list)
  for row in zip(*A.values()):
    ev[row[0]].append(row[1:])
  D, EXTRA = [], []
  for k, (tag, E) in enumerate(ev.items()):
    if LIMIT and k >= LIMIT:
      break
    if tag not in decks:
      continue
    E.sort(key=lambda e: e[0])
    plays = [[0 if s == "team" else 1, ck, int(t), int(x), int(y)] for ei, kind, s, ck, t, x, y, ca in E
             if kind == "play_card" and ck is not None and x is not None and y is not None and t is not None]
    b = compact_to_battle({"battle_tag": tag, "team_cards": decks[tag][0], "opp_cards": decks[tag][1], "events": plays})
    st["battles"] += 1
    hero_sides = [[split_card(c)[0] for c in decks[tag][s] if c.endswith("-hero")] for s in (0, 1)]
    if any(hero_sides):
      st["battles_hero_deck"] += 1
    # resolve each activation to a source card of that side's deck
    abl = [[], []]; last_dep = [dict(), dict()]; nab_b = 0
    for ei, kind, s, ck, t, x, y, ca in E:
      w = 0 if s == "team" else 1; amb = 0
      if kind == "play_card" and ck is not None:
        last_dep[w][ck] = t
        continue
      if kind != "activate_ability" or t is None:
        continue
      st["abl_events"] += 1
      deckk = set(decks[tag][w])
      cand = [c for c in (ca or []) if c in deckk]
      dep = [c for c in cand if split_card(c)[0] in last_dep[w]]
      if len(dep) == 1:
        src = dep[0]
      elif len(dep) > 1:
        src = max(dep, key=lambda c: last_dep[w][split_card(c)[0]]); st["abl_ambiguous_latest"] += 1; amb = 1
      elif len(cand) == 1:
        src = cand[0]; st["abl_source_not_deployed"] += 1
      else:
        st["abl_unresolved"] += 1; continue
      if not src.endswith("-hero"):
        st["abl_champion"] += 1; continue
      st["abl_hero"] += 1; nab_b += 1
      hb = split_card(src)[0]; per_hero[hb] += 1
      abl[w].append((int(t) / 20.0, w, hb, int(ei), amb))
    st["battles_with_hero_abl"] += int(nab_b > 0)
    for w, side in ((0, "team"), (1, "opponent")):
      if not hero_sides[w]:
        continue
      st["sides_hero_deck"] += 1
      fdep = {}
      for ei, kind, s, ck, t, x, y, ca in E:
        if kind == "play_card" and (s == "team") == (w == 0) and ck in hero_sides[w] and ck not in fdep:
          fdep[ck] = t / 20.0
      st["sides_hero_deployed"] += int(bool(fdep))
      st["sides_hero_activated"] += int(bool(abl[w]))
      per_side_n.append(len(abl[w]))
      for h in hero_sides[w]:
        fa = [a[0] for a in abl[w] if a[2] == h]
        if h in fdep and fa:
          first_dt.append(fa[0] - fdep[h])
      v = side_view(b, side)
      if v is None:
        st["side_unusable"] += 1; continue
      abl_side = [(t, 0, h, ei, am) for t, _, h, ei, am in abl[w]] + [(t, 1, h, ei, am) for t, _, h, ei, am in abl[1 - w]]
      dd = decisions(v, abl_side, hero_sides[w])
      tc, oc = crowns[tag]
      won = -1 if tc is None or oc is None or tc == oc else int((tc > oc) == (w == 0))
      for d in dd:
        EXTRA.append((d, w, won))
      D += dd
  st["decisions"] = len(D); st["abl_decisions"] = sum(1 for d in D if d["label"] == 4)
  if not D:
    return None, st, per_hero, first_dt, per_side_n
  T = shrink(tensorize([{**d, "hist": [h[:6] for h in d["hist"]]} for d in D], V))
  n = len(D); h_abl = np.zeros((n, K_HIST), np.int8)
  for j, d in enumerate(D):
    off = K_HIST - len(d["hist"])
    for q, h in enumerate(d["hist"]):
      if h[6]:
        h_abl[j, off + q] = 1
  nh = 2
  T["h_abl"] = h_abl
  T["abl_hero"] = np.array([V(d["abl_hero"]) if d["abl_hero"] else 0 for d in D], np.int16)
  T["heroes"] = np.array([([V(h) for h in d["heroes"]] + [0] * nh)[:nh] for d in D], np.int16)
  T["abl_amb"] = np.array([d["abl_amb"] for d in D], np.int8)
  T["side"] = np.array([w for _, w, _ in EXTRA], np.int8)
  T["won"] = np.array([won for _, _, won in EXTRA], np.int8)
  T["t_tick"] = np.array([int(round(d["t"] * 20)) for d in D], np.int32)
  T["ev_index"] = np.array([d["ev_index"] for d in D], np.int32)
  T["battle_hash"] = np.array([zlib.crc32(d["battle"].encode()) & 0x7FFFFFFF for d in D], np.int32)
  T["hero_n"] = np.array([(d["hero_n"] + [0] * nh)[:nh] for d in D], np.int16)
  T["hero_dt"] = np.array([(d["hero_dt"] + [-1.0] * nh)[:nh] for d in D], np.float32)
  return T, st, per_hero, first_dt, per_side_n


def fl_rows(H, fl_path):
  """Row of fl_hf.npz holding the same play decision (-1: ability row / not found, -2: duplicate key in fl_hf)."""
  import pandas as pd
  f = np.load(fl_path)
  def keys(bh, ctx0, lab, x, y, hand):
    tick = np.rint(ctx0.astype(np.float64) * 300 * 20).astype(np.int64)
    k1 = bh.astype(np.int64) * (1 << 20) + tick
    hh = hand.astype(np.int64)
    k2 = lab.astype(np.int64) + (x.astype(np.int64) + 1) * 8 + (y.astype(np.int64) + 1) * 256 + hh[:, 0] * (1 << 13) + hh[:, 1] * (1 << 21) + hh[:, 2] * (1 << 29) + hh[:, 3] * (1 << 37)
    return k1, k2
  a1, a2 = keys(f["battle_hash"], f["ctx"][:, 0], f["label"], f["x"], f["y"], f["hand"])
  F = pd.DataFrame({"k1": a1, "k2": a2, "fl_row": np.arange(len(a1), dtype=np.int64)})
  dup = F.duplicated(["k1", "k2"], keep=False)
  F.loc[dup, "fl_row"] = -2
  F = F.drop_duplicates(["k1", "k2"])
  b1, b2 = keys(H["battle_hash"], H["ctx"][:, 0], H["label"], H["x"], H["y"], H["hand"])
  Q = pd.DataFrame({"k1": b1, "k2": b2}).merge(F, on=["k1", "k2"], how="left")
  r = Q["fl_row"].fillna(-1).to_numpy().astype(np.int32)
  r[H["label"] == 4] = -1
  return r


def main():
  global LIMIT
  p = argparse.ArgumentParser()
  p.add_argument("--out", required=True)
  p.add_argument("--shards", type=int, default=0)
  p.add_argument("--limit-battles", type=int, default=0)
  p.add_argument("--procs", type=int, default=5)
  p.add_argument("--fl", default=str(HERE / "cache/fl_hf.npz"))
  a = p.parse_args()
  LIMIT = a.limit_battles
  n = len(glob.glob(str(FL / "replays/*.parquet")))
  ids = list(range(a.shards or n))
  t0 = time.time(); parts = []; st = Counter(); ph = Counter(); fdt = []; psn = []
  with Pool(a.procs) as pool:
    for k, (T, s, h, f, q) in enumerate(pool.imap(work, ids)):
      st.update(s); ph.update(h); fdt += f; psn += q
      if T is not None:
        parts.append(T)
      if k % 5 == 0 or k + 1 == len(ids):
        print("shard", k + 1, "/", len(ids), round(time.time() - t0), "s", flush=True)
  H = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
  try:
    H["fl_row"] = fl_rows(H, a.fl) if Path(a.fl).exists() else np.full(len(H["label"]), -1, np.int32)
  except Exception as e:
    print("FL_ROW_FAILED", repr(e), flush=True); H["fl_row"] = np.full(len(H["label"]), -1, np.int32)
  np.savez(a.out, **H)
  lab = H["label"]; val = (H["battle_hash"] % 50) == 0; isab = lab == 4
  fdt = np.array(fdt); psn = np.array(psn)
  play = ~isab
  stats = {
    "counts": dict(st), "abl_per_hero": ph.most_common(),
    "rows": int(len(lab)), "abl_rows": int(isab.sum()), "val_rows": int(val.sum()), "val_abl_rows": int((val & isab).sum()),
    "share_hero_deck_sides_with_activation": round(st["sides_hero_activated"] / max(st["sides_hero_deck"], 1), 4),
    "share_deployed_hero_sides_with_activation": round(st["sides_hero_activated"] / max(st["sides_hero_deployed"], 1), 4),
    "share_hero_deck_battles_with_activation": round(st["battles_with_hero_abl"] / max(st["battles_hero_deck"], 1), 4),
    "first_deploy_to_first_activation_s": {"n": int(len(fdt)), "median": float(np.median(fdt)) if len(fdt) else None,
                                           "p25": float(np.percentile(fdt, 25)) if len(fdt) else None, "p75": float(np.percentile(fdt, 75)) if len(fdt) else None,
                                           "share_negative": float((fdt < 0).mean()) if len(fdt) else None},
    "activations_per_hero_deck_side": {"mean": float(psn.mean()) if len(psn) else None, "median": float(np.median(psn)) if len(psn) else None},
    "last_deploy_to_activation_s": (lambda z: {"n": int(len(z)), "median": float(np.median(z)), "p25": float(np.percentile(z, 25)), "p75": float(np.percentile(z, 75))} if len(z) else None)(np.array([H["hero_dt"][j][list(H["heroes"][j]).index(H["abl_hero"][j])] for j in np.where(isab)[0] if H["abl_hero"][j] in list(H["heroes"][j])])),
    "abl_rows_ambiguous_source": int((H["abl_amb"] == 1).sum()),
    "activations_per_battle_all": round(st["abl_hero"] / max(st["battles"], 1), 3),
    "activations_per_hero_deck_battle": round(st["abl_hero"] / max(st["battles_hero_deck"], 1), 3),
    "baseline_no_ability_acc": {"all": round(float(1 - isab.mean()), 4), "val": round(float(1 - isab[val].mean()), 4),
                                "val_rows_with_hero_deployed": round(float(1 - isab[val & (H["hero_n"].max(1) > 0)].mean()), 4)},
    "fl_row": {"matched": int((H["fl_row"] >= 0).sum()), "play_rows": int(play.sum()), "dup": int((H["fl_row"] == -2).sum())},
  }
  Path(a.out).with_suffix(".stats.json").write_text(json.dumps(stats, indent=1))
  print(json.dumps({k: v for k, v in stats.items() if k != "abl_per_hero"}), flush=True)
  print("ABLDONE", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
  main()
