"""(round 2: adds per-decision won = 1 winner side / 0 loser / -1 draw; shards in order)
FirstLight corpus -> training cache in the same layout as cache/hf.npz (prep_big.py), vocabulary = cache/vocab.json
(the pre_v3 vocabulary, unchanged; unknown cards -> <unk>).  Real decks from the replay payload (with -ev1/-hero
suffixes, so hand_var carries evolution/hero slots; train with zero_var to drop them).  Only play_card events are used.
Usage: fl_prep.py --out cache/fl_hf.npz [--shards N] [--limit-battles N] [--procs 5]"""
import argparse, glob, json, time, zlib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from data import Vocab, compact_to_battle, side_view, decisions_of, tensorize, shrink, split_card, TOWER_CARDS

HERE = Path(__file__).resolve().parent
FL = Path.home() / "katacr-reproduction/data/hf_firstlight"
CARDS = json.loads((HERE / "cache/vocab.json").read_text())
V = Vocab(cards=CARDS)
LIMIT = 0


def work(i):
  st = Counter(); oov = Counter()
  rp = sorted(glob.glob(str(FL / "replays/*.parquet")))[i]
  ap = sorted(glob.glob(str(FL / "actions/*.parquet")))[i]
  R = pq.read_table(rp, columns=["replay_tag", "payload_json", "team_crowns", "opponent_crowns"]).to_pydict()
  decks = {}; crowns = {tag: (tc, oc) for tag, tc, oc in zip(R["replay_tag"], R["team_crowns"], R["opponent_crowns"])}
  for tag, pj in zip(R["replay_tag"], R["payload_json"]):
    b = json.loads(pj)["battle"]
    try:
      decks[tag] = [[c["card_key"] for c in b[s]["players"][0]["deck"]] for s in ("team", "opponent")]
    except Exception:
      st["no_deck"] += 1
  A = pq.read_table(ap, columns=["replay_tag", "event_index", "kind", "side", "card_key", "replay_tick_20hz", "native_x", "native_y"]).to_pydict()
  ev = {}
  for tag, ei, kind, side, ck, t, x, y in zip(*A.values()):
    if kind != "play_card" or ck is None or x is None or y is None or t is None:
      st["ev_skip_" + str(kind)] += 1
      continue
    ev.setdefault(tag, []).append((ei, 0 if side == "team" else 1, ck, int(t), int(x), int(y)))
  D = []; WON = []
  for k, (tag, E) in enumerate(ev.items()):
    if LIMIT and k >= LIMIT:
      break
    if tag not in decks:
      st["ev_battle_without_deck"] += 1
      continue
    E.sort()
    r = {"battle_tag": tag, "team_cards": decks[tag][0], "opp_cards": decks[tag][1], "events": [list(e[1:]) for e in E]}
    st["battles"] += 1
    for dk in decks[tag]:
      for c in dk:
        cb = split_card(c)[0]
        if cb not in TOWER_CARDS and V(cb) == 1:
          oov[cb] += 1
    b = compact_to_battle(r)
    used = False
    for side in ("team", "opponent"):
      v = side_view(b, side)
      if v is None:
        st["side_unusable"] += 1
        continue
      dd = decisions_of(v)
      st["sides_hog"] += int(v["is_hog26"])
      st["dec_var_hand"] += sum(1 for d in dd if any(d["hand_var"]))
      tc, oc = crowns[tag]
      w = -1 if tc is None or oc is None or tc == oc else int((tc > oc) == (side == "team"))
      WON += [w] * len(dd)
      D += dd; used = used or bool(dd)
    st["battles_used"] += int(used)
  st["decisions"] = len(D)
  if not D:
    return None, st, oov
  T = shrink(tensorize(D, V))
  T["won"] = np.array(WON, np.int8)
  T["battle_hash"] = np.array([zlib.crc32(d["battle"].encode()) & 0x7FFFFFFF for d in D], np.int32)
  return T, st, oov


def main():
  global LIMIT
  p = argparse.ArgumentParser()
  p.add_argument("--out", required=True)
  p.add_argument("--shards", type=int, default=0)
  p.add_argument("--limit-battles", type=int, default=0)
  p.add_argument("--procs", type=int, default=5)
  a = p.parse_args()
  LIMIT = a.limit_battles
  n = len(glob.glob(str(FL / "replays/*.parquet")))
  assert n == len(glob.glob(str(FL / "actions/*.parquet")))
  ids = list(range(a.shards or n))
  t0 = time.time(); parts = []; st = Counter(); oov = Counter()
  with Pool(a.procs) as pool:
    for k, (T, s, o) in enumerate(pool.imap(work, ids)):
      st.update(s); oov.update(o)
      if T is not None:
        parts.append(T)
      print("shard", k + 1, "/", len(ids), dict(st), round(time.time() - t0), "s", flush=True)
  H = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
  np.savez(a.out, **H)
  stats = {"stats": dict(st), "decisions": int(len(H["label"])), "hog_decisions": int(H["hog"].sum()),
           "battles_hashes": int(len(np.unique(H["battle_hash"]))), "oov_deck_cards": oov.most_common(),
           "val_decisions": int((H["battle_hash"] % 50 == 0).sum()), "val_hog": int(((H["battle_hash"] % 50 == 0) & H["hog"]).sum())}
  Path(a.out).with_suffix(".stats.json").write_text(json.dumps(stats, indent=1))
  print("decisions", stats["decisions"], "hog", stats["hog_decisions"], "oov", oov.most_common(15), flush=True)
  print("PREPDONE", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
  main()
