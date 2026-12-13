"""Corpus -> compact battles, content groups, 90/5/5 group split. Also checks test overlap."""
import collections
import glob
import json
import pickle
import sys
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc
from common import ROOT, CACHE, clean_deck, base_card, content_key, load_tests

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0
D = ROOT / "data/hf_firstlight"
CACHE.mkdir(exist_ok=True)
stats = collections.Counter()

rfiles = sorted(glob.glob(str(D / "replays/*.parquet")))
afiles = sorted(glob.glob(str(D / "actions/*.parquet")))
if LIMIT:
    rfiles, afiles = rfiles[:LIMIT], afiles[:LIMIT]

meta = {}
for f in rfiles:
    t = pq.read_table(f, columns=["replay_tag", "result", "team_crowns", "opponent_crowns", "payload_json", "battle_type"])
    for tag, res, tc, oc, pj, bt in zip(*[t.column(i).to_pylist() for i in range(6)]):
        stats["replays"] += 1
        if res not in ("victory", "defeat"):
            stats["drop_result_" + str(res)] += 1
            continue
        p = json.loads(pj)["battle"]
        try:
            td = [c["card_key"] for c in p["team"]["players"][0]["deck"]]
            od = [c["card_key"] for c in p["opponent"]["players"][0]["deck"]]
        except Exception:
            stats["drop_no_deck"] += 1
            continue
        try:
            if (int(tc) > int(oc)) != (res == "victory"):
                stats["result_vs_crowns_mismatch"] += 1
        except Exception:
            stats["crowns_missing"] += 1
        meta[tag] = (1 if res == "victory" else 0, clean_deck(td), clean_deck(od), bt)
print("replays read", len(meta), flush=True)

cols = ["replay_tag", "event_index", "kind", "side", "card_key", "replay_tick_20hz", "native_x", "native_y"]
ev = collections.defaultdict(list)
for f in afiles:
    t = pq.read_table(f, columns=cols)
    t = t.take(pc.sort_indices(t, sort_keys=[("replay_tag", "ascending"), ("event_index", "ascending")]))
    for tag, _, kind, side, card, tick, nx, ny in zip(*[t.column(c).to_pylist() for c in cols]):
        if tag not in meta or tick is None:
            continue
        ab = kind != "play_card"
        y = None if (ab or ny is None) else 32000 - ny
        x = None if (ab or nx is None) else nx
        ev[tag].append((0 if side == "team" else 1, None if ab else base_card(card), ab, int(tick), x, y))
print("actions grouped", len(ev), flush=True)

battles, keys = [], []
for tag, (lab, td, od, bt) in meta.items():
    e = ev.get(tag, [])
    if not e:
        stats["drop_no_events"] += 1
        continue
    plays = sorted((tk, c) for s, c, ab, tk, x, y in e if not ab and c)
    keys.append(str(plays) if plays else "TAG:" + tag)
    battles.append((tag, lab, td, od, e, bt))
stats["battles_kept"] = len(battles)
gid = {}
groups = np.array([gid.setdefault(k, len(gid)) for k in keys])
stats["content_groups"] = len(gid)
stats["battles_in_duplicate_groups"] = int(sum(c for c in collections.Counter(groups.tolist()).values() if c > 1))
rng = np.random.default_rng(441)
u = rng.random(len(gid))
split = np.where(u[groups] < 0.90, 0, np.where(u[groups] < 0.95, 1, 2))
for i, n in enumerate(["train", "val", "test"]):
    stats["split_" + n] = int((split == i).sum())
labels = np.array([b[1] for b in battles])
stats["team_win_rate_x1000"] = int(1000 * labels.mean())

tests, tinfo = load_tests()
keyset = set(keys)
over = {}
for name, bs in tests.items():
    ks = [content_key(b["events"]) for b in bs]
    over[name] = {"n": len(bs), "in_corpus": sum(k in keyset for k in ks if k),
                  "flipped": sum(b["flipped"] for b in bs),
                  "team_win_rate": float(np.mean([b["winner"] == "team" for b in bs]))}
tags = {n: set(b["battle_tag"] for b in bs) for n, bs in tests.items()}
over["tag_overlap_T1_T2_T3"] = [len(tags["T1"] & tags["T2"]), len(tags["T1"] & tags["T3"]), len(tags["T2"] & tags["T3"])]
over.update(tinfo)
pickle.dump({"battles": battles, "groups": groups, "split": split}, open(CACHE / "corpus.pkl", "wb"), protocol=5)
pickle.dump(tests, open(CACHE / "tests.pkl", "wb"))
json.dump({"stats": dict(stats), "tests": over}, open(CACHE / "prep_stats.json", "w"), indent=1)
print(json.dumps(dict(stats)))
print(json.dumps(over))
print("PREP_DONE")
