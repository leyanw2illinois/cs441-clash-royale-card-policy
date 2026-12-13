import gzip, json, collections, numpy as np
from data import HOG26, compact_to_battle, side_view, decisions_of
HOG = set(HOG26)
TANK = {"giant", "golem", "lava-hound", "electro-giant", "goblin-giant", "royal-giant"}
rows = []
for line in gzip.open("../data/hf_cochon/battles.jsonl.gz", "rt"):
    r = json.loads(line)
    if set(r["team_cards"]) != HOG and set(r["opp_cards"]) != HOG: continue
    b = compact_to_battle(r)
    for side in ("team", "opponent"):
        v = side_view(b, side)
        if v is None or not v["is_hog26"]: continue
        for d in decisions_of(v):
            opp = [h for h in d["hist"] if h[1] == 1]; own = [h for h in d["hist"] if h[1] == 0]
            if not opp: continue
            o = opp[-1]
            if (own and own[-1][0] > o[0]) or o[2] not in TANK or o[5] > 3: continue
            rows.append((o[2], o[4], d["t"] - o[0], d["card"], d["cell"], tuple(d["hand"])))
json.dump(rows, open("out/back_tank_rows.json", "w"))
n = len(rows); print("n", n, "trigger cards", collections.Counter(r[0] for r in rows).most_common(6))
lat = np.array([r[2] for r in rows]); print("latency q10 q25 q50 q75 q90", np.round(np.percentile(lat, [10, 25, 50, 75, 90]), 1))
cnt = collections.Counter(r[3] for r in rows); inh = collections.Counter(c for r in rows for c in r[5])
print("card share / use-rate when in hand", [(c[:5], round(v / n, 2), round(v / inh[c], 2)) for c, v in cnt.most_common(8)])
for card in ("musketeer", "hog-rider", "ice-golem", "cannon"):
    S = [r for r in rows if r[3] == card]; z = collections.Counter(); lane = collections.Counter()
    for r in S:
        y = r[4][1]; z["back" if y >= 26 else "mid" if y >= 21 else "front" if y >= 15 else "enemy"] += 1
        if r[1] <= 6 or r[1] >= 11: lane["same" if (r[4][0] <= 8) == (r[1] <= 8) else "other"] += 1
    print(card[:5], len(S), "zones", [(k, round(v / len(S), 2)) for k, v in z.most_common()], "lane(noncentral tank)", dict(lane), "median latency", round(float(np.median([r[2] for r in S])), 1))
for lo, hi in ((0, 2), (2, 4), (4, 8), (8, 99)):
    S = [r for r in rows if lo <= r[2] < hi and "musketeer" in r[5]]
    print("latency", lo, hi, "n(musk in hand)", len(S), "musk rate", round(np.mean([r[3] == "musketeer" for r in S]), 2) if S else None)
