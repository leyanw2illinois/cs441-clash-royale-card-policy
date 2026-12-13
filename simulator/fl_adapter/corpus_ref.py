"""2026-12-08 reference: human Hog 2.6 behaviour in the FirstLight IL corpus (hf_firstlight; the data FL-IL imitated).
Per Hog 2.6 side (deck = the 8 cards, any forms): Hog share of plays, own-half share, plays per minute, per-card rows.
usage: python corpus_ref.py N_PARTS"""
import json, sys, collections
from pathlib import Path
import pyarrow.parquet as pq
D = Path.home() / "katacr-reproduction" / "data" / "hf_firstlight"
HOG = {"hog-rider", "musketeer", "cannon", "ice-golem", "ice-spirit", "skeletons", "fireball", "the-log"}
SPELL = {"fireball", "the-log"}
base = lambda k: k.replace("-ev1", "").replace("-ev2", "").replace("-hero", "")
n_parts = int(sys.argv[1])
plays = cards = hog = own = 0; mins = 0.0; nside = 0
rows = collections.defaultdict(collections.Counter); first_hog = []; forms = collections.Counter()
for part in sorted((D / "replays").glob("*.parquet"))[:n_parts]:
    R = pq.read_table(part, columns=["replay_tag", "payload_json"]).to_pylist()
    want = {}
    for r in R:
        p = json.loads(r["payload_json"])["battle"]
        for side in ("team", "opponent"):
            try:
                deck = [base(c["card_key"]) for pl in p[side]["players"] for c in pl["deck"]]
            except Exception:
                continue
            if set(deck) == HOG:
                want[(r["replay_tag"], side)] = 1
    if not want:
        continue
    A = pq.read_table(D / "actions" / part.name, columns=["replay_tag", "kind", "side", "card_key", "time_seconds", "grid_y", "form_at_play"]).to_pylist()
    by = collections.defaultdict(list); tend = collections.defaultdict(float)
    for a in A:
        tend[a["replay_tag"]] = max(tend[a["replay_tag"]], a["time_seconds"] or 0)
        if a["kind"] == "play_card" and (a["replay_tag"], a["side"]) in want:
            by[(a["replay_tag"], a["side"])].append(a)
    for key, L in by.items():
        ys = sorted(a["grid_y"] for a in L if base(a["card_key"]) not in SPELL)
        if not ys:
            continue
        low = ys[len(ys) // 2] < 16
        nside += 1; mins += tend[key[0]] / 60.0
        fh = [a["time_seconds"] for a in L if base(a["card_key"]) == "hog-rider"]
        if fh: first_hog.append(min(fh))
        for a in L:
            c = base(a["card_key"]); y = a["grid_y"] if low else 31 - a["grid_y"]
            plays += 1; hog += c == "hog-rider"; own += y <= 14; rows[c][y] += 1; forms[(c, a["form_at_play"])] += 1
print(f"sides {nside}  plays {plays}  plays/min {plays / max(mins, 1e-9):.2f}  hog share {100 * hog / max(plays, 1):.1f}%  own-half {100 * own / max(plays, 1):.0f}%  first hog median {sorted(first_hog)[len(first_hog) // 2] if first_hog else -1:.1f}s")
for c, cn in rows.items():
    tot = sum(cn.values()); print(f"  {c:10s} n {tot:5d}  own-half {100 * sum(v for y, v in cn.items() if y <= 14) / tot:.0f}%  top rows {cn.most_common(4)}")
print("forms", forms.most_common(14))
