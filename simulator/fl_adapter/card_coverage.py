"""Card identity coverage: our bsd decks (crforge names) vs FirstLight's 122 supported cards (Supercell ids)."""
import json, os
FL = os.path.expanduser("~/katacr-reproduction/third_party/FirstLight_CR/native_runner/data/competitive/card_support.json")
DECKS = os.path.expanduser("~/katacr-reproduction/sim/tuning/out/bsd/bsd_decks.json")
sup = {c["name"]: c for c in json.load(open(FL))["supported_cards"]}
decks = json.load(open(DECKS))["decks"]
out = {"decks": [], "missing_all": {}}
for d in decks:
    miss = [n for n in d["cf"] if n not in sup]
    evo_or_hero = [n for n, f in zip(d["cf"], d["flags"]) if f]
    out["decks"].append({"id": d["id"], "name": d["name"], "cards": d["cf"], "flags": d["flags"],
                         "fl_ids": [sup[n]["card_id"] if n in sup else None for n in d["cf"]],
                         "missing": miss, "flagged": evo_or_hero})
    for n in miss:
        out["missing_all"].setdefault(n, []).append(d["name"])
json.dump(out, open(os.path.join(os.path.dirname(__file__), "card_coverage.json"), "w"), indent=1)
for d in out["decks"]:
    print(d["id"], d["name"], "miss=" + ",".join(d["missing"]), "flag=" + ",".join(d["flagged"]))
