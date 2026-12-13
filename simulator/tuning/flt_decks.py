"""flt (2026-12-09) static check: which bsd_decks.json decks FirstLight can see (as opponent) or play itself.
A card is known to FL if its crforge name is in FL's card_support.json supported_cards (15.535 card set); a form flag
(1 = evolution, 2 = hero) is known if that bit is set in the card's form_availability.  Prints one line per deck."""
import json, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
FL = Path(os.environ.get("FL_ROOT", Path.home() / "katacr-reproduction/third_party/FirstLight_CR"))
CS = json.load(open(FL / "native_runner/data/competitive/card_support.json"))
SUP = {c["name"]: c for c in CS["supported_cards"]}
EXC = CS.get("excluded_cards", [])
exn = {}
for e in EXC:
    if isinstance(e, dict):
        exn[e.get("name")] = e.get("reason") or e.get("why") or str(e)[:80]
DECKS = json.load(open(HERE / "out/bsd/bsd_decks.json"))["decks"]
res = {}
for d in DECKS:
    unk, forms_bad, forms_ok = [], [], []
    for c, f in zip(d["cf"], d["flags"]):
        if c not in SUP:
            unk.append(c + ("(excluded:" + str(exn[c])[:40] + ")" if c in exn else ""))
        elif f:
            (forms_ok if SUP[c]["form_availability"] & f else forms_bad).append("%s/%s" % (c, "evo" if f == 1 else "hero"))
    res[d["id"]] = {"name": d["name"], "unknown_cards": unk, "unknown_forms": forms_bad, "known_forms": forms_ok,
                    "plain_ok": not unk, "forms_ok": not unk and not forms_bad}
    print("DECK", d["id"], d["name"], "| unknown cards", unk, "| unknown forms", forms_bad, "| known forms", forms_ok)
(HERE / "out/flt/deck_static.json").write_text(json.dumps(res, indent=1))
print("excluded list size", len(EXC), "sample", str(EXC[:3])[:200])
