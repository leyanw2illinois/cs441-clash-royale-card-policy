"""Shared converters: corpus + self-collected battles -> course battle dict.

Canonical coordinate frame = the frame the course features assume:
team at the TOP (high y), row = 32 - y // 1000, so row 1 is the team's back line.
"""
import glob
import json
import statistics
import sys
from pathlib import Path

ROOT = Path.home() / "katacr-reproduction"
COURSE = ROOT / "course"
FL = COURSE / "fl"
CACHE = FL / "cache"
sys.path.insert(0, str(COURSE))
from src.features import load_battles, FINAL_TEST_FILE, DEFAULT_JSON_FILES  # noqa

TOWER = {"tower-princess", "cannoneer", "dagger-duchess", "royal-chef", "princess-tower", "king-tower"}
CUTOFFS = [0, 30, 60, 90, 120, 180]


def base_card(c):
    c = (c or "").strip().lower()
    for s in ("-ev1", "-ev2", "-hero"):
        if c.endswith(s):
            c = c[: -len(s)]
    return c


def clean_deck(deck):
    out = []
    for c in deck or []:
        c = (c or "").strip().lower()
        if c.endswith("-ev2"):
            c = c[:-4] + "-ev1"
        if base_card(c) in TOWER:
            continue
        out.append(c)
    return out[:8]


def content_key(events):
    plays = sorted((int(e["t_tick"]), base_card(e["card"])) for e in events
                   if not e.get("is_ability") and e.get("card") and e.get("t_tick") is not None)
    return str(plays) if plays else None


def make_event(side, card, is_ab, tick, x, y):
    ev = {"side": side, "card": None if is_ab else base_card(card), "is_ability": bool(is_ab),
          "t_tick": int(tick), "t_sec": int(tick) / 20.0, "x": None, "y": None, "row": None}
    if not is_ab and x is not None and y is not None:
        ev["x"] = float(x)
        ev["y"] = float(y)
        ev["row"] = 32 - int(y) // 1000
    return ev


def orient_own(events):
    """Self-collected coords come in a mixed frame. Rotate 180 deg when the team is at the bottom.
    Rule (median play y per side) agrees with corpus ground truth in 99.6% of battles."""
    ys = {"team": [], "opponent": []}
    for e in events:
        if not e.get("is_ability") and e.get("y") is not None:
            ys[e["side"]].append(e["y"])
    flip = bool(ys["team"] and ys["opponent"] and statistics.median(ys["team"]) < statistics.median(ys["opponent"]))
    out = []
    for e in events:
        x, y = e.get("x"), e.get("y")
        if flip and x is not None and y is not None:
            x, y = 18000 - x, 32000 - y
        tick = e.get("t_tick")
        if tick is None:
            tick = round(float(e.get("t_sec", 0)) * 20)
        out.append(make_event(e["side"], e.get("card"), e.get("is_ability"), tick, x, y))
    return out, flip


def convert_own(raw, source):
    b = {"battle_tag": str(raw["battle_tag"]), "source_file": source, "winner": raw["winner"],
         "team_deck": clean_deck(raw.get("team_deck")),
         "opponent_deck": clean_deck(raw.get("opponent_deck") or raw.get("opp_deck"))}
    b["events"], b["flipped"] = orient_own(raw.get("events") or [])
    return b


def load_tests():
    allc = load_battles(COURSE)
    t1 = [convert_own(b, "T1") for b in allc if b["source_file"] == FINAL_TEST_FILE]
    t2 = [convert_own(b, "T2") for b in allc if b["source_file"] != FINAL_TEST_FILE]
    seen, t3, draws = set(), [], 0
    files = sorted(glob.glob(str(ROOT / "event_policy/data/raw/*.json"))) + sorted(glob.glob(str(ROOT / "event_policy/data/fresh/*.json")))
    for f in files:
        data = json.load(open(f, encoding="utf-8-sig"))
        for r in (data if isinstance(data, list) else [data]):
            tag = str(r.get("battle_tag", ""))
            if not tag or tag in seen or not r.get("events"):
                continue
            seen.add(tag)
            tc, oc = r.get("team_crowns"), r.get("opponent_crowns")
            if tc is None or oc is None or int(tc) == int(oc):
                draws += 1
                continue
            r = dict(r)
            r["winner"] = "team" if int(tc) > int(oc) else "opponent"
            t3.append(convert_own(r, "T3"))
    return {"T1": t1, "T2": t2, "T3": t3}, {"T3_files": len(files), "T3_unique_tags": len(seen), "T3_dropped_draw_or_missing": draws}


def compact_to_dict(t):
    tag, lab, td, od, e, bt = t
    return {"battle_tag": tag, "source_file": "corpus", "winner": "team" if lab else "opponent",
            "team_deck": td, "opponent_deck": od,
            "events": [make_event("team" if s == 0 else "opponent", c, ab, tk, x, y) for s, c, ab, tk, x, y in e]}
