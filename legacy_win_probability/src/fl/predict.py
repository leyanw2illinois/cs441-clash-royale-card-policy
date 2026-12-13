"""Win-probability curve for one battle. Needs numpy, lightgbm, joblib (+ course_features.py, feat2.py, card_cost.json here).

Copied from the FirstLight deploy bundle; only the imports and the model path
(artifacts/win_model_fl.joblib) were changed for this package layout.

    from src.fl.predict import predict_curve
    predict_curve(battle_dict)  # -> [(t_sec, p_team_wins), ...] for t = 0, 15, ..., 240

battle_dict: our battle JSON (team_deck, opponent_deck or opp_deck, events with side, card, is_ability,
t_tick or t_sec, x, y). Coordinates are rotated into the training frame automatically.
"""
import lzma
import statistics
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
from .course_features import perspective_features
from .feat2 import extra_features, MatchupTE

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE.parents[1] / "artifacts" / "win_model_fl.joblib"
TOWER = {"tower-princess", "cannoneer", "dagger-duchess", "royal-chef", "princess-tower", "king-tower"}
_M = {}


def _load():
    if not _M:
        m = joblib.load(MODEL_PATH)
        _M["booster"] = lgb.Booster(model_str=lzma.decompress(m["model_xz"]).decode())
        _M["index"] = {n: i for i, n in enumerate(m["feature_names"])}
        _M["grid"] = m["grid"]
        _M["groups"] = m["groups"]
        t = m["te"]
        _M["te"] = MatchupTE(t["vocab"], t["cw"], t["cg"], t["pw"], t["pg"])
    return _M


def _base(c):
    c = (c or "").strip().lower()
    for s in ("-ev1", "-ev2", "-hero"):
        if c.endswith(s):
            c = c[: -len(s)]
    return c


def _deck(d):
    out = []
    for c in d or []:
        c = (c or "").strip().lower()
        if c.endswith("-ev2"):
            c = c[:-4] + "-ev1"
        if _base(c) not in TOWER:
            out.append(c)
    return out[:8]


def prepare(battle):
    """Same conversion as fl/common.py convert_own: canonical frame = team at the top."""
    evs = battle.get("events") or []
    ys = {"team": [], "opponent": []}
    for e in evs:
        if not e.get("is_ability") and e.get("y") is not None and e.get("side") in ys:
            ys[e["side"]].append(e["y"])
    flip = bool(ys["team"] and ys["opponent"] and statistics.median(ys["team"]) < statistics.median(ys["opponent"]))
    out = []
    for e in evs:
        x, y = e.get("x"), e.get("y")
        if flip and x is not None and y is not None:
            x, y = 18000 - x, 32000 - y
        tick = e.get("t_tick")
        if tick is None:
            tick = round(float(e.get("t_sec", 0)) * 20)
        ab = bool(e.get("is_ability"))
        ev = {"side": e.get("side"), "card": None if ab else _base(e.get("card")), "is_ability": ab,
              "t_tick": int(tick), "t_sec": int(tick) / 20.0, "x": None, "y": None, "row": None}
        if not ab and x is not None and y is not None:
            ev["x"], ev["y"], ev["row"] = float(x), float(y), 32 - int(y) // 1000
        out.append(ev)
    return {"team_deck": _deck(battle.get("team_deck")), "opponent_deck": _deck(battle.get("opponent_deck") or battle.get("opp_deck")), "events": out}


def predict_curve(battle, grid=None, canonical=False):
    M = _load()
    b = battle if canonical else prepare(battle)
    grid = list(grid or M["grid"])
    X = np.zeros((2 * len(grid), len(M["index"])), np.float32)
    r = 0
    for t in grid:
        for p, o in (("team", "opponent"), ("opponent", "team")):
            f = perspective_features(b, p, t)
            f.update(extra_features(b, p, t, ("elixir", "deck", "proxy")))
            f.update(M["te"].features(b.get(p + "_deck", []), b.get(o + "_deck", [])))
            for k, v in f.items():
                j = M["index"].get(k)
                if j is not None:
                    X[r, j] = v
            r += 1
    pr = M["booster"].predict(X)
    p_team = 0.5 * (pr[0::2] + 1.0 - pr[1::2])
    return [(float(t), float(p)) for t, p in zip(grid, p_team)]
