"""v2 features: course features + elixir accounting + deck summaries + matchup target encoding + proxies.
Input: course battle dict in the canonical frame (see common.py). Needs only numpy + course src/features.py."""
import math
import runpy
from pathlib import Path
import numpy as np
import json
try:
    from src.features import perspective_features, normalize_card
except ImportError:
    from course_features import perspective_features, normalize_card

HERE = Path(__file__).resolve().parent
_c2e_file = Path.home() / "katacr-reproduction/KataCR/katacr/constants/card_list.py"
COST = {}
if (HERE / "card_cost.json").exists():
    COST.update(json.load(open(HERE / "card_cost.json")))
elif _c2e_file.exists():
    COST.update(runpy.run_path(str(_c2e_file))["card2elixir"])
COST.update({"berserker": 2, "vines": 3, "void": 3, "goblinstein": 5, "boss-bandit": 6, "rune-giant": 4, "suspicious-bush": 2,
             "goblin-demolisher": 4, "goblin-curse": 2, "ronin": 4, "spirit-empress": 6, "goblin-machine": 5, "mirror": 4})
SPELLS = set("arrows fireball zap the-log rocket lightning poison freeze rage mirror clone tornado earthquake giant-snowball barbarian-barrel royal-delivery goblin-barrel graveyard goblin-curse void vines".split())
BUILDINGS = set("cannon tesla inferno-tower bomb-tower mortar x-bow tombstone goblin-hut barbarian-hut furnace elixir-collector goblin-cage goblin-drill".split())
WINCON = set("hog-rider royal-giant giant golem lava-hound balloon x-bow mortar graveyard goblin-barrel miner ram-rider battle-ram royal-hogs wall-breakers elixir-golem electro-giant goblin-giant skeleton-barrel goblin-drill giant-skeleton rune-giant goblinstein three-musketeers sparky".split())


def cost(c):
    return float(COST.get(c, 4))


def regen(t0, t1):
    """elixir generated in [t0, t1] seconds (single 0-120, double 120-240, triple after)."""
    out = 0.0
    for a, b, r in ((0, 120, 1 / 2.8), (120, 240, 2 / 2.8), (240, 1e9, 3 / 2.8)):
        lo, hi = max(t0, a), min(t1, b)
        if hi > lo:
            out += (hi - lo) * r
    return out


def _side_events(events, side, cutoff):
    return sorted((e for e in events if e.get("side") == side and float(e.get("t_sec", 1e9)) <= cutoff), key=lambda e: e["t_sec"])


def _orient(e, side):
    if e.get("x") is None or e.get("row") is None:
        return None
    x = float(e["x"]) / 18000.0
    row = float(e["row"])
    if side == "opponent":
        x, row = 1 - x, 33 - row
    return x, (row - 1) / 31.0


def elixir(evs, cutoff):
    el, t, spent, leaked, deficit, last30 = 5.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for e in evs:
        if e.get("is_ability") or not e.get("card"):
            continue
        tt = float(e["t_sec"])
        g = regen(t, tt)
        room = 10.0 - el
        if g > room:
            leaked += g - room
            g = room
        el += g
        c = cost(e["card"])
        el -= c
        spent += c
        if tt > cutoff - 30:
            last30 += c
        if el < 0:
            deficit -= el
            el = 0.0
        t = tt
    g = regen(t, cutoff)
    room = 10.0 - el
    if g > room:
        leaked += g - room
        g = room
    return {"spent": spent, "leaked": leaked, "now": el + g, "deficit": deficit, "spent_last30": last30}


def deck_summary(deck):
    cards = [normalize_card(c) for c in deck]
    if not cards:
        return {"deck_avg_cost": 0.0, "deck_cycle4": 0.0, "deck_spells": 0.0, "deck_buildings": 0.0, "deck_wincons": 0.0, "deck_known": 0.0}
    cs = sorted(cost(c) for c in cards)
    return {"deck_avg_cost": sum(cs) / len(cs), "deck_cycle4": sum(cs[:4]), "deck_spells": float(sum(c in SPELLS for c in cards)),
            "deck_buildings": float(sum(c in BUILDINGS for c in cards)), "deck_wincons": float(sum(c in WINCON for c in cards)), "deck_known": 1.0}


def proxies(own, opp_times, side, cutoff):
    f = {"spell_on_tower": 0.0, "wincon_plays": 0.0, "wincon_unanswered": 0.0,
         "press_left": 0.0, "press_right": 0.0, "def_left": 0.0, "def_right": 0.0}
    for e in own:
        c = e.get("card")
        if not c or e.get("is_ability"):
            continue
        o = _orient(e, side)
        if c in SPELLS and o is not None and o[1] >= 0.75:
            f["spell_on_tower"] += 1
        if c in WINCON:
            f["wincon_plays"] += 1
            t = float(e["t_sec"])
            if t + 5 <= cutoff and not any(t < u <= t + 5 for u in opp_times):
                f["wincon_unanswered"] += 1
        if o is not None:
            lane = "left" if o[0] < 0.5 else "right"
            f[("press_" if o[1] > 0.5 else "def_") + lane] += cost(c)
    f["press_max_lane"] = max(f["press_left"], f["press_right"])
    return f


GROUPS = ("elixir", "deck", "te", "proxy")


def extra_features(battle, perspective, cutoff, groups=GROUPS, te=None):
    other = "opponent" if perspective == "team" else "team"
    ev = list(battle.get("events") or [])
    own, opp = _side_events(ev, perspective, cutoff), _side_events(ev, other, cutoff)
    out = {"cutoff": float(cutoff)}
    if "elixir" in groups:
        a, b = elixir(own, cutoff), elixir(opp, cutoff)
        for k in a:
            out["own_el_" + k] = a[k]
            out["opp_el_" + k] = b[k]
            out["diff_el_" + k] = a[k] - b[k]
    if "deck" in groups:
        a = deck_summary(battle.get(perspective + "_deck", []))
        b = deck_summary(battle.get(other + "_deck", []))
        for k in a:
            out["own_" + k] = a[k]
            out["opp_" + k] = b[k]
        out["diff_deck_avg_cost"] = a["deck_avg_cost"] - b["deck_avg_cost"]
    if "proxy" in groups:
        a = proxies(own, [float(e["t_sec"]) for e in opp], perspective, cutoff)
        b = proxies(opp, [float(e["t_sec"]) for e in own], other, cutoff)
        for k in a:
            out["own_px_" + k] = a[k]
            out["opp_px_" + k] = b[k]
            out["diff_px_" + k] = a[k] - b[k]
    if "te" in groups and te is not None:
        out.update(te.features(battle.get(perspective + "_deck", []), battle.get(other + "_deck", [])))
    return out


def features_v2(battle, perspective, cutoff, groups=GROUPS, te=None):
    f = perspective_features(battle, perspective, cutoff)
    f.update(extra_features(battle, perspective, cutoff, groups, te))
    return f


class MatchupTE:
    """Smoothed logit win rates of cards and card-vs-card pairs, symmetric by construction."""

    def __init__(self, vocab, card_w, card_g, pair_w, pair_g, m_card=50.0, m_pair=100.0):
        self.vocab, self.cw, self.cg, self.pw, self.pg = vocab, card_w, card_g, pair_w, pair_g
        self.mc, self.mp = m_card, m_pair

    @staticmethod
    def fit(decks_team, decks_opp, labels, vocab):
        V = len(vocab)
        cw, cg, pw, pg = np.zeros(V), np.zeros(V), np.zeros((V, V)), np.zeros((V, V))
        for td, od, y in zip(decks_team, decks_opp, labels):
            a = [vocab[c] for c in set(map(normalize_card, td)) if c in vocab]
            b = [vocab[c] for c in set(map(normalize_card, od)) if c in vocab]
            for i in a:
                cw[i] += y
                cg[i] += 1
            for j in b:
                cw[j] += 1 - y
                cg[j] += 1
            for i in a:
                for j in b:
                    pw[i, j] += y
                    pg[i, j] += 1
                    pw[j, i] += 1 - y
                    pg[j, i] += 1
        return MatchupTE(vocab, cw, cg, pw, pg)

    def features(self, own_deck, opp_deck):
        a = [self.vocab[c] for c in set(map(normalize_card, own_deck)) if c in self.vocab]
        b = [self.vocab[c] for c in set(map(normalize_card, opp_deck)) if c in self.vocab]
        lg = lambda w, g, m: math.log((w + 0.5 * m) / (g - w + 0.5 * m))
        ca = [lg(self.cw[i], self.cg[i], self.mc) for i in a]
        cb = [lg(self.cw[j], self.cg[j], self.mc) for j in b]
        pr = [lg(self.pw[i, j], self.pg[i, j], self.mp) for i in a for j in b]
        f = {"te_own_card": float(np.mean(ca)) if ca else 0.0, "te_opp_card": float(np.mean(cb)) if cb else 0.0,
             "te_pair": float(np.mean(pr)) if pr else 0.0, "te_pair_max": float(np.max(pr)) if pr else 0.0,
             "te_pair_min": float(np.min(pr)) if pr else 0.0}
        f["te_card_diff"] = f["te_own_card"] - f["te_opp_card"]
        return f
