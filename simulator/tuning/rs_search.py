"""rs (2026-12-09): decision-time rollout search with crforge forks (NEW file; nothing existing is changed).

RSPolicy   = bs_policy.BSBatchPolicy greedy (identical decode) + optional top-K (card, cell) candidates per request.
Searcher   = forks the main battle (VectorBattle.fork_from) into a rollout vector, one target per candidate (+ WAIT)
             and repetition, plays the candidate at the live submit delay, then both seats follow greedy pre_v3
             (look every 0.5 s, no latency, immediate submit, lock 1 s, tau) for H s, and scores each target.
SearchRouter = the policy object handed to bs_harness.run / flt_harness.run: base decisions by seat, then the search
             seat's would-be plays (p_play >= tau) are replaced by the best candidate (or WAIT).

Information: mode "priv" forks the battle as it is (seat -1: true enemy hand order, in-flight enemy commands);
mode "fair" forks as the searching seat knows it (seat k: enemy in-flight commands withdrawn, enemy unseen cards
re-dealt in a random order).  Both: battle random numbers reseeded per fork; enemy elixir is the true one (crforge
keeps it in a seat's fork; with opp_info perfect it is inferable from the play history up to cap leaks).  Rollout
histories are the searching seat's own history (the opponent's view is that history flipped)."""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

import crforge_env
import bs_harness as BH
import policy_batch as PB
import simcore as sc
from bs_policy import BSBatchPolicy

_VB = crforge_env.VectorBattle
VREF = []


class _CapVB(_VB):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        VREF.append(self)


def patch_capture():
    crforge_env.VectorBattle = _CapVB


SLOT = 576
OWN_HALF = BH.OWN_HALF
UV_CLASS = {"hog-rider": 4.0, "musketeer": 4.0, "cannon": 3.0, "ice-golem": 2.0, "ice-spirit": 1.0, "skeleton": 1 / 3}


class RSPolicy(BSBatchPolicy):
    """Greedy decode as BSBatchPolicy (plain checkpoint; the 3x3-window scores of all rows / cards computed in one
    batched op and argmaxed on the CPU, same arithmetic); r["want_cands"] = K adds d["cands"]: the greedy play
    first, then the best (card, cell) pairs by p_card x 3x3-window mass over affordable cards (2 cells per card at
    least 4 cells apart), K in all."""

    @torch.no_grad()
    def decide_batch(self, reqs, fast=False):
        if not reqs:
            return []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(fast) and str(self.dev).startswith("cuda")):
            return self._decide(reqs)

    @torch.no_grad()
    def _decide(self, reqs):
        assert self.mode == "greedy" and not self.is_bs
        samples = []
        for r in reqs:
            self.pol.events = r["hist"].events
            d = self.pol.sample(r["t"], r["hand"], r["next"], r["elixir"])
            d["is_hog26"] = set(r["hand"]) <= PB.HOG26_SET
            samples.append(d)
        self.pol.events = []
        A = PB.tensorize(samples, self.pol.vocab)
        A["h_var"][:] = 0
        A["hand_var"][:] = 0
        b = {k: torch.as_tensor(v).to(self.dev) for k, v in A.items()}
        n = len(reqs)
        b["nlab"] = torch.zeros(n, dtype=torch.long, device=self.dev)
        b["tbin"] = b["nlab"]
        tm = self.pol.timing_model
        p_play = tm.probs(tm(b)[0])[:, 0].float().cpu().numpy()
        logits, lp = self.pol.card_model.all_placements(b)
        self.forward_calls += 1
        self.rows += n
        p_card = logits.softmax(-1).float().cpu().numpy()
        P = lp.float().exp().view(n * lp.shape[1], 1, PB.H, PB.W)
        Wd = (F.avg_pool2d(P, 3, 1, 1, count_include_pad=True) + 1e-6 * P).view(n, -1, PB.H, PB.W).cpu().numpy()
        out = []
        for i, r in enumerate(reqs):
            hand, el = r["hand"], r["elixir"]
            o = {"t": float(r["t"]), "p_play": float(p_play[i]), "tau": float(r["tau"]), "play": False, "card": None,
                 "slot_index": None, "x": None, "y": None, "reason": "timing_below_threshold"}
            out.append(o)
            if p_play[i] < o["tau"]:
                continue
            pick = None
            for k in np.argsort(-p_card[i]):
                if el is None or float(el) >= PB.cost_of(hand[k]):
                    pick = int(k)
                    break
            if pick is None:
                o["reason"] = "no_affordable_card"
                continue
            legal = r.get("legal")
            m = np.ones((PB.H, PB.W), bool) if legal is None else np.ascontiguousarray(legal(hand[pick]), dtype=bool)
            if not m.any():
                o["reason"] = "no_legal_cell"
                continue
            cell = int(np.where(m, Wd[i, pick], -1.0).argmax())
            o.update({"card": hand[pick], "slot_index": pick, "x": cell % PB.W, "y": cell // PB.W, "play": True,
                      "reason": "play"})
            K = int(r.get("want_cands") or 0)
            if K:
                cands = [(hand[pick], cell % PB.W, cell // PB.W, float(p_card[i][pick]))]
                pool = []
                for c in range(4):
                    if hand[c] in hand[:c] or (el is not None and float(el) < PB.cost_of(hand[c])):
                        continue
                    mc = np.ascontiguousarray(legal(hand[c]), dtype=bool) if legal is not None else np.ones((PB.H, PB.W), bool)
                    if not mc.any():
                        continue
                    w = np.where(mc, Wd[i, c], -1.0)
                    taken = [(x, y) for (cc, x, y, _) in cands if cc == hand[c]]
                    for _ in range(2):
                        for (x0, y0) in taken:
                            w[max(0, y0 - 3):y0 + 4, max(0, x0 - 3):x0 + 4] = -1.0
                        j = int(w.argmax())
                        if w.flat[j] <= 0:
                            break
                        x, y = j % PB.W, j // PB.W
                        pool.append((hand[c], x, y, float(p_card[i][c] * w.flat[j])))
                        taken.append((x, y))
                pool.sort(key=lambda q: -q[3])
                for q in pool:
                    if len(cands) >= K:
                        break
                    if not any(q[0] == cc and abs(q[1] - x) + abs(q[2] - y) <= 1 for (cc, x, y, _) in cands):
                        cands.append(q)
                o["cands"] = [(c, int(x), int(y)) for (c, x, y, _) in cands]
        return out


class Searcher:
    def __init__(self, pol, dtk, n_slots, threads=1, K=6, H=10.0, reps=1, mode="priv", we=0.2, wb=0.2,
                 sub_delay=0.83, lock=1.0, tau=0.08, seed=0, deck=None):
        from crforge_env import LadderConfig
        self.pol, self.K, self.reps, self.mode, self.we, self.wb, self.tau = pol, K, reps, mode, we, wb, tau
        self.n_slots = n_slots
        self.deck = list(deck or sc.HOG26_CF)
        self.Rs = {}
        self.mk_vec = lambda m: _VB(m, threads, install=str(BH.INSTALL), tables=str(BH.TABLES),
                                    config=LadderConfig(decision_ticks=dtk, max_ticks=8000))
        self.R = self.vec(16)
        s = self.s = self.R.schema
        self.voc = list(self.R.vocabulary)
        hx = lambda k: int(np.ravel(s.header[k])[0])
        self.Hd = {k: hx(k) for k in ("tick", "elixir", "next_card", "entity_count", "own_left_hp", "own_right_hp",
                                      "own_king_hp", "enemy_left_hp", "enemy_right_hp", "enemy_king_hp")}
        self.HAND = np.ravel(s.header["hand_card"]).astype(int)
        self.HPEND = np.ravel(s.header["hand_pending"]).astype(int)
        self.I = [int(np.ravel(s.info[k])[0]) for k in ("illegal_0", "illegal_1")]
        self.per = 2 // dtk
        self.Hs = int(round(H / 0.1))
        self.sub = int(math.ceil(sub_delay / 0.1 - 1e-9))
        self.lk = int(round(lock / 0.1))
        uv = np.zeros(len(self.voc))
        for j, nm in enumerate(self.voc):
            try:
                cls = sc.unit_class(nm)
            except Exception:
                cls = None
            if cls is not None:
                uv[j] = UV_CLASS.get(cls, 1.0)
        self.uv = uv
        self.rng = np.random.default_rng([int(seed), 4242])
        self.stats = {"searches": 0, "wall": 0.0, "fork_s": 0.0, "step_s": 0.0, "pol_s": 0.0, "rows": 0, "targets": 0}
        self.log = []

    # ---------------------------------------------------------------------------------------------------- helpers
    def vec(self, n):
        """The smallest rollout vector (16, 32, ... n_slots) holding n targets (idle targets are stepped too)."""
        m = 16
        while m < n and m < self.n_slots:
            m *= 2
        m = min(max(m, n), self.n_slots) if n > 16 else 16
        if m not in self.Rs:
            R = self.mk_vec(m)
            R.reset([290000] * m, self.deck, self.deck)
            self.Rs[m] = R
        return self.Rs[m]

    def hand_of(self, o):
        ids = o[self.HAND]
        if (ids < 0).any() or o[self.HPEND].any():
            return None
        return [sc.card_k(self.voc[int(c)]) for c in ids]

    def legal_fn(self, mrow, hand):
        def legal(card):
            q = hand.index(card)
            cm = sc.seg_to_cell_mask(mrow[1 + q * SLOT: 1 + (q + 1) * SLOT])
            return cm if card in sc.ANYWHERE_CARDS_K else cm & OWN_HALF
        return legal

    def make_action(self, j, q, card, x, y):
        o = self.R.observations[j, q]
        ids = o[self.HAND]
        hand = [sc.card_k(self.voc[int(c)]) if c >= 0 and not o[self.HPEND[k]] else None for k, c in enumerate(ids)]
        if card not in hand:
            return None
        k = hand.index(card)
        cm = sc.seg_to_cell_mask(self.R.masks[j, q, 1 + k * SLOT: 1 + (k + 1) * SLOT])
        if card not in sc.ANYWHERE_CARDS_K:
            cm = cm & OWN_HALF
        if not cm[y, x]:
            nl = sc.nearest_legal(cm, x, y)
            if nl is None:
                return None
            x, y = nl
        col, row = sc.cell_to_own_tile(x, y)
        return int(self.s.play(k, col, row)), x, y

    def value(self, j, k):
        H = self.Hd
        o, oo = self.R.observations[j, k], self.R.observations[j, 1 - k]
        own = [float(o[H[q]]) for q in ("own_left_hp", "own_right_hp", "own_king_hp")]
        en = [float(o[H[q]]) for q in ("enemy_left_hp", "enemy_right_hp", "enemy_king_hp")]
        cr = lambda t: 3 if t[2] <= 0 else int(t[0] <= 0) + int(t[1] <= 0)
        v = (sum(max(0.0, x) for x in own) - sum(max(0.0, x) for x in en)) / 1000.0 + 2.0 * (cr(en) - cr(own))
        el = (float(o[H["elixir"]]) - float(oo[H["elixir"]])) / 1e4
        n = int(o[H["entity_count"]])
        bd = 0.0
        if n:
            c = self.s.columns(o)
            kind = np.asarray(c["kind"][:n]); side = np.asarray(c["side"][:n]); row = np.asarray(c["row"][:n])
            hp = np.asarray(c["hp"][:n], float); mx = np.maximum(np.asarray(c["max_hp"][:n], float), 1.0)
            u = ((kind == 1) | (kind == 2)) * self.uv[row] * np.clip(hp / mx, 0, 1)
            bd = float(u[side == 0].sum() - u[side == 1].sum())
        return v + self.we * el + self.wb * bd, v

    # ---------------------------------------------------------------------------------------------------- search
    def search(self, V, items):
        """items: dicts env, seat, hist (History, seat frame), cands [(card, x, y)], t.  Returns per item
        (best index; len(cands) = WAIT, mean values per option)."""
        t0 = time.time()
        res = [[[] for _ in range(len(it["cands"]) + 1)] for it in items]
        raw = [[[] for _ in range(len(it["cands"]) + 1)] for it in items]
        tasks = [(a, c, r) for a, it in enumerate(items) for c in range(len(it["cands"]) + 1) for r in range(self.reps)]
        for b0 in range(0, len(tasks), self.n_slots):
            self._run(V, items, tasks[b0:b0 + self.n_slots], res, raw)
        out = []
        for a, it in enumerate(items):
            m = [float(np.mean(x)) for x in res[a]]
            best = int(np.argmax(m))
            if m[best] <= m[0] + 1e-9:
                best = 0
            out.append((best, m))
            self.log.append({"g": it.get("g"), "seat": it["seat"], "t": round(it["t"], 2), "cands": it["cands"],
                             "vals": [round(x, 3) for x in m], "raw": [round(float(np.mean(x)), 3) for x in raw[a]],
                             "best": best})
        self.stats["searches"] += len(items)
        self.stats["wall"] += time.time() - t0
        return out

    def _run(self, V, items, tasks, res, raw):
        n = len(tasks)
        R = self.R = self.vec(n)
        tf = time.time()
        by = {}
        for j, (a, c, r) in enumerate(tasks):
            by.setdefault(a, []).append(j)
        for a, js in by.items():
            it = items[a]
            sd = [int(x) for x in self.rng.integers(1, 2 ** 40, size=len(js))]
            if self.mode == "priv":
                R.fork_from(V, int(it["env"]), -1, js, seeds=sd)
            else:
                sh = [int(x) for x in self.rng.integers(1, 2 ** 40, size=len(js))]
                R.fork_from(V, int(it["env"]), int(it["seat"]), js, shuffles=sh, seeds=sd)
        self.stats["fork_s"] += time.time() - tf
        self.stats["targets"] += n
        st_ = []
        for j, (a, c, r) in enumerate(tasks):
            it = items[a]
            k = it["seat"]
            h0 = PB.History(); h0.events = list(it["hist"].events)
            h1 = PB.History()
            h1.events = sorted([(e[0], 1 - e[1], e[2], e[3], sc.GRID_W - 1 - e[4], sc.GRID_H - 1 - e[5]) for e in h0.events])
            hs = [None, None]
            hs[k], hs[1 - k] = h0, h1
            wait = c >= len(it["cands"])
            lock = [0, 0]
            lock[k] = 5 if wait else self.lk
            st_.append({"k": k, "hs": hs, "lock": lock, "cand": None if wait else it["cands"][c], "done": False,
                        "pend": [None, None]})
        for st in range(self.Hs):
            obs = R.observations
            actions = np.zeros((R.count, 2), np.int32)
            reqs, who = [], []
            for j, S in enumerate(st_):
                if S["done"]:
                    continue
                k = S["k"]
                if S["cand"] is not None and st == self.sub:
                    a_ = self.make_action(j, k, *S["cand"])
                    if a_ is not None:
                        actions[j, k] = a_[0]
                        S["pend"][k] = (S["cand"][0], a_[1], a_[2])
                if st % 5:
                    continue
                for q in (0, 1):
                    if st < S["lock"][q] or actions[j, q]:
                        continue
                    o = obs[j, q]
                    hand = self.hand_of(o)
                    if hand is None:
                        continue
                    el = math.floor(o[self.Hd["elixir"]] / 10000.0 + 1e-9)
                    reqs.append({"hist": S["hs"][q], "t": o[self.Hd["tick"]] / 20.0, "hand": hand,
                                 "next": sc.card_k(self.voc[int(o[self.Hd["next_card"]])]), "elixir": el, "tau": self.tau,
                                 "legal": self.legal_fn(R.masks[j, q].copy(), hand), "g": 0, "seat": q})
                    who.append((j, q))
            if reqs:
                tp = time.time()
                for (j, q), d in zip(who, self.pol.decide_batch(reqs, fast=True)):
                    if d["play"]:
                        a_ = self.make_action(j, q, d["card"], int(d["x"]), int(d["y"]))
                        if a_ is not None:
                            actions[j, q] = a_[0]
                            st_[j]["pend"][q] = (d["card"], a_[1], a_[2])
                            st_[j]["lock"][q] = st + self.lk
                self.stats["pol_s"] += time.time() - tp
                self.stats["rows"] += len(reqs)
            tick = obs[:, 0, self.Hd["tick"]].copy()
            ill0 = R.infos[:, self.I].copy()
            ts = time.time()
            for p in range(self.per):
                R.step(actions if p == 0 else np.zeros_like(actions))
                if p == 0:
                    ill1 = R.infos[:, self.I].copy()
                for j, S in enumerate(st_):
                    if not S["done"] and R.dones[j]:
                        S["done"] = True
                        S["val"] = self.value(j, S["k"])
            self.stats["step_s"] += time.time() - ts
            for j, S in enumerate(st_):
                for q in (0, 1):
                    P = S["pend"][q]
                    if P is None:
                        continue
                    S["pend"][q] = None
                    if ill1[j, q] > ill0[j, q]:
                        continue
                    t = tick[j] / 20.0
                    S["hs"][q].add(t, 0, P[0], P[1], P[2])
                    S["hs"][1 - q].add(t, 1, P[0], sc.GRID_W - 1 - P[1], sc.GRID_H - 1 - P[2])
            if all(S["done"] for S in st_):
                break
        for j, (a, c, r) in enumerate(tasks):
            S = st_[j]
            if not S["done"]:
                S["val"] = self.value(j, S["k"])
            res[a][c].append(S["val"][0])
            raw[a][c].append(S["val"][1])


class SearchRouter:
    """Policy for the harness: by_seat {seat: RSPolicy}; the search seat's would-be plays go through searcher
    (searched with probability frac).  Game g must sit in env g of the main vector (n_envs == n_games)."""

    def __init__(self, by_seat, search_seat, searcher, frac=1.0, K=6, seed=0):
        self.by_seat, self.ss, self.searcher, self.frac, self.K = by_seat, search_seat, searcher, frac, K
        self.dev = next(iter(by_seat.values())).dev
        self.rng = np.random.default_rng([int(seed), 4343])
        self.changed = {"searched": 0, "kept": 0, "other_play": 0, "wait": 0}
        self.t_print = time.time()

    @property
    def pol(self):
        return self.by_seat[self.ss].pol

    @property
    def forward_calls(self):
        return sum(p.forward_calls for p in set(self.by_seat.values()))

    @property
    def rows(self):
        return sum(p.rows for p in set(self.by_seat.values()))

    def decide_batch(self, reqs):
        out = [None] * len(reqs)
        groups = {}
        for i, r in enumerate(reqs):
            groups.setdefault(int(r.get("seat", 0)), []).append(i)
        for seat, idx in groups.items():
            sub = [reqs[i] for i in idx]
            if seat == self.ss and self.searcher is not None:
                for r in sub:
                    r["want_cands"] = self.K
            for i, d in zip(idx, self.by_seat[seat].decide_batch(sub)):
                out[i] = d
        if self.searcher is None:
            return out
        items = []
        for i, r in enumerate(reqs):
            d = out[i]
            if int(r.get("seat", 0)) == self.ss and d["play"] and d.get("cands") and self.rng.random() < self.frac:
                items.append({"env": int(r["g"]), "g": int(r["g"]), "seat": self.ss, "hist": r["hist"],
                              "cands": d["cands"], "t": float(r["t_look"]), "ri": i})
        if not items:
            return out
        V = VREF[-1]
        for it, (best, m) in zip(items, self.searcher.search(V, items)):
            d = out[it["ri"]]
            self.changed["searched"] += 1
            if best == 0:
                self.changed["kept"] += 1
            elif best == len(it["cands"]):
                self.changed["wait"] += 1
                d["play"] = False
                d["reason"] = "search_wait"
            else:
                self.changed["other_play"] += 1
                card, x, y = it["cands"][best]
                d.update({"card": card, "x": int(x), "y": int(y), "slot_index": reqs[it["ri"]]["hand"].index(card)})
        if time.time() - self.t_print > 60:
            self.t_print = time.time()
            st = self.searcher.stats
            print("[rs] t_game %.1f | searches %d, %.3f s each | fork %.0f s, step %.0f s, pol %.0f s, rows %d, targets %d | %s" % (
                items[0]["t"], st["searches"], st["wall"] / max(1, st["searches"]), st["fork_s"], st["step_s"], st["pol_s"],
                st["rows"], st["targets"], self.changed), flush=True)
        return out
