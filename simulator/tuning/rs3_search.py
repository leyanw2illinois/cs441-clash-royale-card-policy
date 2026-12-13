"""rs3 (2026-12-10): rollout search vs FirstLight with FirstLight's REAL network as the rollout opponent
("best response to a known opponent").  NEW file; rs_search / flt_fl are only imported.

FLRollSearcher(pol, n_slots, flroll, reg, seed0, pre=None, check=0, **Searcher kwargs)
  - same fork / candidate / leaf as rs_search.Searcher (dtk 1, fair or priv fork, K options + WAIT, one rollout each);
  - the searching seat (0) is rolled with pol (RSPolicy) exactly as rs_search (looks every 0.5 s, lock, submit delay);
  - seat 1 is a deep copy of the real game's FLGame (tensorizer history + LSTM state) stepped every 5 ticks through
    flroll (an FLBatch sharing the evaluation model), its plays converted with the copy's own adapter (to_crforge);
    an FL play decided at the fork tick but not yet applied in the main game is applied at the first rollout tick;
  - rollouts step tick by tick (FL needs the 5-tick grid); our seat acts on even ticks as in rs_search.
clone_fl(G, owner): deepcopy of an FLGame sharing the model, catalogs and schema (memo), owner swapped.
Determinism check (check > 0): for games whose pre-step FL state was saved at a 10-tick boundary (RegFL.step), the saved
copy is stepped on a PRIV fork of the main game at that tick and its action compared with the real FL's action."""
import copy
import json
import math
import time

import types

import numpy as np

import rs_search as RS
import policy_batch as PB
import simcore as sc

FL_TICKS = 5
copy._deepcopy_dispatch.setdefault(types.MappingProxyType, copy._deepcopy_atomic)   # read-only mappings: share


def clone_fl(G, owner):
    memo = {id(G.B): owner}
    keep = []
    tz = G.tz
    for obj, names in ((tz, ("catalog", "config", "deck", "card_costs", "ability_id_by_vocab_id")),
                       (G.seat, ("schema", "vocab", "s", "voc", "H", "deck", "opp_deck", "flags"))):
        if obj is None:
            continue
        for nm in names:
            v = obj.__dict__.get(nm) if hasattr(obj, "__dict__") else None     # stored attributes only (no properties)
            if v is not None:
                memo[id(v)] = v
                keep.append(v)
    Gc = copy.deepcopy(G, memo)
    Gc.seat.__dict__.pop("to_crforge", None)
    return Gc


class FLRollSearcher(RS.Searcher):
    def __init__(self, pol, n_slots, flroll, reg, seed0, pre=None, check=0, **kw):
        super().__init__(pol, 1, n_slots, **kw)
        self.fl, self.reg, self.seed0, self.pre = flroll, reg, seed0, (pre if pre is not None else {})
        self.check_left = int(check)
        self.chk = {"n": 0, "same_action": 0, "same_obs": 0, "diffs": []}
        self.stats.update({"fl_s": 0.0, "clone_s": 0.0, "fl_acts": 0, "fl0_applied": 0})
        self.Rchk = None

    # ---------------------------------------------------------------- determinism check
    def _check(self, V, it):
        seed = self.seed0 + int(it["g"])
        p = self.pre.pop(seed, None)
        if p is None or len(p) < 4:
            return
        tick_now = int(V.observations[int(it["env"]), 1, self.Hd["tick"]])
        if p[0] != tick_now:
            return
        if self.Rchk is None:
            self.Rchk = self.mk_vec(16)
            self.Rchk.reset([290000] * 16, self.deck, self.deck)
        self.Rchk.fork_from(V, int(it["env"]), -1, [0], seeds=[12345])
        of, mf = self.Rchk.observations[0, 1].copy(), self.Rchk.masks[0, 1].copy()
        r2 = self.fl.step([(p[1], of, mf, p[0])])[0]
        same = json.dumps(r2, sort_keys=True, default=str) == json.dumps(p[3], sort_keys=True, default=str)
        so = bool(np.array_equal(of, p[2]))
        self.chk["n"] += 1
        self.chk["same_action"] += int(same)
        self.chk["same_obs"] += int(so)
        if not same and len(self.chk["diffs"]) < 3:
            self.chk["diffs"].append({"seed": seed, "tick": p[0], "real": str(p[3])[:200], "clone": str(r2)[:200],
                                      "same_obs": so})
        self.check_left -= 1

    def search(self, V, items):
        if self.check_left > 0:
            for it in items:
                if self.check_left > 0:
                    self._check(V, it)
        return super().search(V, items)

    # ---------------------------------------------------------------- rollouts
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
        tc = time.time()
        obs = R.observations
        st_ = []
        for j, (a, c, r) in enumerate(tasks):
            it = items[a]
            k = int(it["seat"])
            G = self.reg[self.seed0 + int(it["g"])]
            tick0 = int(obs[j, 0, self.Hd["tick"]])
            h = PB.History(); h.events = list(it["hist"].events)
            wait = c >= len(it["cands"])
            la = getattr(G, "last_act", None)
            st_.append({"k": k, "h": h, "lock": 5 if wait else self.lk, "cand": None if wait else it["cands"][c],
                        "done": False, "pend": None, "fl": clone_fl(G, self.fl), "flpend": None,
                        "fl0": la[1:] if (la is not None and la[0] == tick0 and la[1]) else None})
        self.stats["clone_s"] += time.time() - tc
        HT = self.Hd["tick"]
        for tt in range(self.Hs * self.per):
            obs = R.observations
            actions = np.zeros((R.count, 2), np.int32)
            tick = obs[:, 0, HT].copy()
            st = tt // self.per
            # ---- our seat (rs_search logic on its 0.1 s grid)
            if tt % self.per == 0:
                reqs, who = [], []
                for j, S in enumerate(st_):
                    if S["done"]:
                        continue
                    k = S["k"]
                    if S["cand"] is not None and st == self.sub:
                        a_ = self.make_action(j, k, *S["cand"])
                        if a_ is not None:
                            actions[j, k] = a_[0]
                            S["pend"] = (S["cand"][0], a_[1], a_[2])
                    if st % 5 or st < S["lock"] or actions[j, k]:
                        continue
                    o = obs[j, k]
                    hand = self.hand_of(o)
                    if hand is None:
                        continue
                    el = math.floor(o[self.Hd["elixir"]] / 10000.0 + 1e-9)
                    reqs.append({"hist": S["h"], "t": o[HT] / 20.0, "hand": hand,
                                 "next": sc.card_k(self.voc[int(o[self.Hd["next_card"]])]), "elixir": el, "tau": self.tau,
                                 "legal": self.legal_fn(R.masks[j, k].copy(), hand), "g": 0, "seat": k})
                    who.append(j)
                if reqs:
                    tp = time.time()
                    for j, d in zip(who, self.pol.decide_batch(reqs, fast=True)):
                        if d["play"]:
                            k = st_[j]["k"]
                            a_ = self.make_action(j, k, d["card"], int(d["x"]), int(d["y"]))
                            if a_ is not None:
                                actions[j, k] = a_[0]
                                st_[j]["pend"] = (d["card"], a_[1], a_[2])
                                st_[j]["lock"] = st + self.lk
                    self.stats["pol_s"] += time.time() - tp
                    self.stats["rows"] += len(reqs)
            # ---- FirstLight (seat 1), every 5 ticks, batched over rollouts
            tq = time.time()
            fi = []
            for j, S in enumerate(st_):
                if S["done"]:
                    continue
                if tt == 0 and S["fl0"] is not None:
                    a, info = S["fl0"]
                    actions[j, 1] = a
                    S["flpend"] = (self.voc[int(obs[j, 1][self.HAND[info[0]]])], info[1], info[2])
                    self.stats["fl0_applied"] += 1
                    continue
                lo = S["fl"].last_ob
                if not S.get("fl_dead") and tick[j] % FL_TICKS == 0 and (lo is None or tick[j] > lo.tick):
                    fi.append(j)
            if fi:
                its = [(st_[j]["fl"], obs[j, 1], R.masks[j, 1], int(tick[j])) for j in fi]
                try:
                    rr = self.fl.step(its)
                except Exception as e:                  # e.g. a fair fork's resampled FL hand the adapter rejects
                    rr = []
                    for j, it_ in zip(fi, its):
                        try:
                            rr.append(self.fl.step([it_])[0])
                        except Exception as e2:
                            rr.append(None)
                            st_[j]["fl_dead"] = True        # FL passive for the rest of this rollout
                            self.stats["fl_err"] = self.stats.get("fl_err", 0) + 1
                            self.fl_err_msg = str(e2)[:160]
                for j, r in zip(fi, rr):
                    if r is None:
                        continue
                    self.stats["fl_acts"] += 1
                    a, info = st_[j]["fl"].seat.to_crforge(r, obs[j, 1], R.masks[j, 1])
                    if a:
                        actions[j, 1] = a
                        st_[j]["flpend"] = (self.voc[int(obs[j, 1][self.HAND[info[0]]])], info[1], info[2])
            self.stats["fl_s"] += time.time() - tq
            ill0 = R.infos[:, self.I].copy()
            ts = time.time()
            R.step(actions)
            ill1 = R.infos[:, self.I].copy()
            self.stats["step_s"] += time.time() - ts
            for j, S in enumerate(st_):
                if S["done"]:
                    continue
                t = tick[j] / 20.0
                if S["pend"] is not None and actions[j, 0]:
                    if ill1[j, 0] == ill0[j, 0]:
                        S["h"].add(t, 0, *S["pend"])
                    S["pend"] = None
                if S["flpend"] is not None and actions[j, 1]:
                    if ill1[j, 1] == ill0[j, 1]:
                        cf, col, row = S["flpend"]
                        x, y = sc.opp_tile_to_cell(col, row)
                        S["h"].add(t, 1, sc.card_k(cf), x, y)
                    S["flpend"] = None
                if R.dones[j]:
                    S["done"] = True
                    S["val"] = self.value(j, S["k"])
            if all(S["done"] for S in st_):
                break
        for j, (a, c, r) in enumerate(tasks):
            S = st_[j]
            if not S["done"]:
                S["val"] = self.value(j, S["k"])
            res[a][c].append(S["val"][0])
            raw[a][c].append(S["val"][1])
