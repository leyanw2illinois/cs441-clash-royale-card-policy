"""dg (2026-12-10): writes dg_harness.py = flt_harness.py (unchanged on disk) + the FirstLight shadow (dg_fl.DGBatch).
  python dg_mkharness.py      (re-run after any change; every anchor must match exactly once)
run(..., dg={"seats": [0] or [1] or [0, 1]}): a shadow FL observes seat k (0 = our learner, 1 = the real FL, for
validation) on the FL 5-tick grid; executed plays of that seat are fed back per window (dg_fl.py).  Per game,
rec["dg"]: s0 = shadow-0 plays [t, card, x, y (our cell frame), slot, elixir - reserved], n0 = shadow-0 act ticks,
dec = our decisions [t_look, play, card, x, y, p_play, latest shadow-0 output ([t] = wait)], v1 = shadow-1 vs real
FL agreement counts (same / real_play_sh_wait / real_wait_sh_play / diff_card / diff_cell) and first differences,
init_hand / reveal (seat 0 crforge hand at the start and the next-card sequence, for the card-cycle in dg_prep.py).
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "flt_harness.py").read_text().split("\n")


def find(sub):
    idx = [i for i, l in enumerate(src) if sub in l]
    assert len(idx) == 1, (sub, len(idx))
    return idx[0]


def ins(sub, code, after=True, ind=None):
    i = find(sub)
    if ind is None:
        ind = src[i][:len(src[i]) - len(src[i].lstrip())]
    lines = [ind + l if l else l for l in code.strip("\n").split("\n")]
    src[i + 1 if after else i:i + 1 if after else i] = lines


def rep(sub, new):
    i = find(sub)
    src[i] = src[i].replace(sub, new)


rep("shadow_ckpt=None, progress_every=60.0):", "shadow_ckpt=None, progress_every=60.0, dg=None):")
ins("self.flg = fl.game(s, voc, 1,", '''
self.sh, self.win, self.sh_out, self.pend_sub = {}, {0: [], 1: []}, None, None
self.dg = {"s0": [], "dec": [], "n0": 0, "sh_none": 0, "v1": {}, "v1_diff": [], "init_hand": None, "reveal": []}
if dg:
    for k_ in dg["seats"]:
        if k_ == 1:
            self.sh[1] = fl.game(s, voc, 1, fl_deck, deck0[g] if per_game else deck0, fl_flags,
                                 "dgs1-%d" % self.seed, self.seed)
        else:
            f0_ = (slots0[g] if per_game else slots0) if slots0 is not None else None
            self.sh[0] = fl.game(s, voc, 0, deck0[g] if per_game else deck0, fl_deck,
                                 list(f0_) if f0_ is not None else [0] * 8, "dgs0-%d" % self.seed, self.seed)
''')
ins('fout = open(out_dir / "games.jsonl", "w")', '''
ER_ = int(np.ravel(s.header["elixir_reserved"])[0])
def _dg_key(rx):
    if rx is None or rx == "absent":
        return None
    q_ = next((a_ for a_ in rx if a_.get("kind") == "play_card"), None)
    return () if q_ is None else (int(q_["hand_slot"]), tuple(int(z) for z in q_["target_grid"]))
def _dg_after(G, k, it_, r_, rr_):
    if r_ is None:
        if it_[3] >= 90:
            G.dg["sh_none"] += 1
        return
    t_ = it_[3] / 20.0
    of_ = it_[1]
    p_ = next((a_ for a_ in r_ if a_.get("kind") == "play_card"), None)
    if k == 0:
        G.dg["n0"] += 1
        if p_ is None:
            G.sh_out = [round(t_, 2)]
        else:
            sl_ = int(p_["hand_slot"])
            col_, rw_ = it_[0].seat.tile_of(*[int(z) for z in p_["target_grid"]])
            x_, y_ = sc.own_tile_to_cell(col_, rw_)
            el_ = (float(of_[H["elixir"]]) - float(of_[ER_])) / 1e4
            e_ = [round(t_, 2), sc.card_k(voc[int(of_[HAND[sl_]])]), int(x_), int(y_), sl_, round(el_, 2)]
            G.dg["s0"].append(e_)
            G.sh_out = e_
    else:
        a_, b_ = _dg_key(rr_), _dg_key(r_)
        if a_ is None:
            c_ = "real_missing"
        elif a_ == b_:
            c_ = "same"
        elif a_ == ():
            c_ = "real_wait_sh_play"
        elif b_ == ():
            c_ = "real_play_sh_wait"
        elif a_[0] != b_[0]:
            c_ = "diff_card"
        else:
            c_ = "diff_cell"
        G.dg["v1"][c_] = G.dg["v1"].get(c_, 0) + 1
        if c_ != "same" and len(G.dg["v1_diff"]) < 4:
            G.dg["v1_diff"].append([round(t_, 2), c_, rr_, r_])
''', after=False)
ins("t1 = time.time()", '''
if dg:
    sitems, swho = [], []
    for i in act_idx:
        if tick[i] % FL_TICKS == 0:
            G = games[i]
            for k, Gs in G.sh.items():
                sitems.append((Gs, obs[i, k], v.masks[i, k], int(tick[i]), G.win[k]))
                swho.append((i, k))
                G.win[k] = []
    if sitems:
        rmap = dict(zip(who, res)) if items else {}
        try:
            sres = fl.step_shadow(sitems)
        except Exception as e:
            fl.rec["shadow_batch_err_" + type(e).__name__] += 1
            sres = []
            for it_ in sitems:
                try:
                    sres.append(fl.step_shadow([it_])[0])
                except Exception as e2:
                    sres.append(None)
                    fl.rec["shadow_err_" + type(e2).__name__] += 1
                    if len(fl.rec_err) < 8:
                        fl.rec_err.append("shadow %s: %s" % (type(e2).__name__, str(e2)[:200]))
        for (i, k), it_, r_ in zip(swho, sitems, sres):
            _dg_after(games[i], k, it_, r_, rmap.get(i, "absent"))
''', after=False)
ins('S.st["decisions"] += 1', '''
if dg and 0 in games[i].sh:
    games[i].dg["dec"].append([round(float(r["t_look"]), 2), int(bool(d["play"])), d.get("card") if d["play"] else None,
                               int(d.get("x", -1)) if d["play"] else -1, int(d.get("y", -1)) if d["play"] else -1,
                               round(float(d.get("p_play", -1.0)), 3), games[i].sh_out])
''')
ins("actions[i, 0] = s.play(q, col, row)", '''
G.pend_sub = (q, voc[int(o[HAND[q]])], col, row)
''')
ins('S.st["plays"].append([round(tp, 2), card, x, y, src])', '''
if dg and 0 in G.sh and G.pend_sub is not None:
    G.win[0].append((int(round(tp * 20)), G.pend_sub))
G.pend_sub = None
''')
ins('G.fl_plays.append([round(tp, 2), ck, x, y, "fl"])', '''
if dg and 1 in G.sh:
    G.win[1].append((int(round(tp * 20)), (sl, cf, col, row)))
''')
ins("if v.dones[i]:", '''
if dg and 0 in G.sh:
    nx_ = voc[int(o[H["next_card"]])]
    if G.dg["init_hand"] is None:
        G.dg["init_hand"] = [voc[int(c_)] for c_ in o[HAND]]
    if not G.dg["reveal"] or G.dg["reveal"][-1][1] != nx_:
        G.dg["reveal"].append([round(t, 2), nx_])
''', after=False)
ins('fout.write(json.dumps(rec) + "\\n")', '''
if dg:
    rec["dg"] = G.dg
''', after=False)
ins("G.flg.end()", '''
for Gs_ in G.sh.values():
    Gs_.end()
''')
ins('"steps": step, "per_game_decks": per_game}', '''
if dg:
    meta["dg"] = {"seats": list(dg["seats"]), "rec": dict(fl.rec), "rec_err": fl.rec_err}
''', ind="    ")
out = "\n".join(src)
out = out.replace('"""', '"""dg_harness.py: GENERATED by dg_mkharness.py from flt_harness.py (do not edit).\n', 1)
(HERE / "dg_harness.py").write_text(out)
print("dg_harness.py written", len(src), "lines")
