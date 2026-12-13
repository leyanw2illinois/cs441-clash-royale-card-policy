s = open("rs_search.py").read()
a = s.index('        p_card = logits.softmax(-1).float().cpu().numpy()\n        out = []')
b = s.index('        return out\n\n\nclass Searcher')
new = '''        p_card = logits.softmax(-1).float().cpu().numpy()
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
'''
s = s[:a] + new + s[b:]
s = s.replace('    """Greedy decode exactly as BSBatchPolicy (plain checkpoint); r["want_cands"]', '    """Greedy decode as BSBatchPolicy (plain checkpoint; the 3x3-window scores of all rows / cards computed in one\n    batched op and argmaxed on the CPU, same arithmetic); r["want_cands"]')
open("rs_search.py", "w").write(s)
