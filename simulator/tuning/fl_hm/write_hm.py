"""fl_hm (2026-12-11, NEW file): deliverables from analyze_hm (imported, which recomputes everything):
clip_<model>.json.gz (render_full.py format), ticks_<model>.json.gz (raw per-decision data), contact sheets (PNG)."""
import gzip
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.patches import Rectangle            # noqa: E402

import analyze_hm as A                              # noqa: E402

OUT = A.OUT
OPP = json.load(open(A.HERE / "opp_caveat.json")) if (A.HERE / "opp_caveat.json").exists() else None

# ------------------------------------------------------------------ clip files
for m in A.MODELS:
    C = A.CLIPSUM[m]
    meta = dict(C["_meta"])
    meta["run"] = str(A.RUN)
    meta["summary"] = {k: v for k, v in C.items() if not k.startswith("_")}
    meta["video_clock"] = "the video clock reads about 0.18 s later than replay time (= this t)"
    meta["placement_mask"] = ("crforge run with mask_version 2 (landing tiles; the default every dg / flt FirstLight run uses). "
                              "The game is identical to replay v3 (which ran mask_version 1, all tiles): timeline, tower HP, "
                              "all 80 plays and all 2001 entity frames checked equal. Under mask_version 1 the adapter would hand "
                              "FL placement masks that open the whole arena for every card.")
    if OPP and m != "xi_r1":
        meta["caveats"] = meta["caveats"] + [OPP["text"]]
    doc = {"battle": A.REF["battle"], "rows": C["_rows"], "events": A.REF["events"], "plays": C["_plays"], "meta": meta}
    with gzip.open(OUT / ("clip_%s.json.gz" % m), "wt") as f:
        json.dump(doc, f, separators=(",", ":"))

# ------------------------------------------------------------------ raw per-decision data
for m in A.MODELS:
    Mo = A.M[m]
    rows = []
    if m == "xi_r1":
        for T in Mo.ticks:
            o = Mo.at(int(T))
            rows.append({"tick": int(T), "t": int(T) / 20.0, "p_play": round(o["p_play"], 5), "hand": o["hand"],
                         "pc": [round(float(v), 5) for v in o["pc"]], "hand_src": o["hand_src"], "elixir": round(o["elixir"], 3),
                         "grids": [np.round(o["grids"][k], 4).tolist() for k in range(4)]})
    else:
        for r in Mo.rows:
            o = Mo.at(int(r["tick"]))
            rows.append({"tick": int(r["tick"]), "t": r["tick"] / 20.0, "p_play": round(o["p_play"], 5), "hand": o["hand"],
                         "pc": [round(float(v), 5) for v in o["pc"]], "pc_raw": [round(float(v), 5) for v in o["pc_raw"]],
                         "has_candidate": o["has_grid"], "pending": o["pend"], "p_other_candidates": round(o["p_other"], 5),
                         "act": r["act"], "grids": [np.round(o["grids"][k], 4).tolist() for k in range(4)]})
    meta = {"model": A.CLIPSUM[m]["_meta"]["model"], "frame": A.CLIPSUM[m]["_meta"]["coordinates"],
            "grids": "per hand card (order of 'hand'), 32 x 18 nested lists grids[k][y][x], each summing to about 1 "
                     "(all zero = no FL candidate for that card)",
            "clock": "t = replay tick / 20 = JSON clock (t_sec); the video clock reads about 0.18 s later than replay time",
            "decisions": ("FL decision ticks (every 5 ticks from 90; state at that tick, before any play submitted at it); "
                          "act = FL's own argmax decision [hand slot, crforge card, x, y] (screen frame) or null = wait"
                          if m != "xi_r1" else
                          "every odd tick 91..4399 and every user play tick (state before the play)"),
            "play_threshold": A.TAU[m], "caveats": A.CLIPSUM[m]["_meta"]["caveats"] + ([OPP["text"]] if OPP and m != "xi_r1" else [])}
    with gzip.open(OUT / ("ticks_%s.json.gz" % m), "wt") as f:
        json.dump({"meta": meta, "rows": rows}, f, separators=(",", ":"))


# ------------------------------------------------------------------ panels
def panel(ax, m, u, small=False):
    o = A.M[m].at(u["tick"])
    hk = o["hand"].index(u["card"])
    g = o["grids"][hk].astype(np.float64)
    vmax = g.max() if g.max() > 0 else 1.0
    ax.imshow(g, cmap="Blues", vmin=0, vmax=vmax, extent=(0, 18, 32, 0), interpolation="nearest")
    ax.axhline(16, color="#9aa4b2", lw=0.6, ls=":")
    for (x, y, side, kind, name) in A.units_at(u["tick"]):
        if kind == "tower":
            ax.plot(x, y, marker="s", ms=4 if small else 5, mfc="none", mec="#555555" if side == 0 else "#c0392b", mew=0.9)
        else:
            ax.plot(x, y, marker="o", ms=2.6 if small else 3.2, color="#333333" if side == 0 else "#d62728", mec="white", mew=0.3)
    ax.add_patch(Rectangle((u["x"], u["y"]), 1, 1, fill=False, ec="#111111", lw=1.6))
    if g.sum() > 0:
        ty, tx = np.unravel_index(int(np.argmax(g)), g.shape)
        ax.plot(tx + 0.5, ty + 0.5, marker="x", ms=7 if small else 8, mew=2.0, color="#ff7f0e")
    pc = o["pc"]
    if pc.sum() > 0:
        k = int(np.argmax(pc)); tc, tp = A.NAME[o["hand"][k]], pc[k]
    else:
        tc, tp = "none legal", 0.0
    ax.set_title("%.2f s  user %s\n%s top %s %.2f  p(user)=%.2f\np_play %.2f" % (
        u["t"], A.NAME[u["card"]], A.LABEL[m].split()[0] if m != "xi_r1" else "ours", tc, tp, pc[hk], o["p_play"]),
        fontsize=6.2 if small else 7, loc="left")
    ax.set_xlim(0, 18); ax.set_ylim(32, 0)
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_linewidth(0.4); s_.set_color("#bbbbbb")


LEG = ("blue = model's placement distribution for the card the user played (FL: masked by its placement mask); "
       "black square = user's tile; orange x = model's top cell for that card; dots = units at the play tick "
       "(dark = user, red = opponent; squares = towers);\ndotted line = river. Replay of 00YYYJLGPQRC (crforge v3), "
       "reliable before 166 s.")
for m in A.MODELS:
    fig, axs = plt.subplots(6, 8, figsize=(16, 21.5))
    for i, ax in enumerate(axs.ravel()):
        if i < len(A.UP):
            panel(ax, m, A.UP[i])
        else:
            ax.axis("off")
    S = A.SUMS[m]
    fig.suptitle("%s on the user's 47 plays (state at the play tick%s)\n%s" % (
        A.LABEL[m], "; FL holds its last 5-tick decision" if m != "xi_r1" else "", LEG), fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(OUT / ("sheet_%s.png" % m), dpi=90)
    plt.close(fig)
for s0 in range(0, 47, 12):
    ups = A.UP[s0:s0 + 12]
    fig, axs = plt.subplots(4, 9, figsize=(17, 16.5))
    for i in range(12):
        for j, m in enumerate(A.MODELS):
            ax = axs[i // 3, (i % 3) * 3 + j]
            if i < len(ups):
                panel(ax, m, ups[i], small=True)
            else:
                ax.axis("off")
    fig.suptitle("User plays %d-%d: FL General | FL Hog2.6 spec2 | ours xi_r1 (three panels per play)\n%s" % (
        s0 + 1, s0 + len(ups), LEG), fontsize=8.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(OUT / ("compare_plays_%02d-%02d.png" % (s0 + 1, s0 + len(ups))), dpi=90)
    plt.close(fig)
print("WRITE_DONE", sorted(os.listdir(OUT)))
