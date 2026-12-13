"""render_hyb (2026-12-12): heatmap video of one hybrid-agent game from a hyb_trace.py trace (1920x1080, 30 fps, 1x).
Visual language of demo_clips/model_view_src/render_sim.py (arena, units, towers, fonts, colours) and render_model.py
(placement heatmap dots normalised to their max and smoothed 0.2 per frame, shown at the same strength whether the
network is below or above its threshold; the PLAY NOW / WAIT pill and the gauge carry the threshold).

python3 render_hyb.py TRACE OUT.mp4 --title "..." --opp_label "..." --pick "..." [--workers 8] [--keep 120,900]
       [--from_t 0 --to_t T] [--no_cards]
"""
import argparse
import gzip
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FFMPEG = "/opt/homebrew/bin/ffmpeg"
S = 2
WV, HV, FPS = 1920, 1080, 30
TITLE_S, END_S = 4.0, 4.0
BG = (13, 20, 36); PANEL = (22, 32, 54); GOLD = (255, 200, 61); BLUE = (77, 163, 255); RED = (255, 99, 99)
INK = (236, 241, 250); MUTE = (132, 148, 176); DIM = (44, 58, 88)
CYAN = (70, 226, 205)
WHO_COL = {"model": GOLD, "fl": CYAN, "opp": RED}
WHO_TXT = {"model": "ours", "fl": "FirstLight", "opp": "opponent"}
SHORT = {"HogRider": "HOG", "IceGolemite": "GOLEM", "Musketeer": "MUSK", "Skeleton": "", "IceSpirits": "SPR",
         "Cannon": "CANN"}
RAD = {"Skeleton": 9, "IceSpirits": 13, "IceGolemite": 24, "Cannon": 23}
NAME = {"hog-rider": "Hog Rider", "ice-golem": "Ice Golem", "musketeer": "Musketeer", "fireball": "Fireball",
        "cannon": "Cannon", "skeletons": "Skeletons", "ice-spirit": "Ice Spirit", "the-log": "The Log"}
COST = {"hog-rider": 4, "ice-golem": 2, "musketeer": 4, "fireball": 4, "cannon": 3, "skeletons": 1, "ice-spirit": 1,
        "the-log": 2}
NETNAME = {"model": "Our model  (xi_r1 + timing)", "fl": "FirstLight  (Hog 2.6 specialist)"}
CELL = 31
AX, AY = 668, 44
AW, AH = 18 * CELL, 32 * CELL
LX, LW = 40, 580          # left panel
RX, RW = AX + AW + 52, 0  # right panel x (width set below)
RW = WV - 40 - RX
ATTRIB = "FirstLight CR (third-party, Apache-2.0), Hog 2.6 specialist, used unchanged"
_FONTS = {}
BLOCK = {"no_legal_cell": "no legal cell for it", "no_affordable_card": "not enough elixir"}


def F(sz, bold=True):
    k = (round(sz * S), bold)
    f = _FONTS.get(k)
    if f is None:
        f = ImageFont.truetype("/System/Library/Fonts/SFNSRounded.ttf", k[0])
        f.set_variation_by_name("Bold" if bold else "Medium")
        _FONTS[k] = f
    return f


def P(v): return int(round(v * S))
def box(x, y, w, h): return [P(x), P(y), P(x + w), P(y + h)]
def sxy(x, y): return AX + x / 1000 * CELL, AY + (32 - y / 1000) * CELL
def cxy(x, y): return AX + (x + .5) * CELL, AY + (y + .5) * CELL
def spring(u, a=8.5, b=8.0): return 0.0 if u <= 0 else 1 - math.exp(-a * u) * math.cos(b * u)
def mmss(t): t = max(0, int(t)); return "%d:%02d" % (t // 60, t % 60)
def cname(c): return NAME.get(c, c or "-")


def where(x, y):
    lane = "left" if x <= 7 else ("right" if x >= 10 else "centre")
    d = "enemy half" if y < 15 else ("bridge" if y <= 18 else ("back" if y >= 27 else "own half"))
    return "%s · %s" % (lane, d)


_TC = {}
CUR = [None]      # the image the current frame is drawn on (text is pasted from a glyph cache: font rendering is slow)


def text(dr, x, y, s, f, col, anchor="la"):
    col = tuple(int(c) for c in col)
    col = col if len(col) == 4 else col + (255,)
    key = (s, id(f), col, anchor)
    e = _TC.get(key)
    if e is None:
        if len(_TC) > 30000:
            _TC.clear()
        l, t, r, b = f.getbbox(s, anchor=anchor)
        img = Image.new("RGBA", (max(1, r - l + 4), max(1, b - t + 4)), col[:3] + (0,))
        ImageDraw.Draw(img).text((-l + 2, -t + 2), s, font=f, fill=col, anchor=anchor)
        e = _TC[key] = (img, l - 2, t - 2)
    img, ox, oy = e
    CUR[0].paste(img, (P(x) + ox, P(y) + oy), img)


def gauge_pos(p, thr):
    p = max(0.0, min(1.0, float(p)))
    return 0.5 * p / thr if p < thr else 0.5 + 0.5 * (p - thr) / (1 - thr)


class Trace:
    def __init__(self, path):
        D = json.load(gzip.open(path, "rt"))
        self.D, self.M = D, D["meta"]
        self.names = D["names"]
        self.fr = D["frames"]
        self.ft = np.array([f["t"] for f in self.fr])
        self.ours = D["ours"]
        self.ot = np.array([r["t"] for r in self.ours]) if self.ours else np.zeros(0)
        self.fl = D["fl"]
        self.flt = np.array([r["t"] for r in self.fl]) if self.fl else np.zeros(0)
        self.plays = sorted(D["plays"], key=lambda p: p["t"])
        for p in self.plays:
            p["k"] = "opp" if p["seat"] == 1 else p["who"]
        self.events = D["events"]
        self.drops = [e for e in self.events if e["type"] == "dropped"]
        res = D.get("result") or {}
        self.t_end = float(res.get("t_end") or self.fr[-1]["t"])
        self.res = res
        self.fl_mode = self.M.get("fl_mode") or "D"
        self.tau = float(self.M.get("tau_ours", 0.055))
        self.gate = float(self.M.get("fl_gate", 0.5))
        fb = self.M.get("flag_bits") or {}
        self.f_air = int(next((v for k, v in fb.items() if k in ("air", "flying", "airborne")), 0))
        self.f_build = int(fb.get("building", 32))
        # mode segments for the timeline
        seg, cur, t0 = [], None, 0.0
        for f in self.fr:
            if f["mode"] != cur:
                if cur is not None:
                    seg.append((t0, f["t"], cur))
                cur, t0 = f["mode"], f["t"]
        seg.append((t0, self.fr[-1]["t"], cur))
        self.seg = seg
        # defence share as the harness counts it: ticks from 4.5 s (FL's first decision tick)
        self.dcum = np.cumsum([1 if (f["t"] >= 4.5 and self.ctrl(f["mode"]) == "fl") else 0 for f in self.fr])
        self.ncum = np.cumsum([1 if f["t"] >= 4.5 else 0 for f in self.fr])

    def ctrl(self, mode):
        return "fl" if mode == self.fl_mode else "model"

    def frame_at(self, t):
        i = int(np.searchsorted(self.ft, t, side="right")) - 1
        i = min(max(i, 0), len(self.fr) - 1)
        f = self.fr[i]
        if i + 1 >= len(self.fr):
            return f, [e for e in f["e"]]
        g = self.fr[i + 1]
        a = (t - f["t"]) / max(1e-6, g["t"] - f["t"])
        a = min(max(a, 0.0), 1.0)
        A = {e[0]: e for e in f["e"]}
        out = []
        for e in g["e"]:
            p = A.get(e[0])
            if p is None:
                if a > 0.5:
                    out.append(e)
                continue
            out.append(e[:4] + [p[4] + (e[4] - p[4]) * a, p[5] + (e[5] - p[5]) * a] + p[6:])
        ids = {e[0] for e in g["e"]}
        out += [e for e in f["e"] if e[0] not in ids and a <= 0.5]
        return f, out

    def last(self, arr, ts, t):
        i = int(np.searchsorted(ts, t, side="right")) - 1
        return arr[i] if i >= 0 else None


def heat_arr(rec):
    h = np.zeros(32 * 18)
    # a FirstLight record with no legal card has a degenerate location softmax (all mass on cell 575, the corner):
    # nothing to show, so draw no heat for it
    if rec and not ("top" in rec and not rec.get("cards")):
        for i, p in rec["heat"]:
            h[i] = p
    return h.reshape(32, 18)


class State:
    """Per-frame smoothed state (render_model: heat += (target - heat) * 0.2, the card prob eased 0.25)."""

    def __init__(self):
        self.heat = {"model": np.zeros((32, 18)), "fl": np.zeros((32, 18))}
        self.pv = {"model": 0.0, "fl": 0.0}
        self.mode_t = -9.0
        self.mode = None
        self.play_now = {"model": False, "fl": False}
        self.play_t = {"model": -9.0, "fl": -9.0}

    def update(self, T, t, tc):
        f = T.frame_at(t)[0]
        if f["mode"] != self.mode:
            if self.mode is not None:
                self.mode_t = tc
            self.mode = f["mode"]
        ro = T.last(T.ours, T.ot, t)
        rf = T.last(T.fl, T.flt, t)
        self.heat["model"] += (heat_arr(ro) - self.heat["model"]) * 0.2
        self.heat["fl"] += (heat_arr(rf) - self.heat["fl"]) * 0.2
        po = ro["pc"][ro["pick"]] if (ro and ro["pick"] is not None) else 0.0
        pf = rf["cards"].get(rf["top"], 0.0) if rf else 0.0
        self.pv["model"] += (po - self.pv["model"]) * 0.25
        self.pv["fl"] += (pf - self.pv["fl"]) * 0.25
        now = {"model": bool(ro) and bool(ro["play"]),
               "fl": bool(rf) and rf["gate"] > T.gate}
        for k in now:
            if now[k] != self.play_now[k]:
                self.play_now[k] = now[k]
                self.play_t[k] = tc
        return ro, rf


# ------------------------------------------------------------------------------------------------ static layers
def arena_base(im, dr):
    for y in range(32):
        for x in range(18):
            a = (x + y) % 2
            if y in (15, 16):
                c = (30, 98, 140) if a else (27, 90, 130)
            elif y < 15:
                c = (52, 34, 60) if a else (47, 30, 55)
            else:
                c = (24, 56, 82) if a else (21, 50, 74)
            if y in (15, 16) and x in (2, 3, 4, 13, 14, 15):
                c = (140, 108, 62) if a else (130, 100, 56)
            dr.rectangle(box(AX + x * CELL, AY + y * CELL, CELL, CELL), fill=c)


def static_base(T, args):
    im = Image.new("RGB", (WV * S, HV * S), BG)
    CUR[0] = im
    dr = ImageDraw.Draw(im, "RGBA")
    dr.rounded_rectangle(box(AX - 14, AY - 14, AW + 28, AH + 28), P(20), fill=PANEL)
    arena_base(im, dr)
    # left panel cards
    dr.rounded_rectangle(box(LX, 590, LW, 238), P(18), fill=PANEL)       # elixir + hand
    dr.rounded_rectangle(box(LX, 874, LW, 96), P(18), fill=PANEL)        # so far
    text(dr, LX + 20, 888, "SO FAR", F(13), MUTE)
    # right panel cards
    dr.rounded_rectangle(box(RX, 40, RW, 190), P(18), fill=PANEL)        # shadow network
    dr.rounded_rectangle(box(RX, 246, RW, 150), P(18), fill=PANEL)       # crowns + towers
    dr.rounded_rectangle(box(RX, 412, RW, 446), P(18), fill=PANEL)       # play log
    dr.rounded_rectangle(box(RX, 874, RW, 166), P(18), fill=PANEL)       # timeline
    text(dr, RX + 22, 54, "NOT IN CONTROL  ·  what it would do now", F(15), MUTE)
    text(dr, RX + 22, 260, "SCORE", F(15), MUTE)
    text(dr, RX + 22, 426, "LAST PLAYS", F(15), MUTE)
    text(dr, RX + 22, 888, "WHOLE GAME", F(15), MUTE)
    # timeline strip
    tx0, tx1, ty = RX + 24, RX + RW - 24, 948
    tl = T.t_end
    X = lambda t: tx0 + (tx1 - tx0) * min(max(t / tl, 0), 1)
    for a, b, m in T.seg:
        col = CYAN if T.ctrl(m) == "fl" else GOLD
        dr.rectangle(box(X(a), ty, max(1.0, X(b) - X(a)), 24), fill=col + (205,))
    for p in T.plays:
        col = WHO_COL[p["k"]]
        if p["k"] == "opp":
            dr.rectangle(box(X(p["t"]) - 1, ty + 28, 2.4, 12), fill=col)
        else:
            dr.rectangle(box(X(p["t"]) - 1, ty - 16, 2.4, 12), fill=col)
    for m in range(0, int(tl) + 1, 60):
        dr.rectangle(box(X(m) - 0.5, ty + 44, 1.2, 6), fill=MUTE)
        text(dr, X(m), ty + 54, mmss(m), F(12, False), MUTE, "ma")
    lx = RX + 150
    for s_, c in (("attack", GOLD), ("defence", CYAN)):
        dr.rounded_rectangle(box(lx, 891, 22, 12), P(3), fill=c)
        text(dr, lx + 28, 888, s_, F(13, False), INK)
        lx += 40 + F(13, False).getlength(s_) / S
    text(dr, tx1, 888, "play ticks: ours / FirstLight above, opponent below", F(12, False), MUTE, "ra")
    # legend + attribution
    text(dr, LX, 1012, ATTRIB, F(12.5, False), MUTE)
    lg = [("ours", GOLD), ("FirstLight", CYAN), ("opponent", RED), ("fusion units", BLUE)]
    x = LX
    for s_, c in lg:
        dr.ellipse(box(x, 990, 12, 12), fill=c)
        text(dr, x + 18, 987, s_, F(13, False), INK)
        x += 34 + F(13, False).getlength(s_) / S
    return im


# ------------------------------------------------------------------------------------------------ dynamic drawing
def draw_heat(dr, hm, col):
    mx = hm.max()
    if mx <= 1e-9:
        return
    hm = hm / mx
    for y in range(32):
        for x in range(18):
            a = float(hm[y, x])
            if a > 0.04:
                cx, cy = cxy(x, y)
                rr = 0.46 * CELL * (0.35 + 0.65 * a ** 0.5)
                dr.ellipse(box(cx - rr, cy - rr, 2 * rr, 2 * rr), fill=col + (int(70 + 175 * a ** 0.6),),
                           outline=(20, 20, 20, int(150 * a ** 0.6)), width=P(1.2))


def draw_units(T, dr, f, E):
    for e in E:
        if e[2] == 4:
            x, y = sxy(e[4], e[5]); r = 2.2 * CELL
            dr.ellipse(box(x - r, y - r, 2 * r, 2 * r), fill=(255, 255, 255, 34), outline=(255, 255, 255, 90), width=P(2))
    tw, twm = f["tw"], f["twmax"]
    pos = [(3500, 6500, 0, 1.5), (14500, 6500, 0, 1.5), (9000, 3000, 0, 2.0), (3500, 25500, 1, 1.5),
           (14500, 25500, 1, 1.5), (9000, 29000, 1, 2.0)]
    for j, (x0, y0, sd, hs) in enumerate(pos):
        x, y = sxy(x0, y0); h = hs * CELL; col = BLUE if sd == 0 else RED
        if tw[j] <= 0:
            dr.rounded_rectangle(box(x - h, y - h, 2 * h, 2 * h), P(9), fill=(0, 0, 0, 90), outline=(120, 120, 120, 160),
                                 width=P(2))
            text(dr, x, y, "DOWN", F(15), MUTE, "mm")
            continue
        dr.rounded_rectangle(box(x - h, y - h, 2 * h, 2 * h), P(9), fill=col + (80,), outline=col + (210,), width=P(2.5))
        text(dr, x, y - 6, str(int(tw[j])), F(17), INK, "mm")
        dr.rounded_rectangle(box(x - h + 6, y + 10, 2 * h - 12, 7), P(3), fill=(0, 0, 0, 120))
        dr.rounded_rectangle(box(x - h + 6, y + 10, max(2, (2 * h - 12) * tw[j] / max(twm[j], 1)), 7), P(3), fill=col)
    for e in sorted([e for e in E if e[2] == 1], key=lambda e: -e[5]):
        nm = T.names[e[3]]
        x, y = sxy(e[4], e[5]); col = BLUE if e[1] == 0 else RED; r = RAD.get(nm, 19)
        dep = e[9] > 0
        al = 120 if dep else 255
        if T.f_air and e[8] & T.f_air:
            dr.ellipse(box(x - r - 5, y - r - 5, 2 * r + 10, 2 * r + 10), outline=(255, 255, 255, 110), width=P(1.5))
        if e[8] & T.f_build:
            dr.rounded_rectangle(box(x - r, y - r, 2 * r, 2 * r), P(6), fill=col + (al,), outline=(255, 255, 255, al),
                                 width=P(2))
        else:
            dr.ellipse(box(x - r, y - r, 2 * r, 2 * r), fill=col + (al,), outline=(255, 255, 255, al), width=P(2))
        s_ = SHORT.get(nm, "")
        if s_ and r >= 13:
            text(dr, x, y, s_, F(10.5 if r < 22 else 11.5), BG, "mm")
        if e[7] > 0 and e[6] >= 0 and r >= 13 and not dep:
            w = 2 * r
            dr.rectangle(box(x - r, y - r - 8, w, 4.5), fill=(0, 0, 0, 150))
            dr.rectangle(box(x - r, y - r - 8, w * max(0, e[6]) / e[7], 4.5), fill=(120, 230, 140))
    for e in E:
        if e[2] == 3:
            nm = T.names[e[3]]
            x, y = sxy(e[4], e[5]); r = 9 if ("Fireball" in nm or "Log" in nm) else 4.5
            dr.ellipse(box(x - r, y - r, 2 * r, 2 * r), fill=(190, 220, 255) if e[1] == 0 else (255, 170, 170))


def pill(dr, x, y, s, f, col, al, fg=BG):
    w = f.getlength(s) / S + 26; h = 34
    dr.rounded_rectangle(box(x - w / 2, y - h / 2, w, h), P(h / 2), fill=col + (int(al),),
                         outline=(255, 255, 255, int(al)), width=P(2))
    text(dr, x, y + 1, s, f, fg + (int(al),), "mm")


def draw_plays(T, dr, t):
    for p in T.plays:
        u = t - p["t"]
        if u < 0 or u > 1.5:
            continue
        x, y = cxy(p["x"], p["y"]); col = WHO_COL[p["k"]]; al = 255 * (1 - max(0.0, u - 1.0) / 0.5)
        rr = 16 + 40 * (1 - math.exp(-4 * u))
        dr.ellipse(box(x - rr, y - rr, 2 * rr, 2 * rr), outline=col + (int(al * (1 - u / 1.5) + 40),), width=P(5))
        dr.ellipse(box(x - 6, y - 6, 12, 12), fill=col + (int(al),))
        lx = min(max(x, AX + 80), AX + AW - 80)
        ly = y - 44 if y > AY + 70 else y + 44
        pill(dr, lx, ly, cname(p["card"]), F(16), col, al * min(1.0, u * 8))
    for e in T.drops:
        u = t - e["t"]
        if u < 0 or u > 1.5 or e.get("x") is None:
            continue
        x, y = cxy(e["x"], e["y"]); al = int(230 * (1 - u / 1.5)); g = 11
        dr.line([P(x - g), P(y - g), P(x + g), P(y + g)], fill=(200, 200, 210, al), width=P(4))
        dr.line([P(x - g), P(y + g), P(x + g), P(y - g)], fill=(200, 200, 210, al), width=P(4))
        lx = min(max(x, AX + 110), AX + AW - 110)
        pill(dr, lx, y + 40, "dropped: " + cname(e.get("card")), F(14), (150, 156, 170), al * 0.9)


def gauge(dr, x, y, w, h, p, thr, col, on, dim=False):
    k = gauge_pos(p, thr)
    dr.rounded_rectangle(box(x, y, w, h), P(h / 2), fill=DIM)
    fc = col if on else (96, 122, 170)
    if dim:
        fc = tuple(int(c * 0.55 + 20) for c in fc)
    dr.rounded_rectangle(box(x, y, max(h, w * k), h), P(h / 2), fill=fc)
    tx = x + w * 0.5
    dr.rounded_rectangle(box(tx - 2.5, y - 8, 5, h + 16), P(2), fill=INK if not dim else MUTE)


def left_panel(T, st, dr, t, tc, f, ro, rf):
    mode = f["mode"]; k = T.ctrl(mode); col = WHO_COL[k]
    text(dr, LX, 40, mmss(t), F(52), GOLD)
    text(dr, LX + 150, 52, "match time", F(16, False), MUTE)
    text(dr, LX + 150, 74, "real speed", F(13, False), MUTE)
    # mode banner
    u = tc - st.mode_t; sc_ = 0.94 + 0.06 * spring(u, 12, 6)
    bw, bh = LW * sc_, 92 * sc_; bx, by = LX + (LW - bw) / 2, 120 + (92 - bh) / 2
    dr.rounded_rectangle(box(bx, by, bw, bh), P(20), fill=col + (235,))
    if 0 <= u < 0.6:
        g = 10 * (1 - u / 0.6)
        dr.rounded_rectangle(box(bx - g, by - g, bw + 2 * g, bh + 2 * g), P(24), outline=col + (int(200 * (1 - u / .6)),),
                             width=P(3))
    text(dr, LX + LW / 2, by + bh * 0.36, "ATTACK" if k == "model" else "DEFENCE", F(30 * sc_), BG, "mm")
    text(dr, LX + LW / 2, by + bh * 0.74, "our model decides" if k == "model" else "FirstLight decides",
         F(19 * sc_, False), BG, "mm")
    # in-control network
    text(dr, LX, 232, "IN CONTROL", F(15), MUTE)
    text(dr, LX, 254, NETNAME[k], F(22), col)
    if k == "model":
        rec = ro; card = rec["card"] if rec else None; p = rec["p"] if rec else 0.0; thr = T.tau
        cell = rec["cell"] if rec else None; lab = "P(play now)"
    else:
        rec = rf; card = rec["top"] if rec else None; p = rec["gate"] if rec else 0.0; thr = T.gate
        cell = rec["cell"] if rec else None; lab = "gate P(act)"
    on = st.play_now[k]
    text(dr, LX, 300, "prefers", F(17, False), MUTE)
    if rec is None or card is None:
        text(dr, LX, 322, "no decision yet" if rec is None else ("no affordable card" if k == "model" else "no legal card"),
             F(34), MUTE)
    else:
        text(dr, LX, 322, "%s  %d%%" % (cname(card), round(min(st.pv[k], 1) * 100)), F(34), col)
        if cell:
            text(dr, LX, 368, "at " + where(*cell), F(17, False), INK)
    gauge(dr, LX, 418, 360, 34, p, thr, col, on)
    text(dr, LX, 462, "%s = %.3f" % (lab, p), F(17, False), INK)
    text(dr, LX + 360, 462, "its threshold %s" % ("0.055" if k == "model" else "0.5"), F(15, False), MUTE, "ra")
    text(dr, LX + 180, 398, "threshold", F(13, False), MUTE, "ma")
    pu = spring(tc - st.play_t[k], 12, 5); w0, h0 = 176 * (0.8 + 0.2 * pu), 60 * (0.8 + 0.2 * pu); cx0 = LX + 480
    dr.rounded_rectangle(box(cx0 - w0 / 2, 435 - h0 / 2, w0, h0), P(h0 / 2), fill=col if on else DIM)
    text(dr, cx0, 435, "PLAY NOW" if on else "WAIT", F(25 * (0.8 + 0.2 * pu)), BG if on else MUTE, "mm")
    if k == "model" and rec is not None and not on and p >= thr:
        text(dr, cx0, 478, BLOCK.get(rec.get("reason"), rec.get("reason") or ""), F(13, False), MUTE, "ma")
    text(dr, LX, 500, "heatmap on the arena: where it would place %s" % ("it" if card else "a card"), F(15, False), MUTE)
    dr.ellipse(box(LX, 528, 14, 14), fill=col + (230,))
    text(dr, LX + 22, 525, "placement probability of the preferred card (normalised)", F(14, False), MUTE)
    # elixir + hand
    for j, (lab2, c2) in enumerate((("Fusion elixir", BLUE), ("Opponent elixir", RED))):
        y = 604 + j * 54; e = f["el"][j]
        text(dr, LX + 20, y, lab2, F(15, False), MUTE)
        dr.rounded_rectangle(box(LX + 170, y + 1, 330, 18), P(9), fill=DIM)
        dr.rounded_rectangle(box(LX + 170, y + 1, max(18, 330 * min(e, 10) / 10), 18), P(9), fill=c2)
        text(dr, LX + 512, y + 10, "%d" % int(e + 1e-9), F(18), INK, "lm")
    text(dr, LX + 20, 712, "FUSION HAND", F(13), MUTE)
    other = "fl" if k == "model" else "model"
    oc = (rf["top"] if rf else None) if other == "fl" else (ro["card"] if ro else None)
    TW_, TH_, GAP = 100, 80, 12
    for q in range(4):
        c = f["hand"][q]; x0 = LX + 20 + q * (TW_ + GAP); y0 = 732
        hi = c is not None and c == card and rec is not None
        pend = f["hpend"][q]
        dr.rounded_rectangle(box(x0, y0, TW_, TH_), P(14), fill=(30, 42, 68) if not pend else (24, 30, 46),
                             outline=col if hi else DIM, width=P(4 if hi else 2))
        text(dr, x0 + TW_ / 2, y0 + 28, cname(c) if c else "-", F(15 if len(cname(c)) < 10 else 13), INK if not pend else MUTE,
             "mm")
        dr.ellipse(box(x0 + TW_ / 2 - 13, y0 + 46, 26, 26), fill=(190, 92, 232) if not pend else (90, 60, 110))
        text(dr, x0 + TW_ / 2, y0 + 59, str(COST.get(c, "")), F(14), (255, 255, 255), "mm")
        if c is not None and c == oc:
            ocol = WHO_COL[other]
            dr.ellipse(box(x0 + TW_ - 18, y0 + 6, 12, 12), fill=ocol + (170,))
    nx = LX + 20 + 4 * (TW_ + GAP)
    text(dr, nx + 36, 734, "NEXT", F(12), MUTE, "ma")
    dr.rounded_rectangle(box(nx, 752, 72, 52), P(12), fill=PANEL, outline=DIM, width=P(2))
    nn = cname(f["next"]) if f["next"] else "-"
    text(dr, nx + 36, 778, nn, F(13 if len(nn) <= 8 else 10.5), MUTE, "mm")
    text(dr, LX + 20, 840 - 4, "outline: in-control pick   ·   small dot: the other network's pick", F(12.5, False),
         MUTE)
    n = {"model": 0, "fl": 0, "opp": 0}
    for p_ in T.plays:
        if p_["t"] <= t:
            n[p_["k"]] += 1
    i = int(np.searchsorted(T.ft, t, side="right"))
    i = min(max(i - 1, 0), len(T.dcum) - 1)
    dsh = T.dcum[i] / max(1, T.ncum[i])
    x = LX + 20
    for lab3, v3, c3 in (("ours", n["model"], GOLD), ("FirstLight", n["fl"], CYAN), ("opponent", n["opp"], RED)):
        text(dr, x, 914, str(v3), F(28), c3)
        text(dr, x, 950, "plays " + lab3, F(13, False), MUTE)
        x += 120
    text(dr, LX + 400, 914, "%d%%" % round(100 * dsh), F(28), CYAN)
    text(dr, LX + 400, 950, "of time in defence", F(13, False), MUTE)


def right_panel(T, st, dr, t, tc, f, ro, rf):
    mode = f["mode"]; k = "fl" if T.ctrl(mode) == "model" else "model"
    col = tuple(int(c * 0.6 + 30) for c in WHO_COL[k])
    text(dr, RX + 22, 80, NETNAME[k], F(19), col)
    if k == "model":
        rec = ro; card = rec["card"] if rec else None; p = rec["p"] if rec else 0.0; thr = T.tau; lab = "P(play now)"
    else:
        rec = rf; card = rec["top"] if rec else None; p = rec["gate"] if rec else 0.0; thr = T.gate; lab = "gate P(act)"
    on = st.play_now[k]
    if rec is None or card is None:
        text(dr, RX + 22, 112, "no decision yet" if rec is None else ("no affordable card" if k == "model" else
                                                                    "no legal card"), F(22), MUTE)
    else:
        cell = rec.get("cell")
        text(dr, RX + 22, 112, "%s  %d%%" % (cname(card), round(min(st.pv[k], 1) * 100)), F(24), col)
        if cell:
            text(dr, RX + 22 + F(24).getlength("%s  %d%%" % (cname(card), round(min(st.pv[k], 1) * 100))) / S + 14, 119,
                 "at " + where(*cell), F(15, False), MUTE)
    gauge(dr, RX + 22, 160, 300, 22, p, thr, col, on, dim=True)
    text(dr, RX + 22, 194, "%s = %.3f   (threshold %s)" % (lab, p, "0.055" if k == "model" else "0.5"), F(14, False),
         MUTE)
    blocked = (not on) and k == "model" and rec is not None and p >= thr
    text(dr, RX + 400, 171, "would play" if on else ("blocked" if blocked else "would wait"), F(17),
         col if on else MUTE, "lm")
    if blocked:
        text(dr, RX + 400, 194, BLOCK.get(rec.get("reason"), rec.get("reason") or ""), F(12.5, False), MUTE)
    if on:
        text(dr, RX + 400, 194, "not executed: not in control", F(12.5, False), MUTE)
    # score
    tw = f["tw"]
    cr_f = int(tw[3] <= 0) + int(tw[4] <= 0)
    cr_a = int(tw[0] <= 0) + int(tw[1] <= 0)
    if tw[5] <= 0:
        cr_f = 3
    if tw[2] <= 0:
        cr_a = 3
    text(dr, RX + 22, 290, "Crowns", F(18, False), MUTE)
    text(dr, RX + 140, 280, "%d" % cr_f, F(40), BLUE)
    text(dr, RX + 182, 284, ":", F(34), MUTE)
    text(dr, RX + 204, 280, "%d" % cr_a, F(40), RED)
    text(dr, RX + 260, 292, "fusion : opponent", F(15, False), MUTE)
    hf, ha = sum(max(0, x) for x in tw[:3]), sum(max(0, x) for x in tw[3:])
    text(dr, RX + 22, 344, "Tower HP", F(18, False), MUTE)
    text(dr, RX + 140, 340, "{:,}".format(hf), F(24), BLUE)
    text(dr, RX + 270, 340, "{:,}".format(ha), F(24), RED)
    text(dr, RX + 400, 346, "fusion / opponent, all 3 towers", F(13, False), MUTE)
    # play log
    items = [dict(p, kind="play") for p in T.plays if p["t"] <= t] + [dict(e, kind="drop") for e in T.drops if e["t"] <= t]
    items.sort(key=lambda q: q["t"])
    items = items[-11:][::-1]
    for j, q in enumerate(items):
        y = 458 + j * 36; u = t - q["t"]; al = int(255 * min(1.0, u / 0.3)) if j == 0 else 255
        al = int(al * (1.0 - 0.045 * j))
        text(dr, RX + 22, y, mmss(q["t"]), F(16, False), MUTE + (al,))
        if q["kind"] == "play":
            c = WHO_COL[q["k"]]
            dr.ellipse(box(RX + 80, y + 3, 14, 14), fill=c + (al,))
            text(dr, RX + 102, y, WHO_TXT[q["k"]], F(16), c + (al,))
            text(dr, RX + 222, y, cname(q["card"]), F(16), INK + (al,))
            text(dr, RX + 352, y, where(q["x"], q["y"]), F(14, False), MUTE + (al,))
        else:
            dr.ellipse(box(RX + 80, y + 3, 14, 14), outline=(170, 176, 190, al), width=P(2))
            text(dr, RX + 102, y, "dropped", F(16), (170, 176, 190, al))
            text(dr, RX + 222, y, cname(q.get("card")), F(16), MUTE + (al,))
            text(dr, RX + 352, y, "ours, mode switched", F(14, False), MUTE + (al,))
    if not items:
        text(dr, RX + 22, 458, "no plays yet", F(16, False), MUTE)
    # timeline cursor
    tx0, tx1, ty = RX + 24, RX + RW - 24, 948
    x = tx0 + (tx1 - tx0) * min(max(t / T.t_end, 0), 1)
    dr.rectangle(box(x - 1.5, ty - 20, 3, 64), fill=INK)
    dr.polygon([(P(x - 7), P(ty - 26)), (P(x + 7), P(ty - 26)), (P(x), P(ty - 17))], fill=INK)


def arena_frame(T, dr, f, st, tc):
    col = WHO_COL[T.ctrl(f["mode"])]
    u = tc - st.mode_t
    w = 6 + (6 * (1 - u / 0.6) if 0 <= u < 0.6 else 0)
    dr.rounded_rectangle(box(AX - 14, AY - 14, AW + 28, AH + 28), P(20), outline=col + (235,), width=P(w))


def cross(dr, cell, col):
    x, y = cxy(*cell); g = 13
    dr.ellipse(box(x - g, y - g, 2 * g, 2 * g), outline=(255, 255, 255, 220), width=P(2.5))
    dr.line([P(x - g - 6), P(y), P(x + g + 6), P(y)], fill=col + (235,), width=P(2.5))
    dr.line([P(x), P(y - g - 6), P(x), P(y + g + 6)], fill=col + (235,), width=P(2.5))


def game_frame(T, BASE, st, t, tc):
    im = BASE.copy()
    CUR[0] = im
    dr = ImageDraw.Draw(im, "RGBA")
    f, E = T.frame_at(t)
    ro, rf = T.last(T.ours, T.ot, t), T.last(T.fl, T.flt, t)
    k = T.ctrl(f["mode"])
    rec = ro if k == "model" else rf
    draw_heat(dr, st.heat[k], WHO_COL[k])
    if rec and rec.get("cell") and (rec.get("card") if k == "model" else rec.get("top")):
        cross(dr, rec["cell"], WHO_COL[k])
    draw_units(T, dr, f, E)
    draw_plays(T, dr, t)
    arena_frame(T, dr, f, st, tc)
    left_panel(T, st, dr, t, tc, f, ro, rf)
    right_panel(T, st, dr, t, tc, f, ro, rf)
    return im


def result_words(T):
    r = T.res
    w = r.get("result")
    s = "WIN" if w == 1.0 else ("LOSS" if w == 0.0 else "DRAW")
    return s, "%s : %s" % (r.get("crowns_for", "?"), r.get("crowns_against", "?"))


def card_frame(T, args, end, u):
    im = Image.new("RGB", (WV * S, HV * S), BG)
    CUR[0] = im
    dr = ImageDraw.Draw(im, "RGBA")
    a = int(255 * min(1.0, u / 0.4))
    s, cr = result_words(T)
    rc = BLUE if s == "WIN" else (RED if s == "LOSS" else INK)
    if not end:
        text(dr, 140, 150, "HYBRID AGENT A  ·  simulator game", F(24), MUTE + (a,))
        text(dr, 140, 196, args.title, F(54), INK + (a,))
        text(dr, 140, 280, "vs " + args.opp_label + "   ·   seed %d   ·   our seat 0 (bottom, blue)" % T.M["seed"], F(28, False),
             INK + (a,))
        text(dr, 140, 336, args.pick, F(22, False), MUTE + (a,))
        text(dr, 140, 410, "Two networks watch every tick; a fixed rule picks who acts:", F(26, False), INK + (a,))
        dr.rounded_rectangle(box(140, 462, 760, 70), P(18), fill=GOLD + (int(a * 0.92),))
        text(dr, 520, 497, "ATTACK — our model decides", F(28), BG + (a,), "mm")
        dr.rounded_rectangle(box(140, 548, 760, 70), P(18), fill=CYAN + (int(a * 0.92),))
        text(dr, 520, 583, "DEFENCE — FirstLight decides", F(28), BG + (a,), "mm")
        text(dr, 940, 480, "no enemy troop on our side of the river", F(20, False), MUTE + (a,))
        text(dr, 940, 566, "an enemy troop on our side of the river", F(20, False), MUTE + (a,))
        text(dr, 140, 660, "Final result:  %s  %s  (crowns, fusion : opponent)  at %s" % (
            s, cr, mmss(T.t_end)), F(30), rc + (a,))
        text(dr, 140, 730, "Heatmap = where the network in control would place its preferred card.", F(21, False),
             MUTE + (a,))
        text(dr, 140, 762, "Played at real speed. Rings mark executed plays: gold ours, cyan FirstLight, red opponent.",
             F(21, False), MUTE + (a,))
        text(dr, 140, 1010, ATTRIB, F(16, False), MUTE + (a,))
    else:
        text(dr, WV / 2, 300, s, F(120), rc + (a,), "mm")
        text(dr, WV / 2, 420, "crowns %s  (fusion : opponent)   ·   game ended at %s" % (cr, mmss(T.t_end)), F(30, False),
             INK + (a,), "mm")
        n = {"model": 0, "fl": 0, "opp": 0}
        for p in T.plays:
            n[p["k"]] += 1
        dfr = T.dcum[-1] / max(1, T.ncum[-1])
        lines = [("plays by our model", str(n["model"]), GOLD), ("plays by FirstLight", str(n["fl"]), CYAN),
                 ("plays by the opponent", str(n["opp"]), RED),
                 ("time in defence (FirstLight in control)", "%d%%" % round(100 * dfr), CYAN),
                 ("our commands dropped at a mode switch", str(len(T.drops)), MUTE)]
        for j, (l, v, c) in enumerate(lines):
            y = 530 + j * 56
            text(dr, WV / 2 + 40, y, l, F(26, False), MUTE + (a,), "ra")
            text(dr, WV / 2 + 70, y, v, F(30), c + (a,), "la")
        text(dr, WV / 2, 880, args.title + "  ·  vs " + args.opp_label + "  ·  seed %d" % T.M["seed"], F(22, False),
             MUTE + (a,), "mm")
        text(dr, WV / 2, 1010, ATTRIB, F(16, False), MUTE + (a,), "mm")
    return im


# ------------------------------------------------------------------------------------------------ driver
def plan(T, args):
    t0 = args.from_t
    t1 = min(args.to_t if args.to_t is not None else T.t_end, T.t_end)
    n_title = 0 if args.no_cards else int(TITLE_S * FPS)
    n_game = int(round((t1 - t0) * FPS)) + 1
    n_end = 0 if args.no_cards else int(END_S * FPS)
    return t0, t1, n_title, n_game, n_end


def render_range(T, args, fa, fb, out):
    t0, t1, n_title, n_game, n_end = plan(T, args)
    BASE = static_base(T, args)
    st = State()
    # warm the smoothed state (heat EMA) up to the first frame of this chunk
    g_first = max(0, fa - n_title)
    for gi in range(max(0, g_first - 60), g_first):
        st.update(T, t0 + gi / FPS, gi / FPS)
    ff = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           "%dx%d" % (WV, HV), "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-crf", "18", "-preset", "medium", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    keep = set(int(x) for x in args.keep.split(",")) if args.keep else set()
    for fi in range(fa, fb):
        if fi < n_title:
            im = card_frame(T, args, False, fi / FPS)
        elif fi < n_title + n_game:
            gi = fi - n_title
            t = t0 + gi / FPS
            st.update(T, t, gi / FPS)
            im = game_frame(T, BASE, st, t, gi / FPS)
        else:
            im = card_frame(T, args, True, (fi - n_title - n_game) / FPS)
        im = im.resize((WV, HV), Image.LANCZOS)
        ff.stdin.write(im.tobytes())
        if fi in keep:
            im.save(os.path.join(args.keep_dir, "frame_%05d.png" % fi))
    ff.stdin.close()
    ff.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("out")
    ap.add_argument("--title", default="Hybrid agent game")
    ap.add_argument("--opp_label", default="FirstLight General")
    ap.add_argument("--pick", default="Picked by a fixed rule: the game closest to the median outcome of its group.")
    ap.add_argument("--from_t", type=float, default=0.0)
    ap.add_argument("--to_t", type=float, default=None)
    ap.add_argument("--no_cards", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--keep", default="", help="comma list of output frame numbers to save as PNG")
    ap.add_argument("--keep_dir", default=".")
    ap.add_argument("--chunk", default=None, help="internal: fa:fb")
    args = ap.parse_args()
    T = Trace(args.trace)
    t0, t1, n_title, n_game, n_end = plan(T, args)
    N = n_title + n_game + n_end
    if args.chunk:
        fa, fb = map(int, args.chunk.split(":"))
        render_range(T, args, fa, fb, args.out)
        return
    print("frames %d (title %d, game %d = %.2f..%.2f s, end %d) -> %.1f s" % (N, n_title, n_game, t0, t1, n_end, N / FPS),
          flush=True)
    if args.workers <= 1:
        render_range(T, args, 0, N, args.out)
    else:
        tmp = tempfile.mkdtemp(prefix="hybr_", dir=os.path.dirname(os.path.abspath(args.out)))
        bounds = np.linspace(0, N, args.workers + 1).astype(int)
        procs, segs = [], []
        for w in range(args.workers):
            seg = os.path.join(tmp, "seg%02d.mp4" % w)
            segs.append(seg)
            cmd = [sys.executable, os.path.abspath(__file__), args.trace, seg, "--title", args.title, "--opp_label",
                   args.opp_label, "--pick", args.pick, "--from_t", str(args.from_t), "--chunk",
                   "%d:%d" % (bounds[w], bounds[w + 1]), "--keep", args.keep, "--keep_dir", args.keep_dir]
            if args.to_t is not None:
                cmd += ["--to_t", str(args.to_t)]
            if args.no_cards:
                cmd += ["--no_cards"]
            procs.append(subprocess.Popen(cmd))
        rc = [p.wait() for p in procs]
        assert not any(rc), rc
        lst = os.path.join(tmp, "list.txt")
        open(lst, "w").write("".join("file '%s'\n" % s for s in segs))
        subprocess.check_call([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                               "-movflags", "+faststart", args.out])
        for s in segs:
            os.remove(s)
        os.remove(lst)
        os.rmdir(tmp)
    print("done", args.out, flush=True)


if __name__ == "__main__":
    main()
