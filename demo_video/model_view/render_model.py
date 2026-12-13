import json, math, sys, os, subprocess, numpy as np
from PIL import Image, ImageDraw, ImageFont
d = json.load(open(os.environ["CLIP"])); LABEL = os.environ["LABEL"]; rows = d["rows"]; T0 = rows[0]["t"]; DUR = rows[-1]["t"] - T0 + 1.5; TAU = d["meta"]["play_threshold"]; plays = d["plays"]; events = d["events"]
S = 2; VW, VH, FH = 720, 1560, 112; FPS = 30
def F(sz, bold=True):
  f = ImageFont.truetype("/System/Library/Fonts/SFNSRounded.ttf", int(sz * S)); f.set_variation_by_name("Bold" if bold else "Medium"); return f
BG = (13, 20, 36); PANEL = (22, 32, 54); GOLD = (255, 200, 61); RED = (255, 99, 99); INK = (236, 241, 250); MUTE = (132, 148, 176); DIM = (44, 58, 88)
NAME = {"hog-rider": "Hog Rider", "ice-golem": "Ice Golem", "musketeer": "Musketeer", "fireball": "Fireball", "cannon": "Cannon", "skeletons": "Skeletons", "ice-spirit": "Ice Spirit", "the-log": "The Log"}
K = 720 / 592; CW, CH = 30.477 * K, 25.0 * K; AX, AY = 18.352 * K, 156.587 * K; AW = 18 * CW
def P(v): return int(round(v * S))
def box(x, y, w, h): return [P(x), P(y), P(x + w), P(y + h)]
def cxy(x, y): return AX + (x + .5) * CW, AY + (y + .5) * CH
def spring(u): return 0.0 if u <= 0 else 1 - math.exp(-8.5 * u) * math.cos(8.0 * u)
def row_at(t):
  i = min(max(int(round((t - rows[0]["t"]) / 0.1)), 0), len(rows) - 1)
  while i > 0 and rows[i]["t"] > t: i -= 1
  return rows[i]
tk = np.load("ticks.npy"); el = np.round(tk - 2.57); m = (np.abs(tk - el - 2.57) < 0.18) & (el >= 12) & (el <= 218); tk, el = tk[m], el[m]; _, ui = np.unique(el, return_index=True); tk, el = tk[ui], el[ui]
def g_of_v(v): return float(np.interp(v, tk, el)) if tk[0] <= v <= tk[-1] else float(el[0] + (v - tk[0]) if v < tk[0] else el[-1] + (v - tk[-1]))
def v_of_g(g): return float(np.interp(g, el, tk))
F0 = int(round(v_of_g(T0) * 30)); print("ticks used", len(tk), "start frame", F0)
cap = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", "plain.mp4", "-vf", f"select=gte(n\\,{F0})", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, bufsize=1 << 24); r0 = row_at(T0); heat = np.array(r0["heat"]); pv = r0["pc"][r0["top"]]; prev_top = (r0["hand"][r0["top"]]); top_t = -9.0; prev_play = False; play_t = -9.0
def stamp(im, x, y, s, col, u):
  sc = 1.5 - 0.5 * spring(u); al = int(255 * min(1, u * 8) * (1 if u < 1.7 else max(0, 1 - (u - 1.7) / .4)))
  if al <= 0: return
  f = F(27); w = int(f.getlength(s)) + P(38); h = P(58)
  t = Image.new("RGBA", (w, h), (0, 0, 0, 0)); td = ImageDraw.Draw(t)
  td.rounded_rectangle([0, 0, w - 1, h - 1], P(15), fill=col + (255,), outline=(255, 255, 255, 255), width=P(3)); td.text((w // 2, h // 2), s, font=f, fill=BG, anchor="mm")
  t = t.resize((max(2, int(w * sc)), max(2, int(h * sc))), Image.BICUBIC).rotate(-7, expand=True, resample=Image.BICUBIC)
  if al < 255: t.putalpha(t.getchannel("A").point(lambda a: a * al // 255))
  im.paste(t, (P(x) - t.width // 2, P(y) - t.height // 2), t)
def frame(fi):
  global heat, pv, prev_top, top_t, prev_play, play_t
  tc = fi / FPS; t = g_of_v((F0 + fi) / 30); r = row_at(t)
  im = Image.new("RGB", (VW * S, (VH + FH) * S), BG); raw = cap.stdout.read(VW * VH * 3); ok = len(raw) == VW * VH * 3
  if ok: im.paste(Image.fromarray((np.frombuffer(raw, np.uint8).reshape(VH, VW, 3) * 0.9).astype(np.uint8)).resize((VW * S, VH * S), Image.BICUBIC), (0, 0))
  dr = ImageDraw.Draw(im, "RGBA")
  heat = heat + (np.array(r["heat"]) - heat) * 0.2; hm = heat / max(heat.max(), 1e-6)
  for y in range(32):
    for x in range(18):
      a = float(hm[y, x])
      if a > 0.04:
        cx, cy = cxy(x, y); rr = 0.46 * CW * (0.35 + 0.65 * a ** 0.5)
        dr.ellipse(box(cx - rr, cy - rr, 2 * rr, 2 * rr), fill=GOLD + (int(70 + 175 * a ** 0.6),), outline=(40, 28, 0, int(150 * a ** 0.6)), width=P(1.4))
  for e in events:
    u = t - e[0]
    if u < 0 or u > 1.4: continue
    x, y = cxy(e[4], e[5]); own = e[1] == 0; col = (255, 255, 255) if own else RED; al = int(255 * (1 - u / 1.4))
    rr = 20 + 58 * (1 - math.exp(-4 * u)); dr.ellipse(box(x - rr, y - rr, 2 * rr, 2 * rr), outline=col + (al,), width=P(6 if own else 4))
  for q in plays:
    u = t - q["t"]
    if 0 <= u < 2.2:
      x, y = cxy(q["x"], q["y"]); px, py = cxy(*q["pred_cell_given_card"]); g = 20 * spring(u)
      dr.line([P(px - g), P(py), P(px + g), P(py)], fill=(255, 255, 255, 235), width=P(5)); dr.line([P(px), P(py - g), P(px), P(py + g)], fill=(255, 255, 255, 235), width=P(5))
      ok2 = q["card_ok"] and q["cell_ok"]; s = "MATCH" if ok2 else ("right card, off spot" if q["card_ok"] else f"model wanted {NAME[q['pred_card']]}")
      stamp(im, min(max(x + 70, 190), VW - 190), max(y - 70, 60), s, GOLD if ok2 else (176, 188, 208), u)
  y0 = VH; top = r["hand"][r["top"]]
  if top != prev_top: prev_top = top; top_t = tc
  pv += (r["pc"][r["top"]] - pv) * 0.25; nolegal = sum(r["pc"]) == 0; now = (r["p_play"] > TAU if TAU == 0.5 else r["p_play"] >= TAU) and not nolegal
  if now != prev_play: prev_play = now; play_t = tc
  dr.text((P(22), P(y0 + 14)), LABEL + " PICKS", font=F(17), fill=MUTE)
  k = 0.9 + 0.1 * spring(tc - top_t); dr.text((P(22), P(y0 + 38)), ("no legal card" if nolegal else f"{NAME.get(top, top)}  {round(min(pv, 1) * 100)}%"), font=F(34 * k), fill=MUTE if nolegal else GOLD)
  dr.text((P(22), P(y0 + 92)), "replay differs from real game after 2:46" if t >= 166 else "model sees the simulator replay of this game", font=F(15, False), fill=RED if t >= 166 else MUTE, anchor="lm")
  k = 0.9 + 0.1 * spring(tc - play_t); w, h = 190 * k, 56 * k; cx = VW - 122
  dr.rounded_rectangle(box(cx - w / 2, y0 + 34 - h / 2, w, h), P(h / 2), fill=GOLD if now else DIM); dr.text((P(cx), P(y0 + 34)), "PLAY NOW" if now else "WAIT", font=F(26 * k), fill=BG if now else MUTE, anchor="mm")
  nd = sum(1 for q in plays if q["t"] <= t); nc = sum(1 for q in plays if q["t"] <= t and q["card_ok"]); nb = sum(1 for q in plays if q["t"] <= t and q["card_ok"] and q["cell_ok"])
  dr.text((P(VW - 22), P(y0 + 92)), f"card right {nc}/{nd}   card + spot right {nb}/{nd}", font=F(18, False), fill=INK if nd else MUTE, anchor="rm")
  return im.resize((VW, VH + FH), Image.LANCZOS)
out = sys.argv[1]; n = int(sys.argv[3]) if len(sys.argv) > 3 else int(DUR * FPS); keep = {int(x) for x in sys.argv[2].split(",")} if len(sys.argv) > 2 else set()
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VW}x{VH + FH}", "-r", str(FPS), "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
for fi in range(n):
  im = frame(fi); ff.stdin.write(im.tobytes())
  if fi in keep: im.save(f"L{fi:04d}.png")
ff.stdin.close(); ff.wait(); print("done", n)
