import json, math, sys, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
d = json.load(open("clip_bbd.json")); rows = d["rows"]; T0 = d["t0"]; TAU = 0.1256
S = 2; WV, HV = 1920, 1080; FPS = 30; DUR = 10.0
def F(sz, bold=True):
  try:
    f = ImageFont.truetype("/System/Library/Fonts/SFNSRounded.ttf", int(sz * S)); f.set_variation_by_name("Bold" if bold else "Medium"); return f
  except Exception:
    return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf", int(sz * S))
BG = (13, 20, 36); PANEL = (22, 32, 54); GOLD = (255, 200, 61); BLUE = (77, 163, 255); RED = (255, 99, 99); INK = (236, 241, 250); MUTE = (132, 148, 176); DIM = (44, 58, 88)
NAME = {"hog-rider": "Hog Rider", "ice-golem": "Ice Golem", "musketeer": "Musketeer", "fireball": "Fireball", "cannon": "Cannon", "skeletons": "Skeletons",
        "ice-spirit": "Ice Spirit", "the-log": "The Log", "furnace": "Furnace", "mighty-miner": "Mighty Miner"}
SHORT = {"hog-rider": "HOG", "ice-golem": "GOLEM", "musketeer": "MUSK", "fireball": "FIRE", "cannon": "CANN", "skeletons": "SKEL", "ice-spirit": "SPIRIT",
         "the-log": "LOG", "furnace": "FURN", "mighty-miner": "MINER"}
COST = {"hog-rider": 4, "ice-golem": 2, "musketeer": 4, "fireball": 4, "cannon": 3, "skeletons": 1, "ice-spirit": 1, "the-log": 2}
G = json.load(open("grid.json")); K = 1000 / 1280; VX, VY = 170, 40; VWID = 592 * K
CW, CH = G["cw"] * K, 25.0 * K; AX, AY = VX + G["ox"] * K, VY + G["oy"] * K; AW, AH = 18 * CW, 32 * CH
cap = cv2.VideoCapture("sdr.mp4")
MASK = Image.new("L", (int(VWID * S), 1000 * S), 0); ImageDraw.Draw(MASK).rounded_rectangle([0, 0, MASK.width - 1, MASK.height - 1], 44 * S, fill=255)
def P(v): return int(round(v * S))
def box(x, y, w, h): return [P(x), P(y), P(x + w), P(y + h)]
def cxy(x, y): return AX + (x + .5) * CW, AY + (y + .5) * CH
def spring(u, k=0, z=0): return 0.0 if u <= 0 else 1 - math.exp(-8.5 * u) * math.cos(8.0 * u)
def text_c(dr, x, y, s, f, fill): dr.text((P(x), P(y)), s, font=f, fill=fill, anchor="mm")

def static():
  im = Image.new("RGB", (WV * S, HV * S), BG); dr = ImageDraw.Draw(im, "RGBA")
  dr.rounded_rectangle(box(VX - 10, VY - 10, VWID + 20, 1020), P(52), fill=PANEL)
  PX = 800
  dr.text((P(PX), P(64)), "INSIDE THE MODEL", font=F(46), fill=INK)
  dr.text((P(PX), P(124)), "Real screen recording. The gold dots are the model, live.", font=F(22, False), fill=MUTE)
  for y, n, q in [(210, "1", "WHEN to play?"), (420, "2", "WHICH card?"), (862, "3", "WHERE?")]:
    dr.ellipse(box(PX, y, 44, 44), fill=GOLD); text_c(dr, PX + 22, y + 22, n, F(24), BG); dr.text((P(PX + 60), P(y + 3)), q, font=F(30), fill=INK)
  dr.ellipse(box(PX + 60, 922, 26, 26), fill=GOLD + (235,)); dr.text((P(PX + 100), P(920)), "model's placement heatmap", font=F(22, False), fill=MUTE)
  dr.ellipse(box(PX + 470, 920, 30, 30), outline=INK, width=P(4)); dr.text((P(PX + 514), P(920)), "where the player tapped", font=F(22, False), fill=MUTE)
  return im
BASE = static()

def row_at(t):
  i = min(max(int(round((t - rows[0]["t"]) / 0.1)), 0), len(rows) - 1)
  while i > 0 and rows[i]["t"] > t: i -= 1
  return rows[i]
class Sp:
  def __init__(s, v, k=150.0, c=21.0): s.x, s.v, s.k, s.c = v, 0.0, k, c
  def step(s, target, dt=1 / FPS):
    for _ in range(4):
      a = s.k * (target - s.x) - s.c * s.v; s.v += a * dt / 4; s.x += s.v * dt / 4
    return s.x
r0 = row_at(T0); sp_p = Sp(r0["p_play"]); sp_c = [Sp(v) for v in r0["pc"]]; heat = np.array(r0["heat"][r0["top"]])
prev_hand = list(r0["hand"]); swap_t = [-9.0] * 4; prev_top = r0["top"]; top_t = -9.0; prev_play = r0["p_play"] >= TAU; play_t = -9.0
plays = d["plays"]; events = d["events"]

def stamp(im, x, y, s, col, u):
  sc = 1.5 - 0.5 * spring(u); al = int(255 * min(1, u * 8) * (1 if u < 1.7 else max(0, 1 - (u - 1.7) / .4)))
  if al <= 0: return
  f = F(24); w = int(f.getlength(s)) + P(36); h = P(52)
  t = Image.new("RGBA", (w, h), (0, 0, 0, 0)); td = ImageDraw.Draw(t)
  td.rounded_rectangle([0, 0, w - 1, h - 1], P(14), fill=col + (255,), outline=(255, 255, 255, 255), width=P(3)); td.text((w // 2, h // 2), s, font=f, fill=BG, anchor="mm")
  t = t.resize((max(2, int(w * sc)), max(2, int(h * sc))), Image.BICUBIC).rotate(-8, expand=True, resample=Image.BICUBIC)
  if al < 255: t.putalpha(t.getchannel("A").point(lambda a: a * al // 255))
  im.paste(t, (P(x) - t.width // 2, P(y) - t.height // 2), t)

def frame(fi):
  global heat, prev_hand, prev_top, top_t, prev_play, play_t
  tc = fi / FPS; t = T0 + tc; r = row_at(t)
  im = BASE.copy()
  ok, fr = cap.read()
  if ok:
    v = Image.fromarray((cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) * 0.86).astype(np.uint8)).resize(MASK.size, Image.LANCZOS); im.paste(v, (P(VX), P(VY)), MASK)
  dr = ImageDraw.Draw(im, "RGBA")
  for k in range(4):
    if r["hand"][k] != prev_hand[k]: swap_t[k] = tc
  prev_hand = list(r["hand"])
  if r["top"] != prev_top: top_t = tc; prev_top = r["top"]
  heat = heat + (np.array(r["heat"][r["top"]]) - heat) * 0.22
  hm = heat / max(heat.max(), 1e-6)
  for y in range(32):
    for x in range(18):
      a = float(hm[y, x])
      if a > 0.04:
        cx, cy = cxy(x, y); rr = 0.46 * CW * (0.35 + 0.65 * a ** 0.5)
        dr.ellipse(box(cx - rr, cy - rr, 2 * rr, 2 * rr), fill=GOLD + (int(70 + 175 * a ** 0.6),), outline=(40, 28, 0, int(150 * a ** 0.6)), width=P(1.2))
  for e in events:
    u = t - e[0]
    if u < 0 or u > 1.4: continue
    x, y = cxy(e[4], e[5]); own = e[1] == 0; col = (255, 255, 255) if own else RED; al = int(255 * (1 - u / 1.4))
    rr = 16 + 46 * (1 - math.exp(-4 * u)); dr.ellipse(box(x - rr, y - rr, 2 * rr, 2 * rr), outline=col + (al,), width=P(5 if own else 3.5))
  PX = 800
  p = max(0.0, sp_p.step(r["p_play"])); now_play = r["p_play"] >= TAU
  if now_play != prev_play: play_t = tc; prev_play = now_play
  BW = 760; by = 286; dr.rounded_rectangle(box(PX, by, BW, 46), P(23), fill=DIM)
  fw = max(46, BW * min(1.0, p / 0.8)); dr.rounded_rectangle(box(PX, by, fw, 46), P(23), fill=GOLD if now_play else (96, 122, 170))
  tx = PX + BW * TAU / 0.8; dr.rounded_rectangle(box(tx - 3, by - 12, 6, 70), P(3), fill=INK); dr.text((P(tx - 44), P(by + 66)), "threshold", font=F(18, False), fill=MUTE)
  pu = spring(tc - play_t, 12, 5); w0 = 200 * (0.7 + 0.3 * pu); h0 = 66 * (0.7 + 0.3 * pu); cx0 = PX + BW + 150
  dr.rounded_rectangle(box(cx0 - w0 / 2, by + 23 - h0 / 2, w0, h0), P(h0 / 2), fill=GOLD if now_play else DIM)
  text_c(dr, cx0, by + 23, "PLAY NOW" if now_play else "WAIT", F(30 * (0.7 + 0.3 * pu)), BG if now_play else MUTE)
  dr.text((P(PX + 310), P(213)), f"P(play within 0.5 s) = {min(p, 1):.2f}", font=F(24, False), fill=MUTE)
  TW, TH, GAP = 214, 330, 22; ty = 492
  for k in range(4):
    v = min(1.0, max(0.0, sp_c[k].step(r["pc"][k]))); top = k == r["top"]
    sc = (0.82 + 0.18 * spring(tc - swap_t[k])) * (1.0 + (0.05 * spring(tc - top_t) if top else 0.0))
    cx = PX + k * (TW + GAP) + TW / 2; cy = ty + TH / 2; w, h = TW * sc, TH * sc; x0, y0 = cx - w / 2, cy - h / 2
    dr.rounded_rectangle(box(x0, y0, w, h), P(26 * sc), fill=PANEL, outline=GOLD if top else DIM, width=P(5 if top else 2.5))
    fh = (h - 12) * v
    if fh > 6: dr.rounded_rectangle(box(x0 + 6, y0 + h - 6 - fh, w - 12, fh), P(20 * sc), fill=(GOLD if top else (96, 122, 170)) + (70,))
    c = r["hand"][k]; text_c(dr, cx, y0 + 44 * sc, NAME.get(c, c), F(25 * sc), INK)
    text_c(dr, cx, cy + 14 * sc, f"{round(v * 100)}%", F(68 * sc), GOLD if top else INK)
    dr.ellipse(box(cx - 24 * sc, y0 + h - 70 * sc, 48 * sc, 48 * sc), fill=(190, 92, 232)); text_c(dr, cx, y0 + h - 46 * sc, str(COST.get(c, "")), F(24 * sc), (255, 255, 255))
  nx = PX + 4 * (TW + GAP) + 10; dr.text((P(nx), P(ty + 8)), "NEXT", font=F(18), fill=MUTE)
  dr.rounded_rectangle(box(nx, ty + 40, 104, 70), P(16), fill=PANEL, outline=DIM, width=P(2)); text_c(dr, nx + 52, ty + 75, SHORT.get(r["next"], r["next"][:4].upper()), F(20), MUTE)
  m = int(t); dr.text((P(1640), P(70)), f"{m // 60}:{m % 60:02d}", font=F(46), fill=GOLD); dr.text((P(1640), P(124)), "match time", font=F(20, False), fill=MUTE)
  nc = sum(1 for q in plays if q["t"] <= t and q["card_ok"]); nb = sum(1 for q in plays if q["t"] <= t and q["card_ok"] and q["cell_ok"]); nd = sum(1 for q in plays if q["t"] <= t)
  lastp = max([q["t"] for q in plays if q["t"] <= t], default=-99); pu = 0.75 + 0.25 * spring(t - lastp, 12, 5) if nd else 1
  for j, (lab, n) in enumerate([("card", nc), ("card + spot", nb)]):
    x0 = PX + 60 + j * 330; dr.rounded_rectangle(box(x0, 984, 300, 60), P(30), fill=PANEL, outline=DIM, width=P(2))
    text_c(dr, x0 + 150, 1014, f"{lab} right  {n} / {nd}", F(25 * pu), INK if nd else MUTE)
  for q in plays:
    u = t - q["t"]
    if u < 0: continue
    x, y = cxy(q["x"], q["y"]); px, py = cxy(*q["pred_cell_given_card"])
    if u < 2.2:
      g = 16 * spring(u, 12, 5); dr.line([P(px - g), P(py), P(px + g), P(py)], fill=(255, 255, 255, 230), width=P(4)); dr.line([P(px), P(py - g), P(px), P(py + g)], fill=(255, 255, 255, 230), width=P(4))
      ok = q["card_ok"] and q["cell_ok"]
      stamp(im, min(max(x + 60, AX + 130), AX + AW - 130), y - 58, "MATCH" if ok else f"model wanted {NAME[q['pred_card']]}", GOLD if ok else (170, 182, 204), u)
  return im.resize((WV, HV), Image.LANCZOS)

out = sys.argv[1]; n = int(DUR * FPS)
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WV}x{HV}", "-r", str(FPS), "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
keep = {int(x) for x in sys.argv[2].split(",")} if len(sys.argv) > 2 else set()
for fi in range(n):
  im = frame(fi); ff.stdin.write(im.tobytes())
  if fi in keep: im.save(f"f{fi:03d}.png")
ff.stdin.close(); ff.wait(); print("done", n)
