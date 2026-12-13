import json, gzip, math, sys, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
D = json.load(gzip.open("/Volumes/TOSHIBA EXT/CR/CR re/sim_tuning/real_replay_20261210/states.json.gz")); FR = D["frames"]
S = 2; WV, HV, FPS = 1920, 1080, 30
def F(sz, bold=True):
  f = ImageFont.truetype("/System/Library/Fonts/SFNSRounded.ttf", int(sz * S)); f.set_variation_by_name("Bold" if bold else "Medium"); return f
BG = (13, 20, 36); PANEL = (22, 32, 54); GOLD = (255, 200, 61); BLUE = (77, 163, 255); RED = (255, 99, 99); INK = (236, 241, 250); MUTE = (132, 148, 176); DIM = (44, 58, 88)
SHORT = {"HogRider": "HOG", "IceGolemite": "GOLEM", "Musketeer": "MUSK", "Skeleton": "", "IceSpirits": "SPR", "Cannon": "CANN", "Assassin": "BAND", "Ghost": "GHOST", "Ghost_EV1": "GHOST", "GiantBuffer": "RUNE",
         "ArcherQueen": "QUEEN", "Tesla": "TESLA", "Tesla_EV1": "TESLA", "RamRider": "RIDER", "Ram": "RAM"}
RAD = {"Skeleton": 9, "IceSpirits": 13, "IceGolemite": 24, "GiantBuffer": 26, "Cannon": 23, "Tesla": 23, "Tesla_EV1": 23, "Ghost_EV1_Summon_Left": 10, "Ghost_EV1_Summon_Right": 10}
CELL = 31; AX, AY = 1010, 44; AW, AH = 18 * CELL, 32 * CELL; VH = 1080; VWID = int(720 * VH / 1560); VX = 60
def P(v): return int(round(v * S))
def box(x, y, w, h): return [P(x), P(y), P(x + w), P(y + h)]
def sxy(x, y): return AX + x / 1000 * CELL, AY + (32 - y / 1000) * CELL
tk = np.load("ticks.npy"); el = np.round(tk - 2.57); m = (np.abs(tk - el - 2.57) < 0.18) & (el >= 12) & (el <= 218); tk, el = tk[m], el[m]; _, ui = np.unique(el, return_index=True); tk, el = tk[ui], el[ui]
def v_of_g(g): return float(np.interp(g, el, tk)) if g >= el[0] else float(tk[0] - (el[0] - g))
cap = cv2.VideoCapture("plain.mp4"); last = [-1, None]
def vframe(g):
  i = int(round(v_of_g(g) * 30))
  if i != last[0]:
    if i != last[0] + 1: cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, f = cap.read(); last[0] = i
    if ok: last[1] = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).resize((VWID * S, VH * S), Image.BICUBIC)
  return last[1]
def static():
  im = Image.new("RGB", (WV * S, HV * S), BG); dr = ImageDraw.Draw(im, "RGBA")
  dr.rounded_rectangle(box(AX - 12, AY - 12, AW + 24, AH + 24), P(20), fill=PANEL)
  for y in range(32):
    for x in range(18):
      a = (x + y) % 2
      if y in (15, 16): c = (30, 98, 140) if a else (27, 90, 130)
      elif y < 15: c = (52, 34, 60) if a else (47, 30, 55)
      else: c = (24, 56, 82) if a else (21, 50, 74)
      if y in (15, 16) and x in (2, 3, 4, 13, 14, 15): c = (140, 108, 62) if a else (130, 100, 56)
      dr.rectangle(box(AX + x * CELL, AY + y * CELL, CELL, CELL), fill=c)
  dr.text((P(600), P(70)), "REAL GAME", font=F(20), fill=MUTE); dr.text((P(600), P(98)), "vs", font=F(20, False), fill=MUTE); dr.text((P(600), P(126)), "SIMULATOR", font=F(20), fill=MUTE)
  dr.text((P(600), P(190)), "Same plays,", font=F(34), fill=INK); dr.text((P(600), P(232)), "replayed in crforge", font=F(34), fill=INK)
  dr.text((P(600), P(300)), "Both sides follow the recorded", font=F(19, False), fill=MUTE); dr.text((P(600), P(326)), "cards, cells and times.", font=F(19, False), fill=MUTE)
  dr.text((P(600), P(352)), "Nobody decides anything.", font=F(19, False), fill=MUTE)
  return im
BASE = static()
def ents(t):
  i = min(int(t / 0.1), len(FR) - 2); a = (t - FR[i]["t"]) / 0.1; A = {e[0]: e for e in FR[i]["entities"]}; out = []
  for e in FR[i + 1]["entities"]:
    p = A.get(e[0])
    out.append(e if p is None else [e[0], e[1], e[2], e[3], p[4] + (e[4] - p[4]) * a, p[5] + (e[5] - p[5]) * a, p[6], e[7]])
  return FR[i], out
def frame(fi):
  t = fi / FPS; f, E = ents(t); im = BASE.copy(); v = vframe(t)
  if v is not None: im.paste(v, (P(VX), 0))
  dr = ImageDraw.Draw(im, "RGBA"); seen = set()
  for e in E:
    if e[3] == "area":
      x, y = sxy(e[4], e[5]); r = 2.2 * CELL; dr.ellipse(box(x - r, y - r, 2 * r, 2 * r), fill=(255, 255, 255, 34), outline=(255, 255, 255, 90), width=P(2))
  for e in E:
    if e[3] != "tower": continue
    seen.add((e[2], e[1], e[4])); x, y = sxy(e[4], e[5]); col = BLUE if e[2] == 0 else RED; h = (2.0 if e[1] == "KingTower" else 1.5) * CELL
    dr.rounded_rectangle(box(x - h, y - h, 2 * h, 2 * h), P(9), fill=col + (80,), outline=col + (210,), width=P(2.5))
    dr.text((P(x), P(y - 6)), str(int(e[6])), font=F(17), fill=INK, anchor="mm")
    dr.rounded_rectangle(box(x - h + 6, y + 10, 2 * h - 12, 7), P(3), fill=(0, 0, 0, 120)); dr.rounded_rectangle(box(x - h + 6, y + 10, max(2, (2 * h - 12) * e[6] / max(e[7], 1)), 7), P(3), fill=col)
  for (sd, nm, x0, y0) in [(1, "PrincessTower", 3500, 25500), (1, "PrincessTower", 14500, 25500), (0, "PrincessTower", 3500, 6500), (0, "PrincessTower", 14500, 6500)]:
    if (sd, nm, x0) not in seen:
      x, y = sxy(x0, y0); h = 1.5 * CELL; dr.rounded_rectangle(box(x - h, y - h, 2 * h, 2 * h), P(9), fill=(0, 0, 0, 90), outline=(120, 120, 120, 160), width=P(2)); dr.text((P(x), P(y)), "DOWN", font=F(15), fill=MUTE, anchor="mm")
  for e in sorted([e for e in E if e[3] == "character"], key=lambda e: -e[5]):
    x, y = sxy(e[4], e[5]); col = BLUE if e[2] == 0 else RED; r = RAD.get(e[1], 19)
    dr.ellipse(box(x - r, y - r, 2 * r, 2 * r), fill=col, outline=(255, 255, 255), width=P(2))
    s = SHORT.get(e[1], "")
    if s and r >= 13: dr.text((P(x), P(y)), s, font=F(10.5 if r < 22 else 11.5), fill=BG, anchor="mm")
    if e[7] > 0 and r >= 13:
      w = 2 * r; dr.rectangle(box(x - r, y - r - 8, w, 4.5), fill=(0, 0, 0, 150)); dr.rectangle(box(x - r, y - r - 8, w * max(0, e[6]) / e[7], 4.5), fill=(120, 230, 140))
  for e in E:
    if e[3] == "projectile":
      x, y = sxy(e[4], e[5]); r = 9 if "Fireball" in e[1] or "Log" in e[1] else 4.5; dr.ellipse(box(x - r, y - r, 2 * r, 2 * r), fill=GOLD if e[2] == 0 else (255, 170, 170))
  mm = int(t); dr.text((P(600), P(430)), f"{mm // 60}:{mm % 60:02d}", font=F(64), fill=GOLD); dr.text((P(600), P(506)), "match time", font=F(19, False), fill=MUTE)
  for j, (lab, col) in enumerate((("Sim elixir, you", BLUE), ("Sim elixir, opponent", RED))):
    y = 580 + j * 74; dr.text((P(600), P(y)), lab, font=F(17, False), fill=MUTE); dr.rounded_rectangle(box(600, y + 28, 330, 18), P(9), fill=DIM)
    dr.rounded_rectangle(box(600, y + 28, max(18, 330 * min(f["elixir"][j], 10) / 10), 18), P(9), fill=col); dr.text((P(942), P(y + 37)), f'{f["elixir"][j]:.0f}', font=F(18), fill=INK, anchor="lm")
  dr.text((P(600), P(760)), f'Sim crowns  {f["crowns"][0]} : {f["crowns"][1]}', font=F(22), fill=INK)
  if t >= 74.5:
    k = min(1, (t - 74.5) / 0.4); dr.rounded_rectangle(box(600, 830, 372, 150), P(18), fill=(255, 99, 99, int(46 * k)), outline=RED + (int(255 * k),), width=P(2))
    for j, s in enumerate(("From 74 s the sim's Hog lands", "more hits on the left tower than", "the real one did. The opponent's", "side is illustration only from here.")): dr.text((P(616), P(846 + j * 30)), s, font=F(17.5, j == 0), fill=INK + (int(255 * k),))
  return im.resize((WV, HV), Image.LANCZOS)
out = sys.argv[1]; n = int(float(sys.argv[2]) * FPS); f0 = int(float(sys.argv[3]) * FPS) if len(sys.argv) > 3 else 0; keep = {int(x) for x in sys.argv[4].split(",")} if len(sys.argv) > 4 else set()
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WV}x{HV}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
for fi in range(f0, f0 + n):
  im = frame(fi); ff.stdin.write(im.tobytes())
  if fi in keep: im.save(f"S{fi:05d}.png")
ff.stdin.close(); ff.wait(); print("done", n)
