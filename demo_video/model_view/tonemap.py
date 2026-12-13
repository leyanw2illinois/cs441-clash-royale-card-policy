import subprocess, sys, numpy as np, cv2
src, ss, dur, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
W, H = int(sys.argv[5]), int(sys.argv[6])
p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-ss", ss, "-t", dur, "-i", src, "-vf", f"scale={W}:{H}:in_color_matrix=bt2020:in_range=tv,fps=30",
                      "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"], stdout=subprocess.PIPE)
m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
M = np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]], np.float32)
vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H)); n = 0
while True:
  b = p.stdout.read(W * H * 6)
  if len(b) < W * H * 6: break
  x = np.frombuffer(b, np.uint16).reshape(H, W, 3).astype(np.float32) / 65535.0
  xp = np.power(x, 1 / m2); lin = np.power(np.maximum(xp - c1, 0) / (c2 - c3 * xp), 1 / m1) * (10000 / 203)
  rgb = np.clip(lin @ M.T, 0, 1) ** (1 / 2.2)
  vw.write((rgb[..., ::-1] * 255).astype(np.uint8)); n += 1
vw.release(); print("frames", n)
