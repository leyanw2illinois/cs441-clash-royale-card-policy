"""align_proof (2026-12-12): show that model_overlay_fusion_00YYYJLGPQRC.mp4 shows the same phone frame as
demo_clips/model_overlay_xi_r1_20261210.mp4 at the same output frame index. Compares the regions neither renderer draws on
(the game clock strip y 0..150 and the hand / elixir strip y 1290..1560 of the 720 x 1560 phone picture) at offsets -3..+3
frames and writes side-by-side crops. Read only on the demo_clips video."""
import subprocess, sys, numpy as np
from PIL import Image
OLD = "/Volumes/TOSHIBA EXT/CR/demo_clips/model_overlay_xi_r1_20261210.mp4"; NEW = "model_overlay_fusion_00YYYJLGPQRC.mp4"
def frames(path, a, b, h):
    p = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-vf", f"select=between(n\\,{a}\\,{b})", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(p, np.uint8).reshape(-1, h, 720, 3)
REG = [(0, 150), (1290, 1560)]
out = []
for fi in [int(x) for x in sys.argv[1].split(",")]:
    o = frames(OLD, fi, fi, 1672)[0].astype(np.float32); nw = frames(NEW, fi - 3, fi + 3, 1760).astype(np.float32)
    errs = [float(np.mean([np.abs(nw[k][a:b] - o[a:b]).mean() for a, b in REG])) for k in range(len(nw))]
    best = int(np.argmin(errs)) - 3
    out.append("frame %5d  mean abs diff at offsets -3..+3: %s  -> best offset %+d" % (fi, " ".join("%.2f" % e for e in errs), best))
    im = Image.new("RGB", (1440, 1560)); im.paste(Image.fromarray(o[:1560].astype(np.uint8)), (0, 0)); im.paste(Image.fromarray(nw[3][:1560].astype(np.uint8)), (720, 0))
    im.resize((720, 780)).save("align/side_by_side_%05d.png" % fi)
print("\n".join(out)); open("align/align_proof.txt", "w").write("\n".join(out) + "\n")
