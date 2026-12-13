"""Automatic iPhone check: WDA status, launch Clash Royale, screenshot, 10 s
MJPEG stream (fps / resolution / KataCR ratio). Does not tap inside the game."""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from katacr.policy.env import ios_io, phone_io  # noqa: E402


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--out', default='test_out')
  ap.add_argument('--seconds', type=float, default=10)
  ap.add_argument('--launch-wait', type=float, default=15)
  a = ap.parse_args()
  out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
  res = {}
  c = ios_io.WDAClient()
  st = c.status()
  res['wda_ready'] = st.get('ready')
  res['ios'] = (st.get('os') or {}).get('version')
  res['device'] = (st.get('device'))
  t = time.time(); c.session(ios_io.CLASH_ROYALE); res['launch_s'] = round(time.time() - t, 1)
  time.sleep(a.launch_wait)
  res['active_app'] = c.active_app().get('bundleId')
  res['screen_points'] = list(c.size_points())
  res['screen_pixels'] = list(c.size_pixels())
  res['screen_ratio'] = round(res['screen_pixels'][1] / res['screen_pixels'][0], 4)
  res['katacr_ratio_supported'] = phone_io.ratio_name(*res['screen_pixels'])
  t = time.time(); img = c.screenshot(); res['screenshot_ms'] = round((time.time() - t) * 1e3)
  cv2.imwrite(str(out / '1_clash_royale.png'), img)

  src = ios_io.WDAMjpegSource(client=c)
  n, gaps, last, shape, snap = 0, [], None, None, None
  t0 = time.time()
  while time.time() - t0 < a.seconds:
    ok, f = src.read()
    if not ok: break
    now = time.time()
    if last: gaps.append(now - last)
    last = now; n += 1; shape = f.shape; snap = f
  el = time.time() - t0; src.release()
  res['stream_frames'] = n
  res['stream_fps'] = round(n / el, 1)
  res['stream_shape_hwc'] = list(shape) if shape else None
  if snap is not None:
    cv2.imwrite(str(out / '2_stream_frame.png'), snap)
    res['stream_ratio_supported'] = phone_io.ratio_name(shape[1], shape[0])
  if gaps:
    res['stream_gap_ms_p50_p95'] = [round(float(np.percentile(gaps, q)) * 1e3, 1) for q in (50, 95)]
  try:
    c.delete_session()
  except Exception as e:  # keep the measurements, but report cleanup trouble
    res['session_cleanup_error'] = str(e)
  print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
  main()
