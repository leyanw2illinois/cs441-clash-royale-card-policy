"""Phone link self-test (run inside WSL after `adb devices` shows the phone).

    python phone_check.py                       # adb + screen size + 10 s scrcpy stream test
    python phone_check.py --source file:game.mp4 --seconds 5
    python phone_check.py --tap 0.5 0.5         # also tap the screen centre once
    python phone_check.py --tap-bench 20        # time 20 taps at --bench-xy (default status bar centre)

Writes phone_check_snapshot.png and prints a JSON summary.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from katacr.policy.env import phone_io  # noqa: E402


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--source', default=None, help='KATACR_VIDEO spec (default: env or scrcpy)')
  ap.add_argument('--seconds', type=float, default=10)
  ap.add_argument('--work-ms', type=float, default=0, help='simulated per-frame model time')
  ap.add_argument('--tap', type=float, nargs=2, metavar=('RX', 'RY'))
  ap.add_argument('--tap-bench', type=int, default=0)
  ap.add_argument('--bench-xy', type=float, nargs=2, default=(0.5, 0.01), help='relative point used by --tap-bench (default: status bar centre)')
  ap.add_argument('--no-adb', action='store_true')
  ap.add_argument('--out', default='phone_check_snapshot.png')
  a = ap.parse_args()
  res = {}

  if not a.no_adb:
    res['adb_devices'] = phone_io.list_devices()
    ok = [s for s, st in res['adb_devices'] if st == 'device']
    if not ok:
      print(json.dumps(res, indent=1)); sys.exit("No adb device in 'device' state (unauthorized? accept the RSA prompt on the phone)")
    w, h = phone_io.device_size()
    res['phone_size'] = [w, h]
    res['phone_ratio'] = round(h / w, 4)
    res['katacr_ratio_supported'] = phone_io.ratio_name(w, h)

  spec = a.source or os.environ.get('KATACR_VIDEO') or 'scrcpy'
  os.environ['KATACR_VIDEO'] = spec
  t0 = time.time()
  src = phone_io.open_video_source()
  res['source'] = spec
  res['open_s'] = round(time.time() - t0, 2)
  n, shape, last, gaps = 0, None, None, []
  t_start = time.time()
  while time.time() - t_start < a.seconds:
    ok, img = src.read()
    if not ok:
      break
    now = time.time()
    if last is not None: gaps.append(now - last)
    last = now
    n += 1; shape = img.shape; snap = img
    if a.work_ms: time.sleep(a.work_ms / 1000)
  el = time.time() - t_start
  src.release()
  res['frames'] = n
  res['fps'] = round(n / el, 1) if el else 0
  res['frame_shape_hwc'] = list(shape) if shape else None
  if shape:
    res['stream_ratio'] = round(shape[0] / shape[1], 4)
    res['stream_ratio_supported'] = phone_io.ratio_name(shape[1], shape[0])
    cv2.imwrite(a.out, snap)
    res['snapshot'] = a.out
  if gaps:
    res['read_gap_ms_p50_p95'] = [round(float(np.percentile(gaps, q)) * 1e3, 1) for q in (50, 95)]

  if a.tap and not a.no_adb:
    ctrl = phone_io.ADBController()
    res['tap_px'] = ctrl.tap_rel(*a.tap)
    time.sleep(0.5); ctrl.close()
  if a.tap_bench and not a.no_adb:
    ctrl = phone_io.ADBController()
    # wait for each tap to finish so the timing is real: use spawn timing as reference too
    t = time.time()
    for _ in range(a.tap_bench):
      ctrl.tap_rel(*a.bench_xy)
    ctrl.close()  # exit waits until queued taps ran
    res['tap_shell_ms_each'] = round((time.time() - t) / a.tap_bench * 1e3, 1)
    sp = phone_io.ADBController(mode='spawn')
    t = time.time()
    for _ in range(min(a.tap_bench, 10)):
      sp.tap_rel(*a.bench_xy)
    res['tap_spawn_ms_each'] = round((time.time() - t) / min(a.tap_bench, 10) * 1e3, 1)
  print(json.dumps(res, indent=1))


if __name__ == '__main__':
  main()
