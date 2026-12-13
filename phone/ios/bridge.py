"""File-based command bridge: lets a remote helper operate the iPhone through
WDA by dropping JSON files into <dir>/cmd/. Results (JSON + screenshots) go to
<dir>/out/. Only the operations below are accepted; only Clash Royale can be
launched. Every command is printed in this terminal. Ctrl+C to stop.

Command file example (cmd/0001.json):
  {"op": "tap", "rx": 0.5, "ry": 0.9, "shot_after": 1.0}
Ops:
  screenshot                        -> out/<id>.png
  tap        rx ry [shot_after]     relative coords, optional screenshot N s later
  drag       rx0 ry0 rx1 ry1 [duration] [shot_after]
  launch | activate                 Clash Royale only
  home
  active_app
  tap_bench  rx ry n                time n taps at one point
  stream     seconds                MJPEG fps test, saves last frame
  stop
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from katacr.policy.env import ios_io  # noqa: E402

ALLOWED = {'screenshot', 'tap', 'drag', 'launch', 'activate', 'home', 'active_app', 'tap_bench', 'stream', 'stop'}


def run(c: ios_io.WDAClient, cmd: dict, out: Path, cid: str) -> dict:
  op = cmd.get('op')
  if op not in ALLOWED:
    raise ValueError(f'op not allowed: {op}')
  w, h = c.size_points()
  r = {'op': op}

  def shot(name=cid):
    img = c.screenshot(); cv2.imwrite(str(out / f'{name}.png'), img); r['png'] = f'{name}.png'

  def pt(rx, ry):
    return min(max(float(rx), 0), 1) * (w - 1), min(max(float(ry), 0), 1) * (h - 1)

  if op == 'screenshot':
    shot()
  elif op == 'tap':
    x, y = pt(cmd['rx'], cmd['ry'])
    t = time.time(); c.tap(x, y); r['tap_ms'] = round((time.time() - t) * 1e3); r['xy_points'] = [round(x, 1), round(y, 1)]
    if cmd.get('shot_after') is not None:
      time.sleep(float(cmd['shot_after'])); shot()
  elif op == 'drag':
    x0, y0 = pt(cmd['rx0'], cmd['ry0']); x1, y1 = pt(cmd['rx1'], cmd['ry1'])
    c.drag(x0, y0, x1, y1, float(cmd.get('duration', 0.1)))
    if cmd.get('shot_after') is not None:
      time.sleep(float(cmd['shot_after'])); shot()
  elif op in ('launch', 'activate'):
    t = time.time()
    (c.launch if op == 'launch' else c.activate)(ios_io.CLASH_ROYALE)
    r['s'] = round(time.time() - t, 1)
  elif op == 'home':
    c.home()
  elif op == 'active_app':
    r['app'] = c.active_app()
  elif op == 'tap_bench':
    x, y = pt(cmd['rx'], cmd['ry']); n = int(min(cmd.get('n', 10), 30)); ts = []
    for _ in range(n):
      t = time.time(); c.tap(x, y); ts.append((time.time() - t) * 1e3)
    ts.sort(); r['tap_ms_p50'] = round(ts[len(ts) // 2]); r['tap_ms_max'] = round(ts[-1])
  elif op == 'stream':
    src = ios_io.WDAMjpegSource(client=c); n = 0; t0 = time.time(); f = None
    while time.time() - t0 < float(cmd.get('seconds', 5)):
      ok, img = src.read()
      if not ok: break
      n += 1; f = img
    src.release(); r['fps'] = round(n / (time.time() - t0), 1)
    if f is not None:
      r['shape'] = list(f.shape); cv2.imwrite(str(out / f'{cid}.png'), f); r['png'] = f'{cid}.png'
  return r


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--dir', required=True)
  a = ap.parse_args()
  root = Path(a.dir).expanduser(); cmd_dir, out = root / 'cmd', root / 'out'
  cmd_dir.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
  deadline, last_error = time.time() + 20, None
  while True:
    try:
      c = ios_io.WDAClient(); c.status(); c.session(); break
    except Exception as e:  # WDA briefly resets its listener between sessions
      last_error = e
      if time.time() >= deadline:
        raise RuntimeError(f'WDA session unavailable after 20s: {last_error}') from e
      print(f'[bridge] waiting for WDA session: {e}')
      time.sleep(1)
  (root / 'READY').write_text(json.dumps({'t': time.time(), 'points': c.size_points()}))
  print(f'[bridge] ready, watching {cmd_dir}')
  while True:
    for f in sorted(cmd_dir.glob('*.json')):
      cid = f.stem
      try:
        cmd = json.loads(f.read_text())
      except Exception:  # noqa: BLE001  partially written, retry next loop
        continue
      f.unlink()
      print(f'[bridge] {cid}: {cmd}')
      try:
        res = run(c, cmd, out, cid); res['ok'] = True
      except Exception as e:  # noqa: BLE001
        res = {'ok': False, 'error': str(e), 'trace': traceback.format_exc()[-800:]}
        if 'session' in str(e).lower():
          try: c.session()
          except Exception: pass  # noqa: BLE001
      res['t'] = time.time()
      (out / f'{cid}.json').write_text(json.dumps(res, ensure_ascii=False))
      print(f'[bridge] {cid} -> {res.get("ok")} {res.get("error", "")}')
      if cmd.get('op') == 'stop':
        return
    (root / 'HEARTBEAT').write_text(str(time.time()))
    time.sleep(0.1)


if __name__ == '__main__':
  main()
