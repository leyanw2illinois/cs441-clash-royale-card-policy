import os
import sys
import time
import threading
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tests'))
from fake_wda import FakeWDA, W_PT, H_PT  # noqa: E402
from katacr.policy.env import ios_io, phone_io  # noqa: E402


class TestWDA(unittest.TestCase):
  def setUp(self):
    self.env_keys = (
      'KATACR_ALLOW_FILE_LIVE_CONTROL', 'KATACR_CONTROL', 'KATACR_ENABLE_LIVE_TAPS',
      'KATACR_TAP_MODE', 'KATACR_VIDEO', 'KATACR_WDA_MJPEG', 'KATACR_WDA_URL',
    )
    self.saved_env = {k: os.environ.get(k) for k in self.env_keys}
    for k in self.env_keys:
      os.environ.pop(k, None)
    self.f = FakeWDA()
    os.environ['KATACR_WDA_URL'] = self.f.api_url
    os.environ['KATACR_WDA_MJPEG'] = self.f.mjpeg_url
    phone_io._controller = None

  def tearDown(self):
    self.f.stop()
    phone_io._controller = None
    for k, value in self.saved_env.items():
      if value is None:
        os.environ.pop(k, None)
      else:
        os.environ[k] = value

  def test_session_applies_game_settings_and_launches(self):
    c = ios_io.WDAClient()
    c.session(ios_io.CLASH_ROYALE)
    self.assertEqual(self.f.settings['waitForIdleTimeout'], 0)
    self.assertEqual(self.f.calls[0][2]['capabilities']['alwaysMatch']['bundleId'], 'com.supercell.scroll')
    c.launch()
    self.assertIn(('POST', '/session/S1/wda/apps/launch', {'bundleId': 'com.supercell.scroll'}), self.f.calls)

  def test_tap_rel_in_points(self):
    os.environ.update(KATACR_CONTROL='wda', KATACR_ENABLE_LIVE_TAPS='YES')
    ctrl = ios_io.WDAController()
    self.assertEqual(ctrl.size, (1179, 2556))
    ctrl.tap_rel(0.5, 0.5)
    ctrl.tap_rel(1.5, -1)  # clamped
    taps = [b for m, p, b in self.f.calls if p.endswith('/wda/tap')]
    self.assertEqual(taps[0], {'x': 0.5 * (W_PT - 1), 'y': 0.5 * (H_PT - 1)})
    self.assertEqual(taps[1], {'x': W_PT - 1.0, 'y': 0.0})

  def test_screenshot(self):
    img = ios_io.WDAClient().screenshot()
    self.assertEqual(img.shape, (H_PT * 3, W_PT * 3, 3))

  def test_mjpeg_source_latest_frames(self):
    os.environ['KATACR_VIDEO'] = 'wda'
    src = phone_io.open_video_source()
    self.assertIsInstance(src, ios_io.WDAMjpegSource)
    self.assertEqual(self.f.settings['mjpegServerFramerate'], 30)
    self.assertEqual(self.f.settings['mjpegScalingFactor'], 50)
    ids = []
    while True:
      ok, img = src.read()
      if not ok: break
      self.assertEqual(img.shape, (1278, 590, 3))
      ids.append(src.last_id); time.sleep(0.08)  # slow consumer
    src.release()
    self.assertGreater(len(ids), 5)
    self.assertEqual(ids, sorted(set(ids)))
    self.assertGreaterEqual(ids[-1], 59)

  def test_mjpeg_timeout_never_replays_stale_frame(self):
    src = object.__new__(ios_io.WDAMjpegSource)
    src.cond = threading.Condition()
    src.frame = np.zeros((2, 2, 3), np.uint8)
    src.frame_id = src.last_id = 7
    src.frame_monotonic = time.monotonic() - 0.02
    src.read_timeout = 0.01
    src.alive = True
    ok, img = src.read()
    self.assertFalse(ok)
    self.assertIsNone(img)
    self.assertGreaterEqual(src.frame_age(), 0.02)

  def test_katacr_tap_screen_via_wda(self):
    os.environ.update(KATACR_CONTROL='wda', KATACR_ENABLE_LIVE_TAPS='YES')
    ctrl = phone_io.get_controller()
    self.assertIsInstance(ctrl, ios_io.WDAController)
    ctrl.tap_rel(534 / 1080, 1940 / 2400)
    tap = [b for m, p, b in self.f.calls if p.endswith('/wda/tap')][-1]
    self.assertAlmostEqual(tap['x'], 534 / 1080 * (W_PT - 1), places=6)

  def test_wda_tap_requires_explicit_enable(self):
    os.environ['KATACR_CONTROL'] = 'wda'
    ctrl = ios_io.WDAController()
    with self.assertRaisesRegex(PermissionError, 'KATACR_ENABLE_LIVE_TAPS=YES'):
      ctrl.tap_rel(0.5, 0.5)
    self.assertFalse(any(p.endswith('/wda/tap') for _, p, _ in self.f.calls))

  def test_wda_client_direct_tap_is_also_guarded(self):
    os.environ['KATACR_CONTROL'] = 'wda'
    with self.assertRaises(PermissionError):
      ios_io.WDAClient().tap(10, 20)
    self.assertFalse(any(p.endswith('/wda/tap') for _, p, _ in self.f.calls))

  def test_wda_file_control_needs_second_opt_in(self):
    os.environ.update(KATACR_VIDEO='file:/tmp/replay.mp4', KATACR_CONTROL='wda',
                      KATACR_ENABLE_LIVE_TAPS='YES')
    ctrl = ios_io.WDAController()
    with self.assertRaisesRegex(PermissionError, 'KATACR_ALLOW_FILE_LIVE_CONTROL=YES'):
      ctrl.tap_rel(0.5, 0.5)
    self.assertFalse(any(p.endswith('/wda/tap') for _, p, _ in self.f.calls))
    os.environ['KATACR_ALLOW_FILE_LIVE_CONTROL'] = 'YES'
    ctrl.tap_rel(0.5, 0.5)
    self.assertTrue(any(p.endswith('/wda/tap') for _, p, _ in self.f.calls))


if __name__ == '__main__':
  unittest.main(verbosity=2)
