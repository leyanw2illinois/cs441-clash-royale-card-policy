import importlib.util
import json
import os
import shlex
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from katacr.policy.env import phone_io  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix='phoneio_'))
W, H = 576, 1280  # what scrcpy max_size=1280 gives for a 1080x2400 phone
HAS_AV = importlib.util.find_spec('av') is not None


def make_video():
  mp4, h264 = TMP / 'clip.mp4', TMP / 'clip.h264'
  if not mp4.exists():
    vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*'mp4v'), 30, (W, H))
    for i in range(90):
      img = np.zeros((H, W, 3), np.uint8)
      cv2.putText(img, str(i), (100, 600), cv2.FONT_HERSHEY_SIMPLEX, 6, (255, 255, 255), 12)
      img[:, :, 1] = i * 2
      vw.write(img)
    vw.release()
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', str(mp4), '-c:v', 'libx264', '-preset', 'ultrafast',
                    '-tune', 'zerolatency', '-bf', '0', '-f', 'h264', str(h264)], check=True)
  return mp4, h264


def install_fake_adb():
  fake = TMP / 'adb'
  python = shlex.quote(sys.executable)
  script = shlex.quote(str(ROOT / 'tests/fake_adb.py'))
  fake.write_text(f'#!/bin/sh\nexec {python} {script} "$@"\n')
  fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
  log = TMP / f'adb_{time.time_ns()}.log'
  os.environ.update(KATACR_ADB=str(fake), FAKE_ADB_LOG=str(log))
  os.environ.pop('ANDROID_SERIAL', None)
  return log


def read_log(log):
  return [json.loads(l) for l in Path(log).read_text().splitlines()] if Path(log).exists() else []


class TestFileSource(unittest.TestCase):
  def test_all_frames(self):
    mp4, _ = make_video()
    src = phone_io.FileSource(mp4)
    n = 0
    while True:
      ok, img = src.read()
      if not ok: break
      n += 1
      self.assertEqual(img.shape, (H, W, 3))
    self.assertEqual(n, 90)

  def test_realtime_skips_when_slow(self):
    mp4, _ = make_video()
    src = phone_io.FileSource(mp4, realtime=True)
    t = time.time(); n = 0
    while True:
      ok, _ = src.read()
      if not ok: break
      n += 1; time.sleep(0.1)  # model slower than 30 fps
    self.assertLess(n, 45)  # frames skipped, not queued
    self.assertAlmostEqual(time.time() - t, 3.0, delta=0.6)  # stays on wall clock


class TestH264Socket(unittest.TestCase):
  @unittest.skipUnless(HAS_AV, 'PyAV is not installed in this test environment')
  def test_decode_latest_frame(self):
    _, h264 = make_video()
    data = h264.read_bytes()
    srv = socket.socket(); srv.bind(('127.0.0.1', 0)); srv.listen(1)
    port = srv.getsockname()[1]

    def serve():
      c, _ = srv.accept()
      for i in range(0, len(data), 2048):
        c.sendall(data[i:i + 2048]); time.sleep(0.001)
      time.sleep(0.5); c.close(); srv.close()
    threading.Thread(target=serve, daemon=True).start()
    src = phone_io.H264SocketSource('127.0.0.1', port)
    ids = []
    while True:
      ok, img = src.read()
      if not ok: break
      self.assertEqual(img.shape, (H, W, 3))
      ids.append(src.last_id)
      time.sleep(0.05)  # slow consumer -> must jump to newest frames
    src.release()
    self.assertGreater(len(ids), 3)
    self.assertEqual(ids, sorted(set(ids)))
    self.assertEqual(ids[-1], 90)  # newest frame reached, never an old one repeated


class TestScrcpyAndControl(unittest.TestCase):
  def setUp(self):
    keys = (
      'ANDROID_SERIAL', 'FAKE_ADB_LOG', 'FAKE_H264', 'FAKE_OVERRIDE',
      'KATACR_ADB', 'KATACR_ALLOW_FILE_LIVE_CONTROL', 'KATACR_CONTROL',
      'KATACR_DRY_SIZE', 'KATACR_ENABLE_LIVE_TAPS', 'KATACR_SCRCPY_SERVER',
      'KATACR_SCRCPY_VERSION', 'KATACR_TAP_MODE', 'KATACR_VIDEO',
    )
    saved = {k: os.environ.get(k) for k in keys}
    for k in keys:
      os.environ.pop(k, None)

    def restore_env():
      ctrl, phone_io._controller = phone_io._controller, None
      if ctrl is not None:
        ctrl.close()
      for k, value in saved.items():
        if value is None:
          os.environ.pop(k, None)
        else:
          os.environ[k] = value

    self.addCleanup(restore_env)
    self.log = install_fake_adb()
    phone_io._controller = None

  def test_default_control_is_noop(self):
    c = phone_io.get_controller()
    self.assertIsInstance(c, phone_io.NoopController)
    self.assertEqual(c.tap_rel(0.5, 0.25), (540, 600))
    self.assertEqual(read_log(self.log), [])

  def test_unknown_control_is_rejected(self):
    os.environ['KATACR_CONTROL'] = 'wdaa'
    with self.assertRaisesRegex(ValueError, 'Unknown KATACR_CONTROL'):
      phone_io.get_controller()

  def test_live_adb_requires_explicit_enable(self):
    os.environ['KATACR_CONTROL'] = 'adb'
    c = phone_io.ADBController(mode='spawn', size=(1080, 2400))
    with self.assertRaisesRegex(PermissionError, 'KATACR_ENABLE_LIVE_TAPS=YES'):
      c.tap_rel(0.5, 0.5)
    self.assertEqual(read_log(self.log), [])

  def test_live_enable_does_not_override_none_backend(self):
    os.environ['KATACR_ENABLE_LIVE_TAPS'] = 'YES'
    c = phone_io.ADBController(mode='spawn', size=(1080, 2400))
    with self.assertRaisesRegex(PermissionError, 'KATACR_CONTROL=adb'):
      c.tap_rel(0.5, 0.5)
    self.assertEqual(read_log(self.log), [])

  def test_dry_overrides_live_backend(self):
    os.environ.update(KATACR_CONTROL='wda', KATACR_TAP_MODE='dry', KATACR_ENABLE_LIVE_TAPS='YES')
    c = phone_io.get_controller()
    self.assertIsInstance(c, phone_io.NoopController)
    c.tap_rel(0.5, 0.5)
    self.assertEqual(read_log(self.log), [])

  def test_file_source_live_control_needs_second_opt_in(self):
    os.environ.update(KATACR_VIDEO='file-realtime:/tmp/replay.mp4', KATACR_CONTROL='adb',
                      KATACR_ENABLE_LIVE_TAPS='YES')
    c = phone_io.ADBController(mode='spawn', size=(1080, 2400))
    with self.assertRaisesRegex(PermissionError, 'KATACR_ALLOW_FILE_LIVE_CONTROL=YES'):
      c.tap_rel(0.5, 0.5)
    self.assertEqual(read_log(self.log), [])
    os.environ['KATACR_ALLOW_FILE_LIVE_CONTROL'] = 'YES'
    c.tap_rel(0.5, 0.5)
    self.assertIn(['shell', 'input', 'tap', '540', '1200'], [e['argv'] for e in read_log(self.log)])

  def test_unknown_adb_tap_mode_is_rejected(self):
    with self.assertRaisesRegex(ValueError, 'Unknown KATACR_TAP_MODE'):
      phone_io.ADBController(mode='drt')

  @unittest.skipUnless(HAS_AV, 'PyAV is not installed in this test environment')
  def test_scrcpy_raw_source_end_to_end(self):
    _, h264 = make_video()
    server = TMP / 'scrcpy-server'; server.write_bytes(b'jar')
    os.environ.update(FAKE_H264=str(h264), KATACR_SCRCPY_SERVER=str(server), KATACR_SCRCPY_VERSION='3.1',
                      KATACR_VIDEO='scrcpy')
    src = phone_io.open_video_source()
    self.assertIsInstance(src, phone_io.ScrcpyRawSource)
    ok, img = src.read()
    self.assertTrue(ok); self.assertEqual(img.shape, (H, W, 3))
    src.release()
    calls = [e['argv'] for e in read_log(self.log) if 'argv' in e]
    start = next(c for c in calls if 'app_process' in c)
    for opt in ['3.1', 'tunnel_forward=true', 'raw_stream=true', 'audio=false', 'control=false', 'max_size=1280']:
      self.assertIn(opt, start)
    self.assertTrue(any(c[:2] == ['forward', '--remove'] for c in calls))

  def test_old_scrcpy_rejected(self):
    server = TMP / 'scrcpy-server'; server.write_bytes(b'jar')
    os.environ.update(KATACR_SCRCPY_SERVER=str(server), KATACR_SCRCPY_VERSION='1.25')
    with self.assertRaises(RuntimeError):
      phone_io.ScrcpyRawSource()

  def test_tap_mapping_shell_mode(self):
    os.environ.update(KATACR_CONTROL='adb', KATACR_ENABLE_LIVE_TAPS='YES')
    c = phone_io.ADBController(mode='shell')
    self.assertEqual(c.size, (1080, 2400))
    self.assertEqual(c.tap_rel(0.5, 0.5), (540, 1200))
    self.assertEqual(c.tap_rel(1.2, -0.1), (1079, 0))  # clamped
    c.close()
    lines = [e['shell_line'] for e in read_log(self.log) if 'shell_line' in e]
    self.assertEqual(lines, ['input tap 540 1200', 'input tap 1079 0'])

  def test_override_size_used(self):
    os.environ['FAKE_OVERRIDE'] = '720x1600'
    try:
      self.assertEqual(phone_io.device_size(), (720, 1600))
    finally:
      del os.environ['FAKE_OVERRIDE']

  def test_spawn_mode(self):
    os.environ.update(KATACR_CONTROL='adb', KATACR_ENABLE_LIVE_TAPS='YES')
    c = phone_io.ADBController(mode='spawn')
    c.tap_rel(0.25, 0.75)
    calls = [e['argv'] for e in read_log(self.log)]
    self.assertIn(['shell', 'input', 'tap', '270', '1800'], calls)

  def test_dry_mode(self):
    c = phone_io.ADBController(mode='dry')
    self.assertEqual(c.tap_rel(0.5, 0.25), (540, 600))
    self.assertEqual(read_log(self.log), [])  # adb never called

  def test_ratio(self):
    self.assertEqual(phone_io.ratio_name(1080, 2400), '2.22')
    self.assertEqual(phone_io.ratio_name(576, 1280), '2.22')
    self.assertIsNone(phone_io.ratio_name(1080, 1920))

  def test_specs(self):
    mp4, _ = make_video()
    os.environ['KATACR_VIDEO'] = f'file-realtime:{mp4}'
    self.assertTrue(phone_io.open_video_source().realtime)
    os.environ['KATACR_VIDEO'] = 'nope:1'
    with self.assertRaises(ValueError):
      phone_io.open_video_source()
    del os.environ['KATACR_VIDEO']
    fake_cap = mock.Mock()
    with mock.patch.object(phone_io.cv2, 'VideoCapture', return_value=fake_cap) as video_capture:
      self.assertIsInstance(phone_io.open_video_source(7), phone_io.V4L2Source)
      video_capture.assert_called_once_with(7)


if __name__ == '__main__':
  unittest.main(verbosity=2)
