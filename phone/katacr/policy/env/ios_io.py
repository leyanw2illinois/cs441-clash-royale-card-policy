"""
iPhone backend for KataCR via WebDriverAgent (WDA, Appium's XCUITest server).

WDA runs on the iPhone and exposes:
  * HTTP API (default port 8100): taps, drags, launching apps, screenshots
  * MJPEG screen stream (default port 9100)
Over USB the ports are forwarded with ``pymobiledevice3 usbmux forward``; over
Wi-Fi use the phone's IP directly (works from Windows/WSL too).

Same interfaces as phone_io: ``WDAMjpegSource`` behaves like cv2.VideoCapture,
``WDAController.tap_rel`` maps relative coordinates to the screen in *points*
(what WDA expects), so the stream's pixel size never matters.

Environment:
  KATACR_WDA_URL     http://127.0.0.1:8100
  KATACR_WDA_MJPEG   http://127.0.0.1:9100
  KATACR_WDA_FPS     MJPEG fps (default 30, WDA max 60)
  KATACR_WDA_SCALE   MJPEG scaling percent (default 50 -> ~590x1278 on a
                     1179x2556 iPhone, close to KataCR's 592x1280)
"""
from __future__ import annotations

import os
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import requests

CLASH_ROYALE = 'com.supercell.scroll'

# A game never becomes "idle", so XCTest's default wait-for-idle would delay
# every tap by seconds. These settings turn that off.
GAME_SETTINGS = {
  'waitForIdleTimeout': 0,
  'animationCoolOffTimeout': 0,
  'snapshotMaxDepth': 1,
}


def _require_live_taps():
  # Lazy import avoids a module-import cycle: phone_io imports this backend only
  # when the caller explicitly selects WDA.
  from katacr.policy.env.phone_io import require_live_taps
  require_live_taps('wda')


class WDAError(RuntimeError):
  pass


class WDAClient:
  def __init__(self, url: Optional[str] = None, timeout: float = 30):
    self.url = (url or os.environ.get('KATACR_WDA_URL', 'http://127.0.0.1:8100')).rstrip('/')
    self.timeout = timeout
    self.http = requests.Session()
    self.sid: Optional[str] = None
    self._screen = None

  # --- low level -----------------------------------------------------------
  def _req(self, method, path, json=None, timeout=None):
    r = self.http.request(method, self.url + path, json=json, timeout=timeout or self.timeout)
    try:
      body = r.json()
    except ValueError:
      raise WDAError(f"{method} {path}: HTTP {r.status_code} {r.text[:200]}")
    val = body.get('value')
    if r.status_code >= 400 or (isinstance(val, dict) and 'error' in val):
      msg = val.get('message') if isinstance(val, dict) else val
      raise WDAError(f"{method} {path}: {msg}")
    return val

  def status(self):
    return self._req('GET', '/status', timeout=5)

  def session(self, bundle_id: Optional[str] = None) -> str:
    """Create a session (launching ``bundle_id`` if given) and apply game settings."""
    caps = {'capabilities': {'alwaysMatch': ({'bundleId': bundle_id} if bundle_id else {})}}
    r = self.http.post(self.url + '/session', json=caps, timeout=120).json()
    self.sid = r.get('sessionId') or (r.get('value') or {}).get('sessionId')
    if not self.sid:
      raise WDAError(f"session failed: {r}")
    self.settings(GAME_SETTINGS)
    return self.sid

  def _s(self, path):
    if self.sid is None:
      self.session()
    return f'/session/{self.sid}{path}'

  def settings(self, values: dict):
    return self._req('POST', self._s('/appium/settings'), {'settings': values})

  def delete_session(self):
    """End the current WebDriver session while leaving WDA itself running."""
    if self.sid is None:
      return None
    sid, self.sid = self.sid, None
    return self._req('DELETE', f'/session/{sid}')

  # --- device info -----------------------------------------------------------
  def screen(self) -> dict:
    """{'screenSize': {width,height} in points, 'scale': px per point, ...}"""
    if self._screen is None:
      self._screen = self._req('GET', '/wda/screen')
    return self._screen

  def size_points(self) -> Tuple[float, float]:
    s = self.screen()['screenSize']
    return float(s['width']), float(s['height'])

  def size_pixels(self) -> Tuple[int, int]:
    w, h = self.size_points(); sc = float(self.screen().get('scale', 1))
    return int(round(w * sc)), int(round(h * sc))

  def active_app(self) -> dict:
    return self._req('GET', '/wda/activeAppInfo')

  # --- apps ------------------------------------------------------------------
  def launch(self, bundle_id: str = CLASH_ROYALE):
    return self._req('POST', self._s('/wda/apps/launch'), {'bundleId': bundle_id}, timeout=120)

  def activate(self, bundle_id: str = CLASH_ROYALE):
    return self._req('POST', self._s('/wda/apps/activate'), {'bundleId': bundle_id}, timeout=60)

  def home(self):
    return self._req('POST', '/wda/homescreen')

  # --- input (points) --------------------------------------------------------
  def tap(self, x: float, y: float):
    _require_live_taps()
    return self._req('POST', self._s('/wda/tap'), {'x': float(x), 'y': float(y)})

  def drag(self, x0, y0, x1, y1, duration=0.1):
    _require_live_taps()
    return self._req('POST', self._s('/wda/dragfromtoforduration'),
                     {'fromX': x0, 'fromY': y0, 'toX': x1, 'toY': y1, 'duration': duration})

  # --- screen ----------------------------------------------------------------
  def screenshot(self) -> np.ndarray:
    import base64
    b64 = self._req('GET', '/screenshot', timeout=30)
    img = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
      raise WDAError('screenshot decode failed')
    return img


class WDAMjpegSource:
  """cv2.VideoCapture-like reader of WDA's MJPEG stream, newest frame only."""
  def __init__(self, url: Optional[str] = None, client: Optional[WDAClient] = None,
               fps: Optional[int] = None, scale: Optional[int] = None, read_timeout: float = 2.0):
    self.url = url or os.environ.get('KATACR_WDA_MJPEG', 'http://127.0.0.1:9100')
    fps = fps or int(os.environ.get('KATACR_WDA_FPS', 30))
    scale = scale or int(os.environ.get('KATACR_WDA_SCALE', 50))
    try:
      c = client or WDAClient()
      c.settings({'mjpegServerFramerate': fps, 'mjpegScalingFactor': scale, 'mjpegServerScreenshotQuality': 60})
    except Exception as e:  # noqa: BLE001  stream still works with WDA defaults
      print(f"[WDAMjpegSource] could not apply MJPEG settings: {e}")
    self.read_timeout = read_timeout
    self.cond = threading.Condition()
    self.frame, self.frame_id, self.last_id = None, 0, 0
    self.frame_monotonic = None
    self.error = None
    self.alive = True
    self.resp = requests.get(self.url, stream=True, timeout=(5, 10))
    self.resp.raise_for_status()
    self.thread = threading.Thread(target=self._run, daemon=True)
    self.thread.start()

  def _run(self):
    buf = b''
    try:
      for chunk in self.resp.iter_content(chunk_size=1 << 15):
        if not self.alive: break
        buf += chunk
        while True:  # extract complete JPEGs (SOI ... EOI)
          a = buf.find(b'\xff\xd8')
          if a < 0: buf = buf[-1:]; break
          b = buf.find(b'\xff\xd9', a + 2)
          if b < 0: buf = buf[a:]; break
          jpg, buf = buf[a:b + 2], buf[b + 2:]
          img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
          if img is not None:
            with self.cond:
              self.frame = img
              self.frame_id += 1
              self.frame_monotonic = time.monotonic()
              self.cond.notify_all()
    except Exception as e:  # noqa: BLE001
      self.error = e
    finally:
      self.alive = False
      with self.cond: self.cond.notify_all()

  def isOpened(self):
    return self.alive

  def read(self):
    with self.cond:
      end = time.time() + self.read_timeout
      while self.frame_id <= self.last_id and self.alive and time.time() < end:
        self.cond.wait(end - time.time())
      # A timeout while the HTTP connection is technically alive must not
      # replay an old frame.  Consumers may use the frame to authorize an
      # action, so stale pixels are a fail-closed read failure.
      if self.frame is None or self.frame_id <= self.last_id:
        return False, None
      self.last_id = self.frame_id
      return True, self.frame.copy()

  def frame_age(self) -> Optional[float]:
    """Age of the newest decoded frame in seconds, or None before first frame."""
    if self.frame_monotonic is None:
      return None
    return max(0.0, time.monotonic() - self.frame_monotonic)

  def release(self):
    self.alive = False
    try: self.resp.close()
    except Exception: pass  # noqa: BLE001


class WDAController:
  """Same interface as phone_io.ADBController (tap_rel / tap_px / close)."""
  def __init__(self, client: Optional[WDAClient] = None):
    self.c = client or WDAClient()

  @property
  def size(self):  # pixels, for parity with ADBController
    return self.c.size_pixels()

  def tap_rel(self, rx: float, ry: float):
    _require_live_taps()
    w, h = self.c.size_points()
    x = min(max(rx, 0.0), 1.0) * (w - 1); y = min(max(ry, 0.0), 1.0) * (h - 1)
    self.c.tap(x, y)
    return round(x, 1), round(y, 1)

  def tap_px(self, x: float, y: float):
    _require_live_taps()
    sc = float(self.c.screen().get('scale', 1))
    return self.tap_rel(x / sc / self.c.size_points()[0], y / sc / self.c.size_points()[1])

  def close(self):
    pass
