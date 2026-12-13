"""Tiny fake WebDriverAgent for tests: HTTP API on one port, MJPEG on another.
Mimics an iPhone 15 (393x852 points, scale 3 -> 1179x2556 px)."""
import base64
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

W_PT, H_PT, SCALE = 393, 852, 3


def frame(i, w=590, h=1278):
  img = np.zeros((h, w, 3), np.uint8)
  img[:, :, 2] = (i * 7) % 255
  cv2.putText(img, str(i), (60, 600), cv2.FONT_HERSHEY_SIMPLEX, 5, (255, 255, 255), 10)
  return img


class FakeWDA:
  def __init__(self, n_frames=60, fps=30, hook=None):
    """``hook(method, path, body)``, if given, runs synchronously before every API response (the client
    is blocked meanwhile), e.g. to let a simulated game react to a tap or gesture."""
    self.calls, self.settings, self.n_frames, self.fps = [], {}, n_frames, fps
    self.hook = hook
    self.bundle_id = 'com.supercell.scroll'
    fake = self

    class API(BaseHTTPRequestHandler):
      def log_message(self, *a): pass

      def _send(self, value, code=200, extra=None):
        body = {'value': value, 'sessionId': 'S1'}
        if extra: body.update(extra)
        data = json.dumps(body).encode()
        self.send_response(code); self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)

      def do_GET(self):
        fake.calls.append(('GET', self.path, None))
        if fake.hook: fake.hook('GET', self.path, None)
        if self.path == '/status':
          return self._send({'ready': True, 'state': 'success'})
        if self.path == '/wda/screen':
          return self._send({'screenSize': {'width': W_PT, 'height': H_PT}, 'scale': SCALE,
                             'statusBarSize': {'width': W_PT, 'height': 54}})
        if self.path == '/wda/activeAppInfo':
          return self._send({'bundleId': fake.bundle_id, 'name': 'Clash Royale'})
        if self.path == '/screenshot':
          ok, png = cv2.imencode('.png', frame(0, W_PT * SCALE, H_PT * SCALE))
          return self._send(base64.b64encode(png.tobytes()).decode())
        return self._send({'error': 'unknown command', 'message': self.path}, 404)

      def do_POST(self):
        n = int(self.headers.get('Content-Length') or 0)
        body = json.loads(self.rfile.read(n) or b'{}')
        fake.calls.append(('POST', self.path, body))
        if fake.hook: fake.hook('POST', self.path, body)
        p = re.sub(r'^/session/[^/]+', '', self.path)
        if self.path == '/session':
          return self._send({'sessionId': 'S1', 'capabilities': {}})
        if p == '/appium/settings':
          fake.settings.update(body['settings']); return self._send(fake.settings)
        if p == '/actions':
          # W3C pointer actions: accept only a list of input sources (WDA answers null on success)
          if not isinstance(body.get('actions'), list):
            return self._send({'error': 'invalid argument', 'message': 'actions must be a list'}, 400)
          return self._send(None)
        if p in ('/wda/tap', '/wda/dragfromtoforduration', '/wda/apps/launch', '/wda/apps/activate') \
           or self.path == '/wda/homescreen':
          return self._send(None)
        return self._send({'error': 'unknown command', 'message': self.path}, 404)

    class MJPEG(BaseHTTPRequestHandler):
      def log_message(self, *a): pass

      def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=--BoundaryString')
        self.end_headers()
        try:
          for i in range(1, fake.n_frames + 1):
            ok, jpg = cv2.imencode('.jpg', frame(i))
            jpg = jpg.tobytes()
            self.wfile.write(b'--BoundaryString\r\nContent-type: image/jpg\r\nContent-Length: '
                             + str(len(jpg)).encode() + b'\r\n\r\n' + jpg + b'\r\n\r\n')
            self.wfile.flush(); time.sleep(1 / fake.fps)
        except (BrokenPipeError, ConnectionResetError):
          pass

    self.api = ThreadingHTTPServer(('127.0.0.1', 0), API)
    self.mjpeg = ThreadingHTTPServer(('127.0.0.1', 0), MJPEG)
    for s in (self.api, self.mjpeg):
      threading.Thread(target=s.serve_forever, daemon=True).start()
    self.api_url = f'http://127.0.0.1:{self.api.server_address[1]}'
    self.mjpeg_url = f'http://127.0.0.1:{self.mjpeg.server_address[1]}'

  def stop(self):
    self.api.shutdown(); self.mjpeg.shutdown()
