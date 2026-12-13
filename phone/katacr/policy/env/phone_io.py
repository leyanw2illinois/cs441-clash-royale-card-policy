"""
Replaceable phone video input + ADB control for KataCR.

Why this exists
---------------
Original KataCR reads the phone screen with ``cv2.VideoCapture(2)``, i.e.
``/dev/video2`` created by ``v4l2loopback`` and fed by
``scrcpy --v4l2-sink=/dev/video2``. The stock WSL2 kernel ships without
v4l2loopback, so that path does not work on Windows 11 + WSL2 without
building a custom kernel.

This module keeps the rest of KataCR unchanged: every source below exposes the
same three methods KataCR already calls on ``cv2.VideoCapture``
(``isOpened()``, ``read()``, ``release()``).

Choose the source with the environment variable ``KATACR_VIDEO``:

    v4l2:2                    original behaviour (/dev/video2), native Linux only
    file:/path/game.mp4       recorded video, every frame, as fast as possible
    file-realtime:/path.mp4   recorded video paced by wall clock (simulates a live
                              stream: frames are skipped while the model is busy)
    scrcpy                    live phone stream via scrcpy-server raw H.264 over adb
    scrcpy:<serial>           same, for a specific adb device
    wda[:http://ip:9100]      iPhone via WebDriverAgent MJPEG (control remains off
                              unless explicitly armed; see variables below)

Taps go through ``ADBController`` (persistent ``adb shell``), which maps
*relative* coordinates to the phone's real resolution from ``adb shell wm size``.
This matters because the scrcpy stream is downscaled (e.g. 1080x2400 -> 576x1280):
mapping relative coordinates with the stream size would tap the wrong place.

Environment variables
---------------------
KATACR_VIDEO             source spec (default ``v4l2:2``)
KATACR_ADB               adb executable (default ``adb``)
ANDROID_SERIAL           adb device serial (standard adb variable)
KATACR_SCRCPY_SERVER     path to scrcpy-server jar (default: auto-detect)
KATACR_SCRCPY_VERSION    version string of that jar (default: ``scrcpy --version``)
KATACR_SCRCPY_MAX_SIZE   longest side of the stream (default 1280, as in KataCR)
KATACR_SCRCPY_BITRATE    video bit rate (default 8000000)
KATACR_SCRCPY_MAX_FPS    max fps (default 30)
KATACR_CONTROL           ``none`` (default), ``adb`` or ``wda``
KATACR_ENABLE_LIVE_TAPS  must be exactly ``YES`` before adb/WDA can send input
KATACR_ALLOW_FILE_LIVE_CONTROL
                         must be ``YES`` to control a real phone while reading
                         a file/file-realtime source (normally a configuration bug)
KATACR_TAP_MODE          ``shell`` (persistent shell, default), ``spawn`` (one
                         ``adb shell input tap`` process per tap, the original way) or
                         ``dry`` (no phone: taps are only logged; overrides either
                         live control backend)
KATACR_DRY_SIZE          screen size for dry mode, default ``1080x2400``
"""
from __future__ import annotations

import os
import random
import re
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import cv2
import numpy as np

# Aspect ratios (height / width) KataCR's screen-splitting constants support.
KATACR_RATIOS = {'2.13': (2.13, 2.14), '2.16': (2.16, 2.17), '2.22': (2.22, 2.23)}

CONTROL_NONE = 'none'
CONTROL_ADB = 'adb'
CONTROL_WDA = 'wda'
CONTROL_BACKENDS = {CONTROL_NONE, CONTROL_ADB, CONTROL_WDA}
LIVE_TAPS_ENV = 'KATACR_ENABLE_LIVE_TAPS'
FILE_LIVE_CONTROL_ENV = 'KATACR_ALLOW_FILE_LIVE_CONTROL'


def _env_is_yes(name: str) -> bool:
  """Safety acknowledgements deliberately accept only the literal ``YES``."""
  return os.environ.get(name) == 'YES'


def _video_kind() -> str:
  return os.environ.get('KATACR_VIDEO', '').partition(':')[0].strip().lower()


def _control_backend() -> str:
  backend = os.environ.get('KATACR_CONTROL', CONTROL_NONE).strip().lower()
  if backend not in CONTROL_BACKENDS:
    raise ValueError(
      f"Unknown KATACR_CONTROL: {backend!r}; expected "
      f"{', '.join(sorted(CONTROL_BACKENDS))}"
    )
  return backend


def require_live_taps(backend: str) -> None:
  """Fail closed before a controller sends input to a real device.

  This is shared by the Android and WDA backends.  A file-backed video source
  is especially dangerous with live control because recorded actions can be
  replayed onto an unrelated current screen, so it needs a second opt-in.
  """
  if os.environ.get('KATACR_TAP_MODE') == 'dry':
    raise PermissionError('Live taps are disabled while KATACR_TAP_MODE=dry')
  selected = _control_backend()
  if selected != backend:
    raise PermissionError(f'Set KATACR_CONTROL={backend} to select the {backend} controller')
  if not _env_is_yes(LIVE_TAPS_ENV):
    raise PermissionError(f'Set {LIVE_TAPS_ENV}=YES to enable live {backend} taps')
  if _video_kind() in {'file', 'file-realtime'} and not _env_is_yes(FILE_LIVE_CONTROL_ENV):
    raise PermissionError(
      f'Refusing live {backend} control with KATACR_VIDEO={_video_kind()}; '
      f'set {FILE_LIVE_CONTROL_ENV}=YES only if this is intentional'
    )


# ---------------------------------------------------------------------------
# adb helpers
# ---------------------------------------------------------------------------
def _adb_base(serial: Optional[str] = None) -> list:
  cmd = [os.environ.get('KATACR_ADB', 'adb')]
  serial = serial or os.environ.get('ANDROID_SERIAL')
  if serial:
    cmd += ['-s', serial]
  return cmd


def adb(args: Sequence[str], serial: Optional[str] = None, timeout: float = 15, check=True) -> str:
  out = subprocess.run(_adb_base(serial) + list(args), capture_output=True, text=True, timeout=timeout)
  if check and out.returncode != 0:
    raise RuntimeError(f"adb {' '.join(args)} failed ({out.returncode}): {out.stderr.strip() or out.stdout.strip()}")
  return out.stdout


def list_devices() -> list:
  """Return [(serial, state), ...] from ``adb devices``."""
  out = adb(['devices'], check=False)
  devs = []
  for line in out.splitlines()[1:]:
    parts = line.split()
    if len(parts) >= 2:
      devs.append((parts[0], parts[1]))
  return devs


def device_size(serial: Optional[str] = None) -> Tuple[int, int]:
  """Physical (w, h) in portrait, preferring 'Override size' if set."""
  out = adb(['shell', 'wm', 'size'], serial=serial)
  sizes = dict(re.findall(r'(Physical|Override) size:\s*(\d+x\d+)', out))
  s = sizes.get('Override') or sizes.get('Physical')
  if not s:
    raise RuntimeError(f"Cannot parse `wm size` output: {out!r}")
  w, h = map(int, s.split('x'))
  return (min(w, h), max(w, h))


def ratio_name(w: int, h: int) -> Optional[str]:
  r = max(w, h) / min(w, h)
  for name, (lo, hi) in KATACR_RATIOS.items():
    if lo <= r <= hi:
      return name
  return None


# ---------------------------------------------------------------------------
# Video sources (cv2.VideoCapture-compatible)
# ---------------------------------------------------------------------------
class FrameSource:
  def isOpened(self) -> bool: raise NotImplementedError
  def read(self) -> Tuple[bool, Optional[np.ndarray]]: raise NotImplementedError
  def release(self) -> None: pass
  def __enter__(self): return self
  def __exit__(self, *a): self.release()


class V4L2Source(FrameSource):
  """Original KataCR path: /dev/video<N> from v4l2loopback (native Linux)."""
  def __init__(self, index: int = 2):
    self.cap = cv2.VideoCapture(index)
  def isOpened(self): return self.cap.isOpened()
  def read(self): return self.cap.read()
  def release(self): self.cap.release()


class FileSource(FrameSource):
  """Recorded video. ``realtime=True`` paces by wall clock like a live stream:
  if the caller is slow, intermediate frames are skipped, so the agent sees the
  same timing it would see on a phone."""
  def __init__(self, path: Union[str, Path], realtime: bool = False):
    self.path = str(path)
    if not Path(self.path).exists():
      raise FileNotFoundError(self.path)
    self.cap = cv2.VideoCapture(self.path)
    self.realtime = realtime
    self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
    self.idx = -1
    self.t0 = None

  def isOpened(self): return self.cap.isOpened()

  def read(self):
    if not self.realtime:
      return self.cap.read()
    if self.t0 is None:
      self.t0 = time.time()
    target = int((time.time() - self.t0) * self.fps)
    target = max(target, self.idx + 1)
    while self.idx < target - 1:  # skip frames we are late for
      if not self.cap.grab():
        return False, None
      self.idx += 1
    ok, img = self.cap.read()
    self.idx += 1
    if ok:  # do not run ahead of the clock
      wait = self.t0 + self.idx / self.fps - time.time()
      if wait > 0: time.sleep(wait)
    return ok, img

  def release(self): self.cap.release()


class _LatestFrameDecoder:
  """Decode an H.264 byte stream from a socket in a background thread and keep
  only the newest frame (low latency: stale frames are dropped)."""
  def __init__(self, sock: socket.socket, first_chunk: bytes = b''):
    import av  # PyAV
    self.sock = sock
    self.codec = av.CodecContext.create('h264', 'r')
    self.codec.options = {'flags': 'low_delay'}
    self.lock = threading.Condition()
    self.frame = None
    self.frame_id = 0
    self.frame_time = 0.0
    self.alive = True
    self.error = None
    self.thread = threading.Thread(target=self._run, args=(first_chunk,), daemon=True)
    self.thread.start()

  def _feed(self, data: bytes):
    for packet in self.codec.parse(data):
      for frame in self.codec.decode(packet):
        self._publish(frame)

  def _publish(self, frame):
    img = frame.to_ndarray(format='bgr24')
    with self.lock:
      self.frame = img
      self.frame_id += 1
      self.frame_time = time.time()
      self.lock.notify_all()

  def _flush(self):
    """End of stream: emit the packet still held by the parser, drain decoder."""
    for packet in self.codec.parse(b''):
      for frame in self.codec.decode(packet):
        self._publish(frame)
    try:
      for frame in self.codec.decode(None):
        self._publish(frame)
    except Exception:  # noqa: BLE001
      pass

  def _run(self, first_chunk: bytes):
    try:
      if first_chunk:
        self._feed(first_chunk)
      while self.alive:
        data = self.sock.recv(1 << 16)
        if not data:
          break
        self._feed(data)
      self._flush()
    except Exception as e:  # noqa: BLE001
      self.error = e
    finally:
      self.alive = False
      with self.lock:
        self.lock.notify_all()

  def latest(self, newer_than: int, timeout: float):
    with self.lock:
      end = time.time() + timeout
      while self.frame_id <= newer_than and self.alive:
        left = end - time.time()
        if left <= 0: break
        self.lock.wait(left)
      return self.frame_id, self.frame

  def close(self):
    self.alive = False
    try: self.sock.shutdown(socket.SHUT_RDWR)
    except OSError: pass
    self.sock.close()


def connect_h264_socket(host: str, port: int, timeout: float = 10.0) -> Tuple[socket.socket, bytes]:
  """Connect and wait for the first bytes. Through ``adb forward`` a connection
  is accepted even before the server listens and is then closed immediately,
  so retry until real data arrives."""
  end = time.time() + timeout
  last = None
  while time.time() < end:
    try:
      s = socket.create_connection((host, port), timeout=2)
      s.settimeout(3)
      first = s.recv(1 << 16)
      if first:
        s.settimeout(None)
        return s, first
      s.close()
    except OSError as e:
      last = e
    time.sleep(0.2)
  raise ConnectionError(f"No H.264 data from {host}:{port} within {timeout}s ({last})")


class H264SocketSource(FrameSource):
  """Raw H.264 elementary stream over TCP (used by ScrcpyRawSource; also handy
  for tests or for any other streamer that outputs raw H.264)."""
  def __init__(self, host: str, port: int, timeout: float = 10.0, read_timeout: float = 2.0):
    sock, first = connect_h264_socket(host, port, timeout)
    self.dec = _LatestFrameDecoder(sock, first)
    self.read_timeout = read_timeout
    self.last_id = 0

  def isOpened(self):
    return self.dec.alive or self.dec.frame is not None and self.last_id < self.dec.frame_id

  def read(self):
    fid, img = self.dec.latest(self.last_id, self.read_timeout)
    if img is None:
      return False, None
    if fid == self.last_id and not self.dec.alive:
      return False, None
    self.last_id = fid
    return True, img.copy()

  def release(self):
    self.dec.close()


def _find_scrcpy_server() -> Tuple[str, str]:
  path = os.environ.get('KATACR_SCRCPY_SERVER')
  if not path:
    exe = shutil.which('scrcpy')
    cands = []
    if exe:
      real = Path(exe).resolve()
      cands += [real.parent / 'scrcpy-server', real.parent.parent / 'share/scrcpy/scrcpy-server']
    cands += [Path('/usr/local/share/scrcpy/scrcpy-server'), Path('/usr/share/scrcpy/scrcpy-server')]
    path = next((str(p) for p in cands if p.exists()), None)
  if not path or not Path(path).exists():
    raise FileNotFoundError("scrcpy-server not found; set KATACR_SCRCPY_SERVER=/path/to/scrcpy-server")
  version = os.environ.get('KATACR_SCRCPY_VERSION')
  if not version:
    exe = shutil.which('scrcpy')
    if not exe:
      raise RuntimeError("Set KATACR_SCRCPY_VERSION (scrcpy executable not on PATH)")
    out = subprocess.run([exe, '--version'], capture_output=True, text=True).stdout
    m = re.search(r'scrcpy\s+v?(\d+\.\d+(?:\.\d+)?)', out)
    if not m:
      raise RuntimeError(f"Cannot parse `scrcpy --version`: {out!r}")
    version = m.group(1)
  if int(version.split('.')[0]) < 2:
    raise RuntimeError(f"scrcpy {version} is too old: raw_stream needs scrcpy >= 2.0 "
                       "(Ubuntu 24.04 apt ships 1.25; use the GitHub release build)")
  return path, version


class ScrcpyRawSource(H264SocketSource):
  """Live phone screen without V4L2.

  Starts scrcpy-server on the phone in "standalone" mode (documented in
  scrcpy's develop.md): ``tunnel_forward=true raw_stream=true`` makes it send a
  bare H.264 stream on an adb-forwarded socket, decoded here with PyAV.
  Works anywhere adb works: native Linux, WSL2 with usbipd, or adb over Wi-Fi.
  """
  def __init__(self, serial: Optional[str] = None, max_size: Optional[int] = None,
               bit_rate: Optional[int] = None, max_fps: Optional[int] = None, port: Optional[int] = None):
    self.serial = serial or os.environ.get('ANDROID_SERIAL')
    server, version = _find_scrcpy_server()
    max_size = max_size or int(os.environ.get('KATACR_SCRCPY_MAX_SIZE', 1280))
    bit_rate = bit_rate or int(os.environ.get('KATACR_SCRCPY_BITRATE', 8_000_000))
    max_fps = max_fps or int(os.environ.get('KATACR_SCRCPY_MAX_FPS', 30))
    self.scid = '%08x' % random.randrange(1, 0x7fffffff)
    self.port = port or random.randrange(27200, 27999)
    remote = f'/data/local/tmp/scrcpy-server-katacr-{version}.jar'
    adb(['push', server, remote], serial=self.serial, timeout=60)
    adb(['forward', f'tcp:{self.port}', f'localabstract:scrcpy_{self.scid}'], serial=self.serial)
    cmd = _adb_base(self.serial) + [
      'shell', f'CLASSPATH={remote}', 'app_process', '/', 'com.genymobile.scrcpy.Server', version,
      f'scid={self.scid}', 'tunnel_forward=true', 'audio=false', 'control=false', 'cleanup=false',
      'raw_stream=true', 'video_codec=h264', f'max_size={max_size}',
      f'video_bit_rate={bit_rate}', f'max_fps={max_fps}', 'stay_awake=true',
    ]
    self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
      super().__init__('127.0.0.1', self.port, timeout=15)
    except Exception:
      out = ''
      if self.proc.poll() is not None:
        out = self.proc.stdout.read()
      self._cleanup()
      raise RuntimeError(f"scrcpy-server did not start. Server output:\n{out}")

  def _cleanup(self):
    if getattr(self, 'proc', None) and self.proc.poll() is None:
      self.proc.terminate()
      try: self.proc.wait(3)
      except subprocess.TimeoutExpired: self.proc.kill()
    adb(['forward', '--remove', f'tcp:{self.port}'], serial=self.serial, check=False)

  def release(self):
    super().release()
    self._cleanup()


def open_video_source(default: Union[int, str, None] = 2) -> FrameSource:
  """Return the source chosen by ``KATACR_VIDEO`` (falls back to ``default``,
  an int meaning /dev/video<int> as in the original code)."""
  spec = os.environ.get('KATACR_VIDEO')
  if spec is None:
    spec = f'v4l2:{default}' if isinstance(default, int) else str(default)
  kind, _, arg = spec.partition(':')
  if kind == 'v4l2':
    return V4L2Source(int(arg or 2))
  if kind == 'file':
    return FileSource(arg)
  if kind == 'file-realtime':
    return FileSource(arg, realtime=True)
  if kind == 'scrcpy':
    return ScrcpyRawSource(serial=arg or None)
  if kind == 'wda':  # iPhone: WebDriverAgent MJPEG stream, optional URL after 'wda:'
    from katacr.policy.env.ios_io import WDAMjpegSource
    return WDAMjpegSource(url=arg or None)
  if kind == 'h264':  # h264:host:port, for debugging other streamers
    host, _, port = arg.rpartition(':')
    return H264SocketSource(host or '127.0.0.1', int(port))
  raise ValueError(f"Unknown KATACR_VIDEO spec: {spec!r}")


# ---------------------------------------------------------------------------
# Control
# ---------------------------------------------------------------------------
class NoopController:
  """Controller used by default and for dry runs; records but never sends taps."""
  def __init__(self, size: Optional[Tuple[int, int]] = None):
    self._size = size
    self.dry_log = []

  @property
  def size(self) -> Tuple[int, int]:
    if self._size is None:
      try:
        self._size = tuple(map(int, os.environ.get('KATACR_DRY_SIZE', '1080x2400').split('x')))
      except ValueError as e:
        raise ValueError('KATACR_DRY_SIZE must have the form WIDTHxHEIGHT') from e
      if len(self._size) != 2 or min(self._size) <= 0:
        raise ValueError('KATACR_DRY_SIZE must contain two positive integers')
    return self._size

  def tap_px(self, x: float, y: float):
    w, h = self.size
    x = int(min(max(round(x), 0), w - 1)); y = int(min(max(round(y), 0), h - 1))
    self.dry_log.append((time.time(), x, y))
    print(f"[noop tap] {x} {y}")
    return x, y

  def tap_rel(self, rx: float, ry: float):
    w, h = self.size
    return self.tap_px(rx * w, ry * h)

  def close(self):
    pass


class ADBController:
  """Taps through adb. ``mode='shell'`` keeps one ``adb shell`` open and writes
  ``input tap`` lines to it (no per-tap process start-up on the PC side);
  ``mode='spawn'`` runs one ``adb shell input tap`` per tap like the original."""
  def __init__(self, serial: Optional[str] = None, mode: Optional[str] = None,
               size: Optional[Tuple[int, int]] = None):
    self.serial = serial or os.environ.get('ANDROID_SERIAL')
    self.mode = mode or os.environ.get('KATACR_TAP_MODE', 'shell')
    if self.mode not in {'shell', 'spawn', 'dry'}:
      raise ValueError(f"Unknown KATACR_TAP_MODE: {self.mode!r}; expected shell, spawn or dry")
    self._size = size
    self._shell = None
    self._lock = threading.Lock()

  @property
  def size(self) -> Tuple[int, int]:
    if self._size is None and self.mode == 'dry':
      self._size = tuple(map(int, os.environ.get('KATACR_DRY_SIZE', '1080x2400').split('x')))
    if self._size is None:
      self._size = device_size(self.serial)
    return self._size

  def _ensure_shell(self):
    if self._shell is None or self._shell.poll() is not None:
      self._shell = subprocess.Popen(_adb_base(self.serial) + ['shell'], stdin=subprocess.PIPE,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, bufsize=1)
    return self._shell

  def tap_px(self, x: int, y: int):
    if self.mode != 'dry':
      require_live_taps(CONTROL_ADB)
    w, h = self.size
    x = int(min(max(round(x), 0), w - 1)); y = int(min(max(round(y), 0), h - 1))
    if self.mode == 'dry':
      self.dry_log = getattr(self, 'dry_log', []) + [(time.time(), x, y)]
      print(f"[dry tap] {x} {y}")
      return x, y
    if self.mode == 'spawn':
      subprocess.run(_adb_base(self.serial) + ['shell', 'input', 'tap', str(x), str(y)])
      return x, y
    with self._lock:
      for attempt in range(2):
        sh = self._ensure_shell()
        try:
          sh.stdin.write(f'input tap {x} {y}\n'); sh.stdin.flush()
          break
        except (BrokenPipeError, OSError):
          self._shell = None
          if attempt: raise
    return x, y

  def tap_rel(self, rx: float, ry: float):
    """(rx, ry) in [0, 1] relative to the full phone screen."""
    if self.mode != 'dry':
      require_live_taps(CONTROL_ADB)
    w, h = self.size
    return self.tap_px(rx * w, ry * h)

  def close(self):
    if self._shell is not None and self._shell.poll() is None:
      try:
        self._shell.stdin.write('exit\n'); self._shell.stdin.flush()
        self._shell.wait(15)  # let queued taps finish
      except Exception:  # noqa: BLE001
        self._shell.kill()
    if self._shell is not None and self._shell.stdin:
      try: self._shell.stdin.close()
      except OSError: pass
    self._shell = None


_controller = None


def get_controller():
  """Return the explicitly selected controller; input is disabled by default."""
  global _controller
  if _controller is None:
    backend = _control_backend()
    if backend == CONTROL_NONE or os.environ.get('KATACR_TAP_MODE') == 'dry':
      _controller = NoopController()
    elif backend == CONTROL_WDA:
      from katacr.policy.env.ios_io import WDAController
      _controller = WDAController()
    else:
      _controller = ADBController()
  return _controller
