"""Wire phone_io into a KataCR checkout (idempotent).

    python apply_patch.py /path/to/katacr

Changes:
  * copies phone_io.py and ios_io.py -> katacr/policy/env/
  * tap_screen(): relative coords are mapped to the phone's real resolution
    through ADBController (persistent adb shell) instead of the stream size
  * every cv2.VideoCapture(2) / cv2.VideoCapture(stream_id) used for the phone
    stream -> open_video_source(...), selectable with KATACR_VIDEO
Video files read by dataset tools (cv2.VideoCapture(path)) are left alone.
Backups are written as *.orig once.
"""
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

NEW_TAP = '''import time
from katacr.policy.env.phone_io import get_controller

def tap_screen(xy, relative=True, img_size=None, delay=0):
  """Tap the phone. Relative xy is mapped to the phone's real resolution
  (`adb shell wm size`), so a downscaled stream does not shift the taps.
  img_size is kept for API compatibility."""
  ctrl = get_controller()
  if relative:
    ctrl.tap_rel(xy[0], xy[1])
  else:
    ctrl.tap_px(xy[0], xy[1])
  if delay > 0:
    time.sleep(delay)
'''

STREAM_FILES = {
  'katacr/policy/env/sar_daemon.py': [('cv2.VideoCapture(2)', 'open_video_source(2)')],
  'katacr/policy/visualization/visual_displayer.py': [('cv2.VideoCapture(2)', 'open_video_source(2)')],
  'katacr/interact/gui_inter.py': [('cv2.VideoCapture(stream_id)', 'open_video_source(stream_id)')],
  'katacr/interact/utils.py': [('cv2.VideoCapture(stream_id)', 'open_video_source(stream_id)')],
  'katacr/classification/crop_rectange_from_device.py': [('cv2.VideoCapture(stream_id)', 'open_video_source(stream_id)')],
}
IMPORT = 'from katacr.policy.env.phone_io import open_video_source\n'
ADAPTER_MODULES = ('phone_io.py', 'ios_io.py')

LEGACY_AUTO_PATCHES = {
  'katacr/policy/env/interact_env.py': (
    "  def reset(self, auto=False):\n"
    "    self.q_reset.put(SARDaemon.AUTO_START_NEXT_EPISODE if auto else SARDaemon.WAIT_FOR_NEXT_EPISODE)\n",
    "  def reset(self, auto=False):\n"
    "    if auto:\n"
    "      raise RuntimeError('Unsafe legacy auto-navigation is disabled; enter Training Camp manually')\n"
    "    self.q_reset.put(SARDaemon.WAIT_FOR_NEXT_EPISODE)\n",
  ),
  'katacr/policy/env/sar_daemon.py': (
    "        if reset_id == self.AUTO_START_NEXT_EPISODE:\n"
    "          # print(\"Start new episode AUTO!\")\n"
    "          self._start_new_episode()\n",
    "        if reset_id == self.AUTO_START_NEXT_EPISODE:\n"
    "          raise RuntimeError('Unsafe legacy auto-navigation is disabled; enter Training Camp manually')\n",
  ),
  'katacr/policy/offline/eval.py': (
    '  parser.add_argument("--eval-num", type=int, default=20,\n'
    '    help="The automatically evaluation number times")\n',
    '  parser.add_argument("--eval-num", type=int, default=None,\n'
    '    help="Stop after this many manually started episodes; automatic navigation is disabled")\n',
  ),
}


def backup(p: Path):
  b = p.with_suffix(p.suffix + '.orig')
  if not b.exists():
    shutil.copy2(p, b)


def copy_adapter_modules(root: Path):
  dst_dir = root / 'katacr/policy/env'
  pairs = []
  for name in ADAPTER_MODULES:
    src = HERE / 'katacr/policy/env' / name
    dst = dst_dir / name
    if not src.is_file():
      raise FileNotFoundError(f"Adapter module is missing: {src}")
    if dst.exists() and not dst.is_file():
      raise IsADirectoryError(f"Adapter destination is not a file: {dst}")
    pairs.append((name, src, dst))
  for name, src, dst in pairs:
    if dst.exists() and dst.read_bytes() == src.read_bytes():
      print('already copied', name)
      continue
    if dst.exists():
      backup(dst)
    shutil.copy2(src, dst)
    print('copied', name)


def add_import(src: str) -> str:
  if IMPORT in src:
    return src
  lines = src.splitlines(keepends=True)
  # after module docstring / leading imports: insert before first non-import code line
  i = 0
  if lines and lines[0].lstrip().startswith(('"""', "'''")):
    q = lines[0].lstrip()[:3]
    if lines[0].count(q) >= 2:
      i = 1
    else:
      i = 1
      while i < len(lines) and q not in lines[i]:
        i += 1
      i += 1
  return ''.join(lines[:i]) + IMPORT + ''.join(lines[i:])


def disable_legacy_auto_navigation(root: Path):
  """Disable the upstream blind five-tap Training Camp navigation sequence."""
  for rel, (old, new) in LEGACY_AUTO_PATCHES.items():
    p = root / rel
    if not p.exists():
      print('skip (missing)', rel)
      continue
    src = p.read_text()
    if new in src:
      print('already safety-patched', rel)
      continue
    if old not in src:
      print('WARNING: legacy auto-navigation pattern not found in', rel)
      continue
    backup(p)
    p.write_text(src.replace(old, new, 1))
    print('safety-patched', rel)


def main(root: Path):
  root = root.resolve()
  assert (root / 'katacr/policy/env').is_dir(), f"{root} is not a KataCR checkout"
  copy_adapter_modules(root)

  u = root / 'katacr/policy/env/utils.py'
  if 'get_controller' not in u.read_text():
    backup(u)
    u.write_text(NEW_TAP)
    print('patched', u.relative_to(root))

  for rel, reps in STREAM_FILES.items():
    p = root / rel
    if not p.exists():
      print('skip (missing)', rel); continue
    src = p.read_text()
    new = src
    for a, b in reps:
      new = new.replace(a, b)
    if new != src:
      backup(p)
      new = add_import(new)
      p.write_text(new)
      print('patched', rel)
    elif IMPORT.strip() in src:
      print('already patched', rel)
    else:
      print('WARNING: pattern not found in', rel)

  disable_legacy_auto_navigation(root)

  left = []
  for p in (root / 'katacr').rglob('*.py'):
    if p.name == 'phone_io.py': continue
    if re.search(r'cv2\.VideoCapture\((2|stream_id)\)', p.read_text()):
      left.append(str(p.relative_to(root)))
  print('remaining hard-wired phone streams:', left or 'none')


if __name__ == '__main__':
  main(Path(sys.argv[1] if len(sys.argv) > 1 else '.'))
