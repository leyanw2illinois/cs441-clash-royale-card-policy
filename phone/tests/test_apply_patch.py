import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import apply_patch as patcher  # noqa: E402


class TestApplyPatch(unittest.TestCase):
  def make_checkout(self, root: Path):
    env = root / 'katacr/policy/env'
    env.mkdir(parents=True)
    (env / 'utils.py').write_text(
      "import subprocess, time\n\n"
      "def tap_screen(xy, relative=True, img_size=None, delay=0):\n"
      "  subprocess.run(['adb', 'shell', 'input', 'tap'])\n"
    )
    return env

  def test_copies_both_adapter_modules_and_preserves_existing_files(self):
    with tempfile.TemporaryDirectory(prefix='katacr_patch_') as td:
      root = Path(td)
      env = self.make_checkout(root)
      for name in patcher.ADAPTER_MODULES:
        (env / name).write_text(f'old {name}\n')

      patcher.main(root)

      for name in patcher.ADAPTER_MODULES:
        src = ROOT / 'katacr/policy/env' / name
        dst = env / name
        self.assertEqual(dst.read_bytes(), src.read_bytes())
        self.assertEqual((env / f'{name}.orig').read_text(), f'old {name}\n')

      # A second run is idempotent and must not replace the original backups.
      patcher.main(root)
      for name in patcher.ADAPTER_MODULES:
        self.assertEqual((env / f'{name}.orig').read_text(), f'old {name}\n')

  def test_missing_adapter_module_fails_before_copy(self):
    with tempfile.TemporaryDirectory(prefix='katacr_patch_') as td:
      root = Path(td)
      self.make_checkout(root)
      with mock.patch.object(patcher, 'ADAPTER_MODULES', ('missing.py',)):
        with self.assertRaisesRegex(FileNotFoundError, 'Adapter module is missing'):
          patcher.main(root)

  def test_disables_legacy_blind_auto_navigation(self):
    with tempfile.TemporaryDirectory(prefix='katacr_patch_') as td:
      root = Path(td)
      self.make_checkout(root)
      (root / 'katacr/policy/offline').mkdir(parents=True)
      (root / 'katacr/policy/env/interact_env.py').write_text(
        "  def reset(self, auto=False):\n"
        "    self.q_reset.put(SARDaemon.AUTO_START_NEXT_EPISODE if auto else SARDaemon.WAIT_FOR_NEXT_EPISODE)\n"
      )
      (root / 'katacr/policy/env/sar_daemon.py').write_text(
        "        if reset_id == self.AUTO_START_NEXT_EPISODE:\n"
        "          # print(\"Start new episode AUTO!\")\n"
        "          self._start_new_episode()\n"
      )
      (root / 'katacr/policy/offline/eval.py').write_text(
        '  parser.add_argument("--eval-num", type=int, default=20,\n'
        '    help="The automatically evaluation number times")\n'
      )

      patcher.main(root)

      interact = (root / 'katacr/policy/env/interact_env.py').read_text()
      daemon = (root / 'katacr/policy/env/sar_daemon.py').read_text()
      evaluation = (root / 'katacr/policy/offline/eval.py').read_text()
      self.assertIn('Unsafe legacy auto-navigation is disabled', interact)
      self.assertIn('Unsafe legacy auto-navigation is disabled', daemon)
      self.assertIn('default=None', evaluation)
      self.assertNotIn('self._start_new_episode()', daemon)

      # Idempotent, and the backup remains the truly original source.
      patcher.main(root)
      self.assertIn('AUTO_START_NEXT_EPISODE if auto',
                    (root / 'katacr/policy/env/interact_env.py.orig').read_text())


if __name__ == '__main__':
  unittest.main(verbosity=2)
