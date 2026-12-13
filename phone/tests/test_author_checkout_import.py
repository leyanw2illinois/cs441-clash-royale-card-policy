import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class AuthorCheckoutImportTests(unittest.TestCase):
    def test_namespace_checkout_beats_local_regular_package(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'katacr').mkdir()
            code = "from pathlib import Path; from ios.training_camp_shadow import _load_target_checkout; import sys; _load_target_checkout(Path(sys.argv[1])); import katacr; assert list(katacr.__path__)==[str(Path(sys.argv[1])/'katacr')], list(katacr.__path__)"
            env = dict(os.environ, PYTHONPYCACHEPREFIX='/private/tmp/katacr-local-pycache')
            result = subprocess.run([sys.executable, '-c', code, str(root)], cwd=project, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_already_imported_wrong_package_is_rejected(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'katacr').mkdir()
            code = "import katacr; from pathlib import Path; from ios.training_camp_shadow import _load_target_checkout; import sys; _load_target_checkout(Path(sys.argv[1]))"
            result = subprocess.run([sys.executable, '-c', code, str(root)], cwd=project, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('wrong katacr package already imported', result.stderr)
