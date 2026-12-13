"""Offline diagnostics must not overwrite prior evidence or initialize on bad paths."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class OfflineValidationCLITests(unittest.TestCase):
  def test_existing_output_is_rejected_before_model_import_and_remains_unchanged(self):
    with tempfile.TemporaryDirectory() as directory:
      output = Path(directory) / "original.json"
      output.write_text("original evidence\n")
      for script, extras in (
        ("benchmark_policy_frame_cache.py", []),
        ("validate_policy_frame_cache_images.py", ["--images", str(Path(directory) / "missing.png")]),
      ):
        with self.subTest(script=script):
          completed = subprocess.run(
            [sys.executable, str(ROOT / "ios" / script), "--output", str(output), *extras],
            capture_output=True, text=True, timeout=10,
          )
          self.assertNotEqual(completed.returncode, 0)
          self.assertIn("output already exists", completed.stderr)
          self.assertEqual(output.read_text(), "original evidence\n")
          self.assertNotIn("Initializing", completed.stdout)

  def test_missing_image_is_rejected_before_model_import_and_does_not_create_output(self):
    with tempfile.TemporaryDirectory() as directory:
      output = Path(directory) / "new.json"
      completed = subprocess.run(
        [sys.executable, str(ROOT / "ios/validate_policy_frame_cache_images.py"),
         "--output", str(output), "--images", str(Path(directory) / "missing.png")],
        capture_output=True, text=True, timeout=10,
      )
      self.assertNotEqual(completed.returncode, 0)
      self.assertIn("saved image does not exist", completed.stderr)
      self.assertFalse(output.exists())
      self.assertNotIn("Initializing", completed.stdout)


if __name__ == "__main__":
  unittest.main()
