"""Opt-in detector weights (2026-11-10): default keeps the author's pair; the override is scoped and checked."""
import ast
import importlib.util
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ios/training_camp_shadow.py"
SPEC = importlib.util.spec_from_file_location("training_camp_shadow_detw", SCRIPT)
shadow = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = shadow
SPEC.loader.exec_module(shadow)

AUTHOR = [Path("/author/detector1_v0.7.13.pt"), Path("/author/detector2_v0.7.13.pt")]


def fake_katacr():
  """Minimal stand-ins for the katacr modules KataCRRuntimePatches touches."""
  mods = {}

  def mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    mods[name] = m
    parent, _, child = name.rpartition(".")
    if parent:
      setattr(mods[parent], child, m)
    return m

  mod("katacr")
  mod("katacr.build_dataset"); mod("katacr.build_dataset.constant", part3_elixir_params=None)
  mod("katacr.classification"); mod("katacr.classification.predict", weight_path=None)
  mod("katacr.classification.elixir")
  mod("katacr.classification.elixir.predict", weight_path=None, ElixirClassifier=object)
  mod("katacr.ocr_text"); mod("katacr.ocr_text.paddle_ocr", PaddleOCR=object)
  mod("katacr.policy"); mod("katacr.policy.perceptron")
  mod("katacr.policy.perceptron.action_builder", ElixirClassifier=object)
  mod("katacr.policy.visualization")
  vf = mod("katacr.policy.visualization.visual_fusion", path_classifier=None, path_detectors=list(AUTHOR))
  return mods, vf


class TestDetectorWeightsOverride(unittest.TestCase):
  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    root = Path(self.tmp.name)
    self.ckpt, self.ocr = root / "ckpt", root / "ocr"
    for d in (self.ckpt / "CardClassification-checkpoints", self.ckpt / "ElixirClassification-checkpoints",
              self.ocr / "whl/det/en/en_PP-OCRv3_det_infer", self.ocr / "whl/rec/en/en_PP-OCRv4_rec_infer",
              self.ocr / "whl/cls/ch_ppocr_mobile_v2.0_cls_infer"):
      d.mkdir(parents=True)
    self.w1, self.w2 = root / "new_d1.pt", root / "new_d2.pt"
    self.w1.write_bytes(b"1"); self.w2.write_bytes(b"2")
    self.mods, self.vf = fake_katacr()
    self.patch = mock.patch.dict(sys.modules, self.mods)
    self.patch.start()

  def tearDown(self):
    self.patch.stop()
    self.tmp.cleanup()

  def test_default_keeps_author_detectors(self):
    with shadow.KataCRRuntimePatches(self.ckpt, self.ocr):
      self.assertEqual(self.vf.path_detectors, AUTHOR)
    self.assertEqual(self.vf.path_detectors, AUTHOR)

  def test_override_is_scoped_and_restored(self):
    with shadow.KataCRRuntimePatches(self.ckpt, self.ocr, detector_paths=[self.w1, self.w2]):
      self.assertEqual(self.vf.path_detectors, [self.w1, self.w2])
    self.assertEqual(self.vf.path_detectors, AUTHOR)

  def test_missing_weight_file_is_rejected(self):
    with self.assertRaises(FileNotFoundError):
      with shadow.KataCRRuntimePatches(self.ckpt, self.ocr, detector_paths=[self.w1, self.w1.with_name("nope.pt")]):
        pass
    self.assertEqual(self.vf.path_detectors, AUTHOR)

  def test_needs_exactly_two_weights(self):
    with self.assertRaises(ValueError):
      shadow.KataCRRuntimePatches(self.ckpt, self.ocr, detector_paths=[self.w1])


class TestExtractDemoFlag(unittest.TestCase):
  def test_flag_defaults_off(self):
    tree = ast.parse((ROOT / "ios/extract_demo_sar.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and n.args
             and isinstance(n.args[0], ast.Constant) and n.args[0].value == "--detector-weights"]
    self.assertEqual(len(calls), 1)
    kw = {k.arg: k.value for k in calls[0].keywords}
    self.assertIsNone(kw["default"].value)
    self.assertEqual(kw["nargs"].value, 2)

  def test_help_lists_flag(self):
    out = subprocess.run([sys.executable, str(ROOT / "ios/extract_demo_sar.py"), "--help"],
                         capture_output=True, text=True, check=True).stdout
    self.assertIn("--detector-weights", out)


if __name__ == "__main__":
  unittest.main()
