import json
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ios"))
import training_camp_live as live


class RejectionEvidenceTests(unittest.TestCase):
  def test_guard_error_preserves_exact_image_and_still_raises(self):
    with tempfile.TemporaryDirectory()as directory:
      loop=live.ResidentBattleLoop.__new__(live.ResidentBattleLoop)
      loop.output_dir=Path(directory)
      def fail(_):raise live.LiveGateRejected("cycle contradiction fixture")
      loop.runtime=types.SimpleNamespace(process=fail,last_perception_diagnostics={"reason":"fixture"})
      captured=types.SimpleNamespace(image=np.zeros((40,20,3),np.uint8),frame_id=123,captured_monotonic=time.monotonic())
      with self.assertRaises(live.LiveGateRejected):loop._process_with_rejection_evidence(captured)
      record=json.loads((Path(directory)/"perception_rejection/frame_000123.json").read_text())
      self.assertFalse(record["input_sent_by_this_handler"])
      self.assertEqual(record["diagnostics"],{"reason":"fixture"})
      self.assertTrue((Path(directory)/"perception_rejection/frame_000123.png").is_file())

  def test_normal_perception_output_is_not_changed(self):
    loop=live.ResidentBattleLoop.__new__(live.ResidentBattleLoop)
    value=object()
    loop.runtime=types.SimpleNamespace(process=lambda _:value)
    self.assertIs(loop._process_with_rejection_evidence(object()),value)


if __name__=="__main__":unittest.main()
