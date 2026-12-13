import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ios.audit_bbd_dataset import audit


class BbdIngestionTests(unittest.TestCase):
  def fixture(self, root):
    events = [{"side": "team", "card": "cannon", "is_ability": False,
      "t_tick": 40, "t_sec": 2, "x": 3000, "y": 5000},
      {"side": "opponent", "card": None, "is_ability": True,
       "t_tick": 60, "t_sec": 3, "x": None, "y": None}]
    raw = {"battle_tag": "sample", "opponent_name": "other", "winner": "team",
      "team_deck": ["hog-rider", "ice-spirit", "skeletons", "the-log", "cannon", "musketeer", "ice-golem", "fireball", "tower-princess"],
      "opponent_deck": ["cannon-ev1"], "events": events}
    aligned = json.loads(json.dumps(raw))
    aligned["video"] = {"start_s": 10, "bbd_side_in_replay": "top", "api_end_s": 50}
    for e in aligned["events"]:
      e.update(video_t=10+e["t_sec"], is_bbd=e["side"] == "team",
        x_view=18000-e["x"] if e["x"] is not None else None,
        y_view=32000-e["y"] if e["y"] is not None else None)
    (root / "battle_of_BBD.json").write_text(json.dumps([raw]))
    (root / "battle_of_BBD_aligned.json").write_text(json.dumps({"battles": [aligned]}))
    with (root / "battle_of_BBD_aligned.csv").open("w", newline="") as target:
      writer = csv.DictWriter(target, fieldnames=["battle_tag", "video_t", "card", "is_bbd", "is_ability", "x_view", "y_view", "t_sec"])
      writer.writeheader()
      for e in aligned["events"]:
        writer.writerow({"battle_tag": "sample", **{k: e[k] for k in writer.fieldnames if k != "battle_tag"}})
    (root / "battle_of_BBD.MP4").write_bytes(b"fixture video, never decoded")
    return aligned

  def run_audit(self, root):
    probe = {"streams": [{"codec_type": "video", "width": 1290, "height": 2796}], "format": {"duration": "60"}}
    with patch("ios.audit_bbd_dataset.subprocess.check_output", return_value=json.dumps(probe).encode()):
      return audit(root, root / "output", False)

  def test_rotation_null_ability_and_missing_state_preserved(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      self.fixture(root)
      report = self.run_audit(root)
      self.assertEqual(report["events"], 2)
      self.assertFalse(report["training_ready"])
      self.assertEqual(report["structural_errors"], [])
      events = [json.loads(line) for line in (root / "output/events.jsonl").read_text().splitlines()]
      self.assertEqual(events[0]["deployment_xy_cells_top_left"], [15, 27])
      self.assertIsNone(events[0]["hand_slot"])
      self.assertIsNone(events[1]["card"])
      self.assertTrue(events[1]["is_ability"])

  def test_bad_alignment_rejected_before_outputs(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      aligned = self.fixture(root)
      aligned["events"][0]["video_t"] += 1
      (root / "battle_of_BBD_aligned.json").write_text(json.dumps({"battles": [aligned]}))
      with self.assertRaisesRegex(ValueError, "timestamp formula mismatch"):
        self.run_audit(root)
      self.assertFalse((root / "output").exists())

  def test_existing_output_not_overwritten(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      (root / "output").mkdir()
      with self.assertRaises(FileExistsError):
        audit(root, root / "output", False)


if __name__ == "__main__":
  unittest.main()
