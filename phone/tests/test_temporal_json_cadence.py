import json
import tempfile
import unittest
from pathlib import Path

from ios.finetune_temporal_json_cadence import json_cadence, residual_bucket_proportions
from ios.research_reactive_policy import FILES, FROZEN, DECK


class JsonCadenceTests(unittest.TestCase):
  def test_bins_use_real_time_not_event_counts(self):
    p = residual_bucket_proportions([1, 4])
    self.assertAlmostEqual(sum(p), 1)
    self.assertAlmostEqual(p[0], .8 / 5)
    self.assertAlmostEqual(p[1], 2.2 / 5)
    self.assertAlmostEqual(p[2], 2 / 5)

  def test_invalid_intervals_fail(self):
    for gaps in ([], [0], [-1], [float("nan")], [float("inf")]):
      with self.assertRaises(ValueError):
        residual_bucket_proportions(gaps)

  def test_frozen_abilities_duplicates_and_unknown_decks_excluded(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      battle = {"battle_tag": "development", "team_deck": sorted(DECK), "events": [
        {"side": "team", "card": "cannon", "t_sec": 1},
        {"side": "team", "card": "cannon", "t_sec": 1},
        {"side": "team", "card": "cannon", "t_sec": 2, "is_ability": True},
        {"side": "team", "card": "ice-spirit", "t_sec": 5},
        {"side": "team", "card": "cannon", "t_sec": 9}]}
      frozen = {**battle, "battle_tag": "frozen"}
      unknown = {**battle, "battle_tag": "unknown", "team_deck": None}
      for filename in FILES:
        rows = [frozen] if filename == FROZEN else [battle, frozen, unknown]
        (root / filename).write_text(json.dumps(rows))
      report = json_cadence(root)
      self.assertEqual(report["development_battles"], 2)
      self.assertEqual(len(report["compatible_perspectives"]), 1)
      self.assertEqual(report["interdeployment_seconds"]["count"], 2)
      self.assertEqual(report["interdeployment_seconds"]["p50"], 4)
      self.assertAlmostEqual(sum(report["training_bucket_mixture"]), 1)


if __name__ == "__main__":
  unittest.main()
