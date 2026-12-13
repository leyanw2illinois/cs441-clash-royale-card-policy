import unittest

from ios.finetune_temporal_heads import temporal_indices


class TemporalFineTuneTests(unittest.TestCase):
  def test_dense_and_sparse_end_at_identical_actual_observation(self):
    plays = [110, 270, 341, 402, 448, 479, 497]
    for stride in (1, 5, 8):
      indexes = temporal_indices(500, plays, stride)
      self.assertEqual(len(indexes), 50)
      self.assertEqual(len(set(indexes)), 50)
      self.assertEqual(indexes[-1], 500)
      self.assertTrue(all(i <= 500 for i in indexes))
      for play in plays:
        if indexes[0] - 1 <= play < 500:
          self.assertIn(play + 1, indexes)

  def test_dense_preserves_all_last_50_frames(self):
    self.assertEqual(temporal_indices(500, [480, 497], 1), list(range(451, 501)))

  def test_no_synthetic_padding_for_short_history(self):
    with self.assertRaises(ValueError):
      temporal_indices(300, [], 8)

  def test_source_frame_delay_is_not_number_of_sampled_observations(self):
    indexes = temporal_indices(500, [498], 8)
    self.assertIn(499, indexes)
    self.assertEqual(500 - 498, 2)
    self.assertGreater(indexes[-1] - indexes[0], 49)


if __name__ == "__main__":
  unittest.main()
