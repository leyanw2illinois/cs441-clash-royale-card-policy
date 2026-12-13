import unittest

from ios.audit_policy_context_shift import history_indices


class ContextHistoryTests(unittest.TestCase):
  def test_dense_is_exactly_the_last_50_actual_frames(self):
    self.assertEqual(history_indices(300,[100,290],False),list(range(251,301)))

  def test_sparse_keeps_current_state_unique_frames_and_all_retained_action_successors(self):
    plays=[73,126,174,224,267,297]
    indexes=history_indices(300,plays,True)
    self.assertEqual(len(indexes),50)
    self.assertEqual(len(set(indexes)),50)
    self.assertEqual(indexes[-1],300)
    for play in plays:
      if indexes[0]-1 <= play < 300:
        self.assertIn(play+1,indexes)
    self.assertGreater(indexes[-1]-indexes[0],49)

  def test_short_episode_is_not_padded_with_fake_observations(self):
    with self.assertRaises(ValueError):
      history_indices(100,[],True)


if __name__=="__main__":
  unittest.main()
