import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ios'))
from history_time_release_diagnostics import label_quality, release_summary


class ReleaseDiagnosticsTests(unittest.TestCase):
  def row(self,delay=1,verified=True):
    return {'cohort':'author','target':[0,20,4,delay], 'position_ok':verified,
      'slot_target_mask':verified,'position_target_mask':verified,'target_verified':verified}

  def test_unknown_labels_are_not_scored_as_correct(self):
    q=label_quality([self.row(1,False)],[[1,20,4,0]])
    self.assertEqual(q['reliable_slot_n'],0)
    self.assertIsNone(q['wrong_slot_rate'])
    self.assertEqual(q['xy_unverified_or_inactive_n'],1)

  def test_censored_wait_has_no_slot_or_spatial_truth(self):
    q=label_quality([self.row(20)],[[1,20,4,0]])
    self.assertEqual(q['premature_long_wait_target_ge10_n'],1)
    self.assertEqual(q['reliable_slot_n'],0)
    self.assertIsNone(q['correct_slot_xy_l1_mean'])

  def test_new_and_withdrawn_suggestions_are_separate(self):
    rows=[self.row(1),self.row(12),self.row(5)]
    q=release_summary(rows,[[0,20,4,12],[0,20,4,0],[0,20,4,0]],
      [[0,20,4,0],[0,20,4,12],[0,20,4,0]])
    self.assertEqual(q['newly_released_immediate']['n'],1)
    self.assertEqual(q['withdrawn_immediate_baseline_quality']['n'],1)
    self.assertEqual(q['candidate_immediate']['premature_long_wait_target_ge10_n'],0)
    self.assertEqual(q['candidate_immediate']['earlier_than_reference_window_target_gt2_n'],1)

  def test_wrong_slot_does_not_become_good_spatial_error(self):
    q=label_quality([self.row()],[[1,20,4,0]])
    self.assertEqual(q['wrong_slot_n'],1)
    self.assertEqual(q['wrong_slot_excluded_from_xy_n'],1)
    self.assertIsNone(q['correct_slot_xy_l1_mean'])


if __name__=='__main__':unittest.main()
