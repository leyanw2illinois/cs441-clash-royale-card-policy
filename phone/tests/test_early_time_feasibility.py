import unittest
from ios.early_time_feasibility import audit


class FeasibilityTests(unittest.TestCase):
  def row(self, slot=0, xy=(20,4), verified=True):
    return {'cohort':'author','mode':'phone_irregular','episode':'train_fixture',
      'anchor':10,'target':[0,20,4,1],'baseline_prediction':[slot,*xy,12],
      'slot_target_mask':verified,'position_target_mask':verified}

  def test_only_known_consistent_slot_and_xy_are_safe_opportunities(self):
    rows=[self.row(),self.row(slot=1),self.row(xy=(20,10)),self.row(verified=False)]
    counts=audit(rows)['author_phone']['counts']
    self.assertEqual(counts['near_false_wait_n'],4)
    self.assertEqual(counts['safe_consistency_releasable_n'],1)
    self.assertEqual(counts['verified_wrong_slot_n'],1)
    self.assertEqual(counts['correct_slot_large_l1_n'],1)
    self.assertEqual(counts['slot_unknown_n'],1)

  def test_already_timely_or_not_near_are_not_repair_opportunities(self):
    r=self.row();r['baseline_prediction'][3]=2
    other=self.row();other['target'][3]=12
    self.assertEqual(audit([r,other])['author_phone']['counts']['near_false_wait_n'],0)


if __name__=='__main__':unittest.main()
