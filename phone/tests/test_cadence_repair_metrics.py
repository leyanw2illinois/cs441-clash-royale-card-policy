import unittest
from ios.cadence_repair_metrics import paired_check,metrics,assess_views


class CadenceRepairMetricTests(unittest.TestCase):
  def row(self,target):return {'target':target,'position_ok':True}

  def test_less_wait_is_rejected_if_it_adds_premature_or_wrong_slot(self):
    rows=[self.row([0,20,4,1]),self.row([0,20,4,12])]
    report=paired_check(rows,[[0,20,4,19],[0,20,4,19]],[[0,20,4,0],[1,20,4,0]])
    self.assertIn('premature',report['failures'])
    self.assertIn('wrong_slot_n',report['failures'])

  def test_common_correct_slot_spatial_denominator_is_paired(self):
    rows=[self.row([0,20,4,1]),self.row([0,20,14,1])]
    report=paired_check(rows,[[0,20,4,1],[1,20,14,1]],[[0,20,6,1],[0,20,14,1]])
    self.assertEqual(report['common_correct_slot_n'],1)
    self.assertIn('common_correct_slot_l1',report['failures'])

  def test_unknown_label_not_scored_and_censor_not_exact_position(self):
    m=metrics([self.row([-1,0,0,20])],[[0,20,4,20]])
    self.assertIsNone(m['position_l1'])
    self.assertEqual(m['slot_n'],0)

  def test_missing_predictions_and_duplicate_keys_fail_closed(self):
    r={'split':'validation','episode':'a','anchor':10,'indices':[1,2,3,10],
      'mode':'dense','target':[0,20,4,1],'position_ok':True,'original_prediction':[0,20,4,19]}
    with self.assertRaises(ValueError):assess_views([r],[],split='validation')
    with self.assertRaises(ValueError):assess_views([r,r],[[0,20,4,0]]*2,split='validation')

  def test_empty_assessment_cannot_pass(self):
    self.assertFalse(assess_views([],[],split='validation')['passed'])


if __name__=='__main__':unittest.main()
