import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ios'))
from run_history_time_factorial import physical_features, metric_record, summarize


class HistoryTimeFactorialTests(unittest.TestCase):
  def row(self, mode, anchor=1, target=None, baseline=None):
    return {'episode': 'a', 'anchor': anchor, 'mode': mode,
      'target': [0,20,4,1] if target is None else target,
      'baseline_prediction': [0,20,4,15] if baseline is None else baseline,
      'slot_target_mask': True, 'position_target_mask': True}

  def test_neutral_preserves_validity_without_mutating_source(self):
    tf=np.array([[[1.,2.,1.],[0.,0.,0.]]])
    result=physical_features(tf,'neutral')
    self.assertTrue(np.array_equal(result[...,:2],np.zeros((1,2,2))))
    self.assertTrue(np.array_equal(tf[...,2],result[...,2]))
    self.assertEqual(tf[0,0,0],1.)

  def test_unverified_slot_never_enters_metrics(self):
    r=self.row('phone_irregular');r['slot_target_mask']=False;r['position_target_mask']=False
    rr=metric_record(r)
    self.assertEqual(rr['target'][0],-1)
    self.assertEqual(r['target'][0],0)
    self.assertFalse(rr['position_ok'])

  def test_less_false_wait_cannot_hide_more_early_play(self):
    rows=[self.row('phone_irregular',1),self.row('phone_irregular',2,target=[0,20,4,12])]
    report=summarize(rows,[[0,20,4,0],[0,20,4,0]])
    self.assertEqual(report['false_wait_reduction'],1)
    self.assertIn('phone_irregular:premature',report['failures'])

  def test_long_wait_engineering_gate_is_independent(self):
    rows=[self.row('phone_irregular',1,baseline=[0,20,4,5])]
    report=summarize(rows,[[0,20,4,12]],require_improvement=False)
    self.assertIn('phone_irregular:long_wait_n',report['failures'])
    self.assertEqual(report['groups']['phone_irregular']['long_wait_by_target']['near']['candidate'],1)

  def test_duplicates_or_missing_pairs_cannot_pass(self):
    r=self.row('phone_irregular')
    with self.assertRaises(ValueError):summarize([r,r],[[0,20,4,0]]*2)
    with self.assertRaises(ValueError):summarize([r],[])
    self.assertFalse(summarize([],[])['passed'])

  def test_dense_identical_required(self):
    r=self.row('dense')
    report=summarize([r],[[0,20,4,0]],require_improvement=False)
    self.assertIn('dense:native_not_identical',report['failures'])


if __name__=='__main__':unittest.main()
