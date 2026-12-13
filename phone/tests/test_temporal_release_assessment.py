import copy
import unittest
from ios.assess_temporal_release import assess


class TemporalReleaseTests(unittest.TestCase):
  def fixture(self):
    metrics={'false_wait':.5,'premature_play':.1,'position_l1':3.}
    arm={'chosen_step':1,'history':[{'step':1,'validation_gate_failures':[]}],
      'comparison':{'author/test':{'original':metrics,'adapted':copy.deepcopy(metrics)}}}
    integration={'source_params_unchanged':True,'checks':[{'all_heads_argmax_equal':True,'maximum_error':0.}]*2}
    return arm,integration

  def test_regression_is_not_hidden_by_other_improvements(self):
    arm,integration=self.fixture()
    arm['comparison']['author/test']['adapted'].update(false_wait=0.,position_l1=3.1)
    result=assess(arm,integration)
    self.assertFalse(result['offline_nonregression_passed'])
    self.assertEqual(result['failures'][0]['metric'],'position_l1')

  def test_missing_metric_and_integrity_fail_closed(self):
    arm,integration=self.fixture()
    arm['comparison']['author/test']['adapted']['false_wait']=None
    integration['source_params_unchanged']=False
    self.assertEqual(len(assess(arm,integration)['failures']),2)

  def test_passing_offline_audit_never_grants_deployment_authority(self):
    result=assess(*self.fixture())
    self.assertTrue(result['offline_nonregression_passed'])
    self.assertFalse(result['deploy_authorized_by_this_audit'])


if __name__=='__main__':unittest.main()
