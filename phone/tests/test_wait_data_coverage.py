import unittest
from ios.audit_wait_data_coverage import summarize_events,summarize_records


class WaitDataCoverageTests(unittest.TestCase):
  def test_detection_absence_does_not_become_no_threat_truth(self):
    r={'event':'decision_tick','frame_id':1,'game_time':20,'elixir':10,
      'raw_candidate':{'delay':19,'history_steps':3},
      'candidate_rejected':'delay_above_live_bound','opponent_perception':{'policy_units':[]}}
    result=summarize_events([r])
    self.assertEqual(result['groups']['full_elixir']['delay_above_live_bound'],1)
    self.assertEqual(result['groups']['no_detected_opponent_units']['n'],1)
    self.assertIsNone(result['trace'][0]['observed_threat_ground_truth'])
    self.assertIsNone(result['trace'][0]['optimal_response_ground_truth'])

  def test_repeated_anchors_not_counted_as_unique(self):
    r={'cohort':'bbd','split':'train','mode':'chronological','episode':'a',
      'anchor':2,'target':[-1,0,0,1],'position_ok':False,'span':2.}
    result=summarize_records([r,r])['bbd/train/chronological']
    self.assertEqual(result['n'],2)
    self.assertEqual(result['unique_episode_anchor'],1)
    self.assertEqual(result['verified_slot_active'],0)
    self.assertEqual(result['verified_position_active'],0)


if __name__=='__main__':unittest.main()
