import unittest
from ios.compare_elixir_release import release_delay,score
from ios.policy_execution_rules import author_full_elixir_release


class ElixirComparisonTests(unittest.TestCase):
  def row(self,**kwargs):
    r={'prediction':[0,20,3,19],'target':[1,20,14,10],'target_verified':True,
      'position_ok':True,'elixir':9,'card_cost':3,'episode':'a','event_time':20,'enemy_recent':True}
    r.update(kwargs)
    return r

  def test_ten_rule_matches_existing_rule_for_valid_integer_delays(self):
    for delay in range(21):
      for elixir in range(11):
        actual,_=author_full_elixir_release({'delay':delay},elixir,enabled=True)
        self.assertEqual(release_delay(delay,elixir,10),actual['delay'])

  def test_missing_or_invalid_elixir_never_forces(self):
    for elixir in (None,True,float('nan'),11,9.5,'10'):
      self.assertEqual(release_delay(19,elixir,9),19)

  def test_forcing_can_reduce_wait_but_add_premature_wrong_slot(self):
    row=self.row()
    before=score([row],None)
    after=score([row],9)
    self.assertEqual(before['delay_wait'],1)
    self.assertEqual(after['delay_wait'],0)
    self.assertEqual(after['new_ready_premature'],1)
    self.assertEqual(after['new_ready_wrong_slot'],1)
    self.assertEqual(row['prediction'],[0,20,3,19])

  def test_force_does_not_bypass_own_half_or_cost_proxy(self):
    rows=[self.row(prediction=[0,10,3,19]),self.row(card_cost=10)]
    result=score(rows,9)
    self.assertEqual(result['forced_windows'],2)
    self.assertEqual(result['proxy_gate_ready'],0)

  def test_unknown_labels_are_not_scored_as_wrong_or_correct(self):
    result=score([self.row(target_verified=False)],9)
    self.assertEqual(result['ready_unknown_slot_truth'],1)
    self.assertEqual(result.get('ready_verified_slot_n',0),0)


if __name__=='__main__':unittest.main()
