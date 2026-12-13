import unittest
from ios.bbd_replay_protocol import replay_plan
from ios.extract_bbd_states import exact_pts_expression
from ios.bbd_cycle_annotation import advance,annotate_cycle


class ReplayProtocolTests(unittest.TestCase):
  def test_cycle_advance_preserves_real_queue_and_rejects_unavailable_card(self):
    c=(("cannon","the-log","musketeer","fireball"),("skeletons","ice-spirit","ice-golem","hog-rider"))
    self.assertIsNone(advance(c,"ice-spirit"))
    nxt=advance(c,"cannon")
    self.assertEqual(nxt[0],("skeletons","the-log","musketeer","fireball"))
    self.assertEqual(nxt[1],("ice-spirit","ice-golem","hog-rider","cannon"))
    self.assertEqual(c[0][0],"cannon")

  def test_cycle_never_guesses_next_from_unknown_initial_queue(self):
    cards=["skeletons","cannon","the-log","musketeer","fireball"]
    rows=[{"source_pts":t,"cards":cards.copy(),"card_correction":{"accepted":True},"errors":[],"valid":True}for t in (0.,.5)]
    rows.append({"source_pts":2.,"cards":[],"errors":["hand_or_next_ambiguous"],"card_correction":{
      "raw_cards":["ice-spirit","skeletons","the-log","musketeer","fireball"],"hand_costs":[1,2,4,4],"hand_cost_confidence":[1.]*4}})
    event={"is_bbd":True,"is_ability":False,"card":"cannon","video_t":1.}
    self.assertEqual(annotate_cycle(rows,[{}, {}, {}],[event],{c:i for i,c in enumerate(cards)}),0)
    self.assertNotIn("cycle_annotation",rows[2])

  def fixture(self):
    return {"rows":[{"valid":True,"source_pts":i*.5,"cards":["fireball","cannon","the-log","ice-golem","skeletons"]}for i in range(12)],
      "state":[{}for _ in range(12)],"battle":{"events":[{"is_bbd":True,"is_ability":False,"video_t":5.,"card":"cannon","x_view":8000,"y_view":20000}]},"verified_actions":[]}

  def test_every_eligible_frame_is_chronological_and_future_never_input(self):
    data=self.fixture()
    plan=replay_plan(data,{},[])
    self.assertEqual([p["anchor"]for p in plan],list(range(3,10)))
    for p in plan:
      self.assertTrue(all(data["rows"][i]["source_pts"]<=p["source_pts"]for i in p["indexes"]))
      self.assertFalse(p["position_ok"])
      self.assertFalse(p["target_verified"])

  def test_unknown_past_action_resets_history_not_noop(self):
    plan=replay_plan(self.fixture(),{},[2.])
    self.assertTrue(all(min(p["indexes"])>=5 for p in plan if p["source_pts"]>=2.))

  def test_long_observation_gap_resets_history(self):
    data=self.fixture()
    for i in (3,4,5,6):data["rows"][i]["valid"]=False
    self.assertTrue(all(min(p["indexes"])>=7 for p in replay_plan(data,{},[])if p["anchor"]>=7))

  def test_unknown_next_card_keeps_timing_but_no_slot_truth(self):
    data=self.fixture()
    data["battle"]["events"][0]["card"]="musketeer"
    self.assertTrue(all(p["target"][0]==-1 and not p["slot_known"]for p in replay_plan(data,{},[])))

  def test_exact_frame_expression_is_balanced(self):
    expression=exact_pts_expression([i*.5 for i in range(600)])
    depth=maximum=0
    for c in expression:
      if c=="(":depth+=1;maximum=max(maximum,depth)
      elif c==")":depth-=1
    self.assertEqual(depth,0)
    self.assertLess(maximum,15)


if __name__=="__main__":unittest.main()
