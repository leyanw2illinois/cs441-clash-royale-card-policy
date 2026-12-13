import math
import io
import unittest
from pathlib import Path
from unittest.mock import patch

from ios.compile_bbd_training_data import verify_rotation,compile_episode,recover_clock_gaps
from ios.extract_bbd_states import offline_filter_units, pq2020_bgr_to_srgb,video_frames
from ios.summarize_bbd_event_timing import brackets


class BbdStateTrainingTests(unittest.TestCase):
  def test_next_roi_must_not_silently_change_four_hand_classifier_outputs(self):
    fixture=self.held_fixture()
    row=fixture["rows"][0]
    row.update(next_roi_annotation={"quality":"fixture"},
      original_card_correction={"raw_cards":["fireball","ice-golem","cannon","the-log","skeletons"]},
      card_correction={"accepted":True,"raw_cards":["fireball","ice-golem","musketeer","the-log","skeletons"]})
    result=compile_episode(fixture)
    self.assertFalse(result["rows"][0]["valid"])
    self.assertIn("next_roi_hand_preprocessing_mismatch",result["rows"][0]["errors"])
    self.assertFalse(result["rows"][0]["card_correction"]["accepted"])

  def test_timeline_annotation_is_bounded_and_preserves_other_errors(self):
    rows=[{"source_pts":i,"timer_residual":-.5,"timer_ocr":i,"segment_id":0,"errors":[],"valid":True} for i in range(3)]
    rows[1].update(timer_residual=None,timer_ocr=None,replay_seconds_aligned=1.,valid=False,
      errors=["timer_alignment_unverified","hand_or_next_ambiguous"])
    states=[{"time":i} for i in range(3)]
    self.assertEqual(recover_clock_gaps(rows,states,{"verified":True}),1)
    self.assertFalse(rows[1]["valid"])
    self.assertEqual(rows[1]["errors"],["hand_or_next_ambiguous"])
    self.assertEqual(states[1]["time"],1.)

  def test_timeline_annotation_never_crosses_resets_or_contradictory_ocr(self):
    for end_segment,middle_ocr in ((1,None),(0,99.)):
      rows=[{"source_pts":0.,"timer_residual":-.5,"segment_id":0},
        {"source_pts":1.,"timer_residual":None,"timer_ocr":middle_ocr,"replay_seconds_aligned":1.,
         "errors":["timer_alignment_unverified"],"segment_id":0},
        {"source_pts":2.,"timer_residual":-.5,"segment_id":end_segment}]
      self.assertEqual(recover_clock_gaps(rows,[{}, {}, {}],{"verified":True}),0)

  def test_spend_bracket_preserves_unknown_animation_frames(self):
    rows=[{"source_pts":1.,"elixir":8},{"source_pts":1.2,"elixir":None},{"source_pts":1.4,"elixir":4}]
    result=brackets(rows,1.1)
    self.assertEqual(len(result),1)
    self.assertTrue(result[0]["API_inside_bracket"])
    self.assertAlmostEqual(result[0]["width_seconds"],.4)
    self.assertIsNone(rows[1]["elixir"])

  def test_long_missing_ocr_interval_does_not_verify_spend(self):
    self.assertEqual(brackets([{"source_pts":1.,"elixir":8},{"source_pts":2.,"elixir":4}],1.2),[])

  def test_absolute_pts_duration_is_input_option_not_absolute_output_cutoff(self):
    class Process:
      stdout=io.BytesIO(bytes(645*1398*3*2))
      stderr=io.BytesIO(b"showinfo pts_time:333.666667\n")
      def wait(self): return 0
      def poll(self): return 0
    with patch("ios.extract_bbd_states.subprocess.Popen",return_value=Process())as launch:
      values=list(video_frames(Path("synthetic-unit-test.mp4"),333.652,3,limit=1,fps=2))
    self.assertEqual(len(values),1)
    self.assertAlmostEqual(values[0][0],333.666667)
    command=launch.call_args.args[0]
    self.assertLess(command.index("-t"),command.index("-i"))

  def test_globally_inconsistent_clock_never_becomes_training_state(self):
    fixture=self.held_fixture()
    for row in fixture["rows"]:
      row.pop("timer_residual",None)
    result=compile_episode(fixture)
    self.assertFalse(result["clock_alignment_audit"]["verified"])
    self.assertFalse(any(r["valid"]for r in result["rows"]))

  def test_impossible_elixir_drop_rejects_even_exact_card_rotation(self):
    event={"is_bbd":True,"is_ability":False,"video_t":2.5,"card":"cannon","x_view":8000,"y_view":20000}
    fixture=self.held_fixture([event])
    after=["musketeer","ice-golem","fireball","the-log","skeletons"]
    for row in fixture["rows"][:2]: row["elixir"]=9
    fixture["rows"][2].update(valid=True,cards=after,source_pts=3,elixir=0,errors=[])
    fixture["rows"].insert(3,{"valid":True,"cards":after.copy(),"source_pts":3.5,"elixir":0,"errors":[]})
    fixture["state"][2]={"cards":[6,2,1,4,5]}
    fixture["state"].insert(3,{"cards":[6,2,1,4,5]})
    self.assertFalse(compile_episode(fixture)["action_audit"][0]["accepted"])
    for row in fixture["rows"][:2]: row["elixir"]=5
    fixture["rows"][2]["elixir"]=2
    fixture["rows"][3]["elixir"]=2
    self.assertTrue(compile_episode(fixture)["action_audit"][0]["accepted"])

  def held_fixture(self,events=None):
    cards=["fireball","ice-golem","cannon","the-log","skeletons"]
    rows=[{"valid":True,"cards":cards.copy(),"source_pts":t,"errors":[]}for t in (1,2)]
    rows.append({"valid":False,"cards":["hog-rider"]*5,"source_pts":3,"errors":["hand_or_next_ambiguous"],
      "card_correction":{"raw_cards":["fireball","ice-golem","empty","the-log","skeletons"],
        "hand_costs":[2,3,2,1],"hand_cost_confidence":[.99,.1,.99,.99]}})
    states=[{"cards":[1,2,3,4,5]},{"cards":[1,2,3,4,5]},{"cards":[0]*5}]
    # Synthetic OCR-only rows test the clock gate without adding real or
    # trainable observations to these isolated annotation-rule fixtures.
    for i in range(20):
      rows.append({"valid":False,"source_pts":4+i,"errors":["fixture_no_state"],"timer_residual":-.5})
      states.append(None)
    return {"rows":rows,"state":states,
      "battle":{"events":events or []},"provenance":{}}

  def test_held_slot_annotation_needs_only_past_evidence(self):
    fixture=self.held_fixture()
    output=compile_episode(fixture)
    self.assertEqual(output["held_slot_annotations"],1)
    self.assertEqual(output["state"][2]["cards"],[1,2,3,4,5])
    self.assertFalse(fixture["rows"][2]["valid"])
    self.assertEqual(fixture["state"][2]["cards"],[0]*5)

  def test_past_deployment_prevents_stale_held_slot_carry(self):
    event={"is_bbd":True,"is_ability":False,"video_t":2.5,"card":"cannon","x_view":8000,"y_view":20000}
    self.assertEqual(compile_episode(self.held_fixture([event]))["held_slot_annotations"],0)

  def test_wrong_visible_cost_blocks_held_slot_recovery(self):
    fixture=self.held_fixture()
    fixture["rows"][2]["card_correction"]["hand_costs"][0]=4
    self.assertEqual(compile_episode(fixture)["held_slot_annotations"],0)

  def test_no_held_slot_carry_across_tracking_reset(self):
    fixture=self.held_fixture()
    fixture["rows"][2]["segment_id"]=1
    self.assertEqual(compile_episode(fixture)["held_slot_annotations"],0)

  def test_exact_observed_slot_rotation_only(self):
    before = ["fireball", "ice-golem", "cannon", "the-log", "skeletons"]
    after = ["musketeer", "ice-golem", "fireball", "the-log", "skeletons"]
    self.assertEqual(verify_rotation(before, after, "cannon"), 2)
    wrong = after.copy()
    wrong[3] = "hog-rider"
    self.assertIsNone(verify_rotation(before, wrong, "cannon"))
    self.assertIsNone(verify_rotation(before, after, "hog-rider"))
    self.assertIsNone(verify_rotation(["empty"]*5, after, "cannon"))

  def test_pq_black_and_reference_white(self):
    import numpy as np
    self.assertTrue(np.all(pq2020_bgr_to_srgb(np.zeros((1,1,3), np.uint16)) == 0))
    # ST2084 forward of 203 nits, independent scalar formula.
    luminance = (203/10000) ** .1593017578125
    signal = ((.8359375 + 18.8515625*luminance)/(1+18.6875*luminance)) ** 78.84375
    output = pq2020_bgr_to_srgb(np.full((1,1,3), round(signal*65535), np.uint16))
    self.assertTrue(np.all(output >= 254))
    self.assertTrue(np.max(output)-np.min(output) <= 1)

  def test_neutral_pq_ramp_is_monotonic(self):
    import numpy as np
    ramp = np.repeat(np.linspace(0,65535,32,dtype=np.uint16)[:,None,None],3,axis=-1)
    decoded = pq2020_bgr_to_srgb(ramp)
    self.assertTrue(np.all(np.diff(decoded[:,0,0].astype(int)) >= 0))

  def test_offline_filter_does_not_clamp_units(self):
    state = {"unit_infos": [{"cls":1,"xy":[-1,4]}, {"cls":2,"xy":[5,6]}]}
    clean, proof = offline_filter_units(state,idx2unit={1:"zappy",2:"musketeer"})
    self.assertEqual(len(clean["unit_infos"]),1)
    self.assertEqual(clean["unit_infos"][0]["xy"],[5,6])
    self.assertEqual(proof["count"],1)
    self.assertEqual(len(state["unit_infos"]),2)

  def test_nonfinite_true_tower_rejects_whole_frame(self):
    with self.assertRaises(ValueError):
      offline_filter_units({"unit_infos":[{"cls":1,"xy":[math.nan,1]}]},idx2unit={1:"king-tower"})


if __name__ == "__main__":
  unittest.main()
