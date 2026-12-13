import copy
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "ios"))
import training_camp_live as live


PRE = ["fireball","ice-spirit","cannon","the-log","skeletons"]
POST = ["hog-rider","fireball","cannon","the-log","skeletons"]


def fast_info():
  return {
    "time":11,"cards":list(POST),"elixir":10,
    "card_correction": {
      "schema":live.shadow.CARD_CORRECTION_SCHEMA,"accepted":True,"reason":"accepted",
      "cards":list(POST),"hand_costs":[4,3,2,1],
      "hand_cost_confidence":[.99]*4,"raw_empty_probability":[.001]*5,
      "hand_score_margin":8.0,"min_margin":2.0,"min_cost_confidence":.5,
    },
  }


class Client:
  def __init__(self): self.taps=[]
  def active_app(self): return {"bundleId":live.CLASH_ROYALE}
  def size_points(self): return 430.0,932.0
  def tap_points(self,x,y): self.taps.append((x,y))


class Source:
  def __init__(self): self.frame_id=1
  def read_fresh(self):
    self.frame_id+=1
    return types.SimpleNamespace(
      frame_id=self.frame_id,captured_monotonic=time.monotonic(),
      image=np.full((1280,576,3),self.frame_id,np.uint8),
    )


class TimedSource(Source):
  """Advance the polling clock before capture, keeping each new frame fresh."""
  def __init__(self,clock,delays):
    super().__init__()
    self.clock=clock
    self.delays=iter(delays)
  def read_fresh(self):
    self.clock.now+=next(self.delays,0.0)
    return super().read_fresh()


class Guard:
  def __init__(self): self.frames=[]; self.kinds=[]; self.timers=[]
  def validate(self,captured,timer):
    self.frames.append(captured.frame_id); self.kinds.append("fresh"); self.timers.append(timer)
    return {"frame_id":captured.frame_id,"timer":timer,"ratio":"2.22"}
  def validate_evidence(self,captured,timer):
    self.frames.append(captured.frame_id); self.kinds.append("evidence"); self.timers.append(timer)
    return {"frame_id":captured.frame_id,"timer":timer,"ratio":"2.22","freshness_required":False}


class Feedback:
  def __init__(self): self.calls=[]
  def record_executed_action(self,**values): self.calls.append(values); return 3


class Runtime:
  fast_hand_confirmation=True
  def __init__(self): self.fast_calls=0; self.full_calls=0
  def read_fast_hand(self,_image):
    self.fast_calls+=1
    return fast_info(),{"total_ms":20.0,"arena_updated":False}
  def process(self,captured):
    self.full_calls+=1
    return live.PerceptionTick(
      captured=captured,info={"time":11,"cards":list(POST),"elixir":10},
      state={},observed_action={},reward=0.0,detection_count=10,
      perception_ms=1.0,sar_ms=1.0,
    )
  def set_expected_hand(self,cards): self.expected_hand=list(cards)


class TestFastConfirmationExecution(unittest.TestCase):
  def execute(self,runtime,*,guard=None,client=None,source=None):
    client=Client() if client is None else client
    guard=Guard() if guard is None else guard
    source=Source() if source is None else source
    feedback=Feedback()
    with tempfile.TemporaryDirectory() as directory:
      loop=live.ResidentBattleLoop(
        client=client,source=source,runtime=runtime,feedback=feedback,guard=guard,
        modal_receipt_sha256="a"*64,episode_receipt_sha256="b"*64,
        output_dir=Path(directory),max_actions=1,max_seconds=5,
        decision_stride=1,allow_full_arena=False,minimum_action_interval=0,
      )
      tick=runtime.process(source.read_fresh())
      runtime.full_calls=0
      tick.info={"time":10,"cards":list(PRE),"elixir":10}
      pending=live.PendingAction({"slot":1,"x":3,"y":28,"delay":0},"ice-spirit",1,"c"*64)
      result=loop._execute(pending,tick,{"frame_id":tick.captured.frame_id,"timer":10,"ratio":"2.22"})
    return result,client,guard,feedback

  def test_two_fast_independent_rotation_reads_skip_full_and_keep_two_taps(self):
    runtime=Runtime()
    result,client,guard,feedback=self.execute(runtime)
    self.assertEqual(runtime.fast_calls,2)
    self.assertEqual(runtime.full_calls,0)
    self.assertEqual(len(client.taps),2)
    self.assertEqual(len(feedback.calls),1)
    self.assertTrue(result["placement_confirmed"])
    self.assertTrue(result["fast_hand_confirmation_used"])
    self.assertEqual([row["stable_confirmation_frames"] for row in result["verification"]],[1,2])
    self.assertEqual({row["verification_source"] for row in result["verification"]},{"fast_hand_rotation"})
    self.assertEqual(len(guard.frames),3)
    self.assertEqual(runtime.expected_hand,POST[1:])
    self.assertEqual(result["model_source_frame"]["game_time"],10)
    self.assertTrue(all(row["checks"]["exact_hand_rotation"] for row in result["verification"]))

  def test_disabled_or_non_boolean_option_retains_original_full_path(self):
    for value in (False,"true",1):
      with self.subTest(value=value):
        runtime=Runtime()
        runtime.fast_hand_confirmation=value
        result,_client,_guard,_feedback=self.execute(runtime)
        self.assertEqual(runtime.fast_calls,0)
        self.assertEqual(runtime.full_calls,2)
        self.assertNotIn("fast_hand_confirmation_used",result)

  def test_two_independent_fresh_frames_at_2_1_seconds_confirm_without_full_fallback(self):
    clock=types.SimpleNamespace(now=0.0)
    runtime=Runtime()
    # Initial model frame and between-tap frame precede the confirmation wait.
    source=TimedSource(clock,[0.0,0.0,1.8,.3])
    with mock.patch.object(live.time,"perf_counter",side_effect=lambda:clock.now), \
         mock.patch.object(live.time,"monotonic",side_effect=lambda:clock.now):
      result,_client,guard,feedback=self.execute(runtime,source=source)
    self.assertEqual(runtime.fast_calls,2)
    self.assertEqual(runtime.full_calls,0)
    self.assertTrue(result["fast_hand_confirmation_used"])
    self.assertAlmostEqual(result["fast_hand_verification_ms"],2100.0)
    self.assertEqual(len(guard.frames),3)
    self.assertEqual(len(feedback.calls),1)
    self.assertEqual([row["stable_confirmation_frames"] for row in result["verification"]],[1,2])
    self.assertTrue(all(row["fast_hand_evidence"]["independent"] and
                        row["fast_hand_evidence"]["fresh"] and
                        all(row["fast_hand_evidence"]["checks"].values())
                        for row in result["verification"]))

  def test_second_frame_at_2_6_seconds_now_confirms_2026_10_15_case(self):
    # Real force9 run: the card flip hid the hand ~2 s, the second exact
    # rotation read landed just after the former 2.5 s cutoff, and the play
    # (which the game had accepted) was reported as unconfirmed.
    clock=types.SimpleNamespace(now=0.0)
    runtime=Runtime()
    source=TimedSource(clock,[0.0,0.0,1.8,.8])
    with mock.patch.object(live.time,"perf_counter",side_effect=lambda:clock.now), \
         mock.patch.object(live.time,"monotonic",side_effect=lambda:clock.now):
      result,_client,guard,feedback=self.execute(runtime,source=source)
    self.assertEqual(runtime.full_calls,0)
    self.assertTrue(result["placement_confirmed"])
    self.assertTrue(result["fast_hand_confirmation_used"])
    self.assertEqual(len(feedback.calls),1)
    self.assertEqual(guard.kinds,["fresh","evidence","evidence"])

  def test_second_independent_frame_after_window_still_needs_full_fallback(self):
    clock=types.SimpleNamespace(now=0.0)
    runtime=Runtime()
    source=TimedSource(clock,[0.0,0.0,3.3,.8])
    with mock.patch.object(live.time,"perf_counter",side_effect=lambda:clock.now), \
         mock.patch.object(live.time,"monotonic",side_effect=lambda:clock.now):
      result,_client,_guard,_feedback=self.execute(runtime,source=source)
    self.assertEqual(runtime.fast_calls,2)
    self.assertEqual(runtime.full_calls,2)
    self.assertFalse(result["fast_hand_confirmation_used"])
    self.assertAlmostEqual(result["fast_hand_verification_ms"],4100.0)
    second=result["verification"][1]
    self.assertEqual(second["stable_confirmation_frames"],2)
    self.assertTrue(second["fast_hand_evidence"]["fresh"])
    self.assertTrue(all(second["fast_hand_evidence"]["checks"].values()))
    self.assertFalse(second["verification_usable"])
    self.assertEqual(second["fast_hand_evidence"]["reason"],"fast_confirmation_deadline")

  def test_timely_capture_with_late_processing_preserves_complete_fresh_proof(self):
    clock=types.SimpleNamespace(now=0.0)
    runtime=Runtime()
    original=runtime.read_fast_hand
    def process(image):
      result=original(image)
      if runtime.fast_calls==2:clock.now+=.4
      return result
    runtime.read_fast_hand=process
    source=TimedSource(clock,[0.0,0.0,3.3,.5])
    with mock.patch.object(live.time,"perf_counter",side_effect=lambda:clock.now), \
         mock.patch.object(live.time,"monotonic",side_effect=lambda:clock.now):
      result,_client,_guard,_feedback=self.execute(runtime,source=source)
    self.assertEqual(runtime.full_calls,0)
    self.assertTrue(result["placement_confirmed"])
    proof=result["verification"][-1]["fast_hand_evidence"]
    self.assertTrue(proof["fresh"])
    self.assertEqual(proof["stable_confirmation_frames"],2)
    self.assertTrue(proof["captured_before_deadline"])
    self.assertTrue(proof["processed_after_deadline"])

  def test_expired_unproved_fast_read_uses_original_full_fallback(self):
    clock=types.SimpleNamespace(now=0.0)
    runtime=Runtime()
    def unproved(_image):
      runtime.fast_calls+=1
      clock.now+=4.1
      info=fast_info()
      info["card_correction"]["cards"][1]="hog-rider"
      info["hand_art_similarity"]=[.01,.999,.999,.999]
      return info,{"total_ms":4100.0}
    runtime.read_fast_hand=unproved
    with mock.patch.object(live.time,"perf_counter",side_effect=lambda:clock.now):
      result,_client,_guard,_feedback=self.execute(runtime)
    self.assertEqual(runtime.fast_calls,1)
    self.assertEqual(runtime.full_calls,2)
    self.assertFalse(result["fast_hand_confirmation_used"])
    self.assertFalse(result["verification"][0]["verification_usable"])
    self.assertEqual(result["verification"][0]["fast_hand_evidence"]["reason"],"fast_confirmation_deadline")
    self.assertEqual([row["verification_source"] for row in result["verification"]],
                     ["fast_hand_rotation","full_ready","full_ready"])
    self.assertGreaterEqual(result["verification_ms"],result["fast_hand_verification_ms"])

  def test_original_episode_guard_rejection_stops_fast_confirmation(self):
    class RejectResultGuard(Guard):
      def validate_evidence(self,captured,timer):
        if len(self.frames)==1:
          raise live.LiveGateRejected("Training Camp result overlay detected")
        return super().validate_evidence(captured,timer)
    runtime=Runtime()
    with self.assertRaisesRegex(live.LiveGateRejected,"result overlay"):
      self.execute(runtime,guard=RejectResultGuard())
    self.assertEqual(runtime.fast_calls,1)
    self.assertEqual(runtime.full_calls,0)

  def test_single_valid_fast_frame_is_not_success_and_needs_full_fallback(self):
    clock=types.SimpleNamespace(now=0.0)
    runtime=Runtime()
    def single(_image):
      runtime.fast_calls+=1
      clock.now+=4.1
      return fast_info(),{"total_ms":4100.0}
    runtime.read_fast_hand=single
    with mock.patch.object(live.time,"perf_counter",side_effect=lambda:clock.now):
      result,_client,_guard,feedback=self.execute(runtime)
    self.assertEqual(result["verification"][0]["stable_confirmation_frames"],1)
    self.assertFalse(result["verification"][0]["verification_usable"])
    self.assertFalse(result["fast_hand_confirmation_used"])
    self.assertEqual(runtime.full_calls,2)
    self.assertEqual(len(feedback.calls),1)

  def test_foreground_change_during_fast_read_stops_before_success(self):
    class ChangingClient(Client):
      def __init__(self): super().__init__(); self.foreground_checks=0
      def active_app(self):
        self.foreground_checks+=1
        return {"bundleId":live.CLASH_ROYALE if self.foreground_checks<5 else "com.apple.springboard"}
    runtime,client=Runtime(),ChangingClient()
    with self.assertRaisesRegex(live.LiveGateRejected,"not foreground"):
      self.execute(runtime,client=client)
    self.assertEqual(runtime.fast_calls,1)
    self.assertEqual(runtime.full_calls,0)
    self.assertEqual(len(client.taps),2)

  def test_unreadable_timer_still_checks_episode_and_falls_back_without_guessing(self):
    clock=types.SimpleNamespace(now=0.0)
    runtime=Runtime()
    def unreadable(_image):
      runtime.fast_calls+=1
      clock.now+=4.1
      info=fast_info()
      info["time"]=float("inf")
      return info,{"total_ms":4100.0}
    runtime.read_fast_hand=unreadable
    with mock.patch.object(live.time,"perf_counter",side_effect=lambda:clock.now):
      result,_client,guard,_feedback=self.execute(runtime)
    self.assertEqual(runtime.full_calls,2)
    self.assertEqual(len(guard.frames),4)
    self.assertFalse(result["verification"][0]["verification_usable"])
    # An unreadable timer is not replaced by an older value; the frame still
    # passes through every other evidence-frame screen check.
    self.assertEqual(result["verification"][0]["timer_source"],"unreadable_timer_not_compared")
    self.assertEqual(guard.kinds,["fresh","evidence","evidence","evidence"])
    self.assertEqual(guard.timers,[None,None,11,11])


if __name__=="__main__":
  unittest.main()
