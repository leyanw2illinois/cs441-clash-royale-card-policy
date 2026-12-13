"""Offline replay of a live placement confirmation on its raw MJPEG recording.

Re-runs the real ``ResidentBattleLoop._execute`` (two no-op taps, real
perception, real guard and verified deck cycle) against the frames recorded
by the read-only recorder during the 2026-10-15 Training Camp force9 run,
action_002 (Musketeer, slot 1, cell (9,18)).  The game accepted that play,
but the controller reported "did not confirm" and stopped.

A simulated clock replaces ``time.monotonic``/``perf_counter``: each model
call advances it by its measured offline duration times ``--speed-factor``
(live perception was ~2.4x slower than offline), taps advance it by the live
tap durations, and ``read_fresh`` returns the newest recorded frame whose
host-arrival time is <= the simulated clock.  No WDA, phone or network.

Run once with ``--ios-dir`` pointing at a module tree (current code or the
original sources) per process; outputs go to a fresh ``--output-dir``.
"""
import argparse
import importlib
import json
import os
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

REAL_PERF = time.perf_counter
REAL_MONO = time.monotonic

REC = Path("/Users/leyanwang/tools/KataCR-phone-data/20261015-force9-session03")
RUN = Path(__file__).resolve().parent / "test_out/training_camp_force9_20261015_run"
PRE_CARDS = ["skeletons", "musketeer", "the-log", "fireball", "ice-golem"]
ACTION = {"slot": 1, "x": 9, "y": 18, "delay": 0}
TAP_SECONDS = (0.3327, 0.3605)          # live tap1_ms / tap2_ms of this action
# Live source_frame_to_place_ms was 1783 ms; minus both taps this places the
# simulated second tap at the live moment relative to the recorded frames.
LIVE_DECISION_LATENCY = 1.7833 - sum(TAP_SECONDS)
# Live fast loop: 6 reads in 2843 ms with 2565 ms inside read_fast_hand, i.e.
# ~46 ms per read of WDA foreground checks and guard work.
LIVE_READ_OVERHEAD = (2843.4 - 2565.0) / 6 / 1000.0


class SimClock:
  def __init__(self, now): self.now = float(now)
  def __call__(self): return self.now


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--ios-dir", type=Path, required=True)
  parser.add_argument("--speed-factor", type=float, default=1.0)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--decision-latency", type=float, default=LIVE_DECISION_LATENCY)
  parser.add_argument("--read-overhead", type=float, default=LIVE_READ_OVERHEAD)
  args = parser.parse_args()
  if args.output_dir.exists():
    raise FileExistsError("fresh output directory required")
  args.output_dir.mkdir(parents=True)
  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry",
                    MPLCONFIGDIR="/private/tmp/katacr-replay-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)

  def no_network(*_a, **_k):
    raise OSError("offline replay forbids device/network access")
  socket.socket.connect = no_network
  socket.create_connection = no_network
  sys.dont_write_bytecode = True
  sys.path.insert(0, str(args.ios_dir.resolve()))
  import cv2
  import numpy as np
  live = importlib.import_module("training_camp_live")
  assert Path(live.__file__).resolve().parent == args.ios_dir.resolve(), live.__file__

  summary = json.loads((REC / "summary.json").read_text())
  offset = summary["wall_time_start_ns"] / 1e9 - summary["monotonic_start_ns"] / 1e9
  rows = [json.loads(line) for line in (REC / "frames.jsonl").open()]
  arrivals = [r["arrival_monotonic_ns"] / 1e9 for r in rows]
  mjpeg = (REC / "frames.mjpeg").open("rb")

  def decode(index):
    mjpeg.seek(rows[index]["offset"])
    return cv2.imdecode(np.frombuffer(mjpeg.read(rows[index]["bytes"]), np.uint8), cv2.IMREAD_COLOR)

  result = json.loads((RUN / "action_002/result.json").read_text())
  source_wall = datetime.fromisoformat(result["model_source_frame"]["captured_at"]).timestamp()
  tick_index = min(range(len(rows)), key=lambda i: abs(arrivals[i] - (source_wall - offset)))

  class Frame:
    def __init__(self, index):
      self.frame_id = index
      self.image = decode(index)
      self.captured_monotonic = arrivals[index]
      self.capture_ms = 0.0

  clock = SimClock(arrivals[tick_index] + args.decision_latency)
  timeline = []

  class Source:
    def __init__(self): self.last = tick_index
    def read_fresh(self):
      nxt = self.last + 1
      if nxt >= len(rows):
        raise TimeoutError("recording ended")
      if arrivals[nxt] > clock.now:
        clock.now = arrivals[nxt]
      newest = max(i for i in range(nxt, len(rows)) if arrivals[i] <= clock.now)
      self.last = newest
      timeline.append({"read_at": clock.now, "frame": newest, "age_at_read": clock.now - arrivals[newest]})
      return Frame(newest)

  class Client:
    def __init__(self): self.taps = []
    def active_app(self):
      clock.now += args.read_overhead / 2   # two foreground checks per read
      return {"bundleId": live.CLASH_ROYALE}
    def size_points(self): return 430.0, 932.0
    def tap_points(self, x, y):
      clock.now += TAP_SECONDS[len(self.taps) % 2]
      self.taps.append((x, y))

  with live.LiveModelRuntime(
    source_root=live.DEFAULT_SOURCE_ROOT, checkpoint_root=live.DEFAULT_CHECKPOINT_ROOT,
    paddleocr_root=live.DEFAULT_PADDLEOCR_ROOT,
    policy_dir=live.DEFAULT_CHECKPOINT_ROOT / live.DEFAULT_POLICY_RELATIVE, policy_epoch=3, rtg=3.0,
    torch_device="auto", decision_stride=1, fast_hand_confirmation=True,
  ) as runtime:
    # Warm models outside the simulated clock, then start a clean episode
    # seeded from the frames leading up to the decision.
    warm = Frame(tick_index - 30)
    for _ in range(2):
      runtime.process(warm)
      runtime.read_fast_hand(warm.image)
    runtime.reset_episode(episode_id="offline-replay-force9-action002")
    tick = None
    for index in range(tick_index - 12, tick_index + 1, 3):
      try:
        candidate = runtime.process(Frame(index))
      except live.LiveGateRejected as error:
        candidate = None
        timeline.append({"seed_rejected": index, "reason": str(error)})
      if candidate is not None:
        tick = candidate
    if tick is None or list(tick.info["cards"]) != PRE_CARDS:
      raise SystemExit(f"decision frame does not show the live pre-play hand: {tick and tick.info['cards']}")
    runtime.append_observation(tick)   # the live loop appends before acting

    def timed(fn):
      def wrapper(*a, **k):
        started = REAL_PERF()
        try:
          return fn(*a, **k)
        finally:
          clock.now += (REAL_PERF() - started) * args.speed_factor
      return wrapper
    runtime.process = timed(runtime.process)
    runtime.read_fast_hand = timed(runtime.read_fast_hand)

    baseline = cv2.imread(str(RUN / "episode_ready.png"), cv2.IMREAD_COLOR)
    ratio = live.shadow.supported_ratio(baseline)
    result_proof = cv2.imread(str(live.DEFAULT_RESULT_PROOF), cv2.IMREAD_COLOR)
    live.time.monotonic = clock
    live.time.perf_counter = clock
    try:
      guard = live.BattleContinuityGuard(baseline, ratio, result_proof)
      # Live order: the decision frame is gated right after perception, then
      # policy/execution checks run before the first tap.
      decision_time = clock.now
      clock.now = arrivals[tick_index] + 0.8
      before_gate = guard.validate(tick.captured, int(tick.info["time"]))
      clock.now = decision_time
      loop = live.ResidentBattleLoop(
        client=Client(), source=Source(), runtime=runtime,
        feedback=live.ActualActionFeedback(runtime.aligner), guard=guard,
        modal_receipt_sha256="0" * 64, episode_receipt_sha256="0" * 64,
        output_dir=args.output_dir, max_actions=1, max_seconds=60, decision_stride=1,
        allow_full_arena=False, minimum_action_interval=0)
      pending = live.PendingAction(dict(ACTION), "musketeer", 4, "f" * 64)
      started_sim = clock.now
      try:
        executed = loop._execute(pending, tick, before_gate)
        outcome = {"confirmed": True, "verification_source": executed["verification"][-1].get("verification_source"),
                   "verification_frames": len(executed["verification"]),
                   "fast_hand_confirmation_used": executed.get("fast_hand_confirmation_used"),
                   "verified_deck_cycle": (executed.get("verified_deck_cycle") or {}).get("confirmation", {}).get("accepted")}
      except live.LiveGateRejected as error:
        outcome = {"confirmed": False, "stop_reason": str(error)}
      outcome["simulated_verification_seconds"] = clock.now - started_sim
    finally:
      live.time.monotonic = REAL_MONO
      live.time.perf_counter = REAL_PERF
  report = {"schema": "katacr.placement_confirmation_replay/v1", "phone_used": False,
            "ios_dir": str(args.ios_dir.resolve()), "module": live.__file__,
            "speed_factor": args.speed_factor, "recording": str(REC),
            "decision_latency": args.decision_latency, "read_overhead": args.read_overhead,
            "decision_frame": tick_index, "pre_cards": PRE_CARDS, "action": ACTION,
            "outcome": outcome, "reads": timeline}
  (args.output_dir / "replay.json").write_text(json.dumps(report, indent=2, default=str))
  print(json.dumps({"code": "original" if "oldtree" in report["module"] else "fixed",
                    "speed": args.speed_factor, "tap_shift": round(args.decision_latency - LIVE_DECISION_LATENCY, 2),
                    **{k: report["outcome"].get(k) for k in ("confirmed", "stop_reason", "verification_frames")},
                    "verify_s": round(report["outcome"]["simulated_verification_seconds"], 2)}))


if __name__ == "__main__":
  main()
