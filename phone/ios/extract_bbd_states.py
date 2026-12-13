"""Offline actual-PTS video perception; unknown/rejected states are retained.

No device imports/connections, no inferred hand order or fabricated frames.
JSON supplies event supervision, never supplies hand/elixir/unit predictions.
"""
import argparse
import base64
import contextlib
import hashlib
import io
import json
import lzma
import math
import os
import queue
import re
import socket
import subprocess
import threading
import time
from pathlib import Path


def offline_filter_units(state, *, idx2unit):
  """Explicit offline finite/bounds validation, without cloud helper imports."""
  cleaned, rejected = [], []
  towers = {"king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower"}
  for unit in state["unit_infos"]:
    xy = unit.get("xy")
    name = idx2unit.get(unit.get("cls"), "unknown")
    finite = xy is not None and len(xy) == 2 and all(math.isfinite(float(v)) for v in xy)
    if not finite:
      if name in towers:
        raise ValueError("nonfinite tower position")
      rejected.append(name)
    elif name not in towers and not (0 <= xy[0] < 18 and 0 <= xy[1] < 32):
      rejected.append(name)
    else:
      cleaned.append(dict(unit))
  return {**state, "unit_infos": cleaned}, {"excluded_classes": rejected, "count": len(rejected)}


def pq2020_bgr_to_srgb(frame, sdr_white_nits=203.0):
  """ST2084 EOTF, BT.2020->709, SDR white (default 203 nit), sRGB OETF.

  The 2026-11-07 iPhone screen recording maps the game's SDR white to ~100
  nits (fitted against live MJPEG UI pixels); pass it explicitly there.

  Input is full-range BGR48 PQ, not an SDR 8bit brightness adjustment.
  Highlights above reference SDR white are explicitly clipped.
  """
  import numpy as np
  signal = frame.astype(np.float32) / 65535
  power = signal ** (1 / 78.84375)
  linear = (np.maximum(power - .8359375, 0) / np.maximum(18.8515625 - 18.6875 * power, 1e-8)) ** (1 / .1593017578125)
  rgb = linear[..., ::-1] * (10000 / sdr_white_nits)
  matrix = np.asarray([[1.660491, -.587641, -.072850], [-.124550, 1.132900, -.008349], [-.018151, -.100579, 1.118730]], np.float32)
  rgb = np.clip(rgb @ matrix.T, 0, 1)
  rgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - .055)
  return np.rint(rgb[..., ::-1] * 255).astype(np.uint8)


def exact_pts_expression(stamps):
  # ffmpeg's expression recursion limit rejects a left-deep 300-term sum.
  terms=[f"between(t\\,{p-.00001:.6f}\\,{p+.00001:.6f})"for p in stamps]
  if not terms:raise ValueError("empty exact PTS selection")
  while len(terms)>1:
    terms=["("+"+".join(terms[i:i+2])+")"for i in range(0,len(terms),2)]
  return terms[0]


def video_frames(path, start, duration, limit=None, fps=5, exact_pts=None, sdr_white_nits=203.0):
  import numpy as np
  # select retains the real source frame and showinfo exposes its actual PTS.
  select=(exact_pts_expression(exact_pts)
    if exact_pts else f"isnan(prev_selected_t)+gte(t-prev_selected_t\\,{1/fps-.001})")
  command = ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "info", "-ss", str(start),
    "-t",str(duration),"-copyts", "-i", str(path), "-an", "-vf",
    f"select={select},scale=645:1398,showinfo",
    "-vsync", "0"]
  if limit:
    command += ["-frames:v", str(limit)]
  command += ["-pix_fmt", "bgr48le", "-f", "rawvideo", "pipe:1"]
  process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
  stamps, errors = queue.Queue(), []
  def read_stderr():
    for line in iter(process.stderr.readline, b""):
      line = line.decode(errors="replace")
      match = re.search(r"pts_time:([\d.eE+-]+)", line)
      if match:
        stamps.put(float(match.group(1)))
      errors.append(line)
      if len(errors) > 30:
        errors.pop(0)
    stamps.put(None)
  thread = threading.Thread(target=read_stderr, daemon=True)
  thread.start()
  size = 645 * 1398 * 3 * 2
  try:
    while True:
      blob = bytearray()
      while len(blob) < size:
        chunk = process.stdout.read(size-len(blob))
        if not chunk:
          break
        blob.extend(chunk)
      if not blob:
        break
      if len(blob) != size:
        raise ValueError("truncated decoded frame")
      pts = stamps.get(timeout=30)
      if pts is None or not start-.1 <= pts <= start+duration+.2:
        raise ValueError(f"invalid absolute source PTS: {pts}")
      yield pts, pq2020_bgr_to_srgb(np.frombuffer(blob, dtype="<u2").reshape(1398, 645, 3), sdr_white_nits)
    if process.wait() != 0:
      raise RuntimeError("".join(errors))
  finally:
    if process.poll() is None:
      # SIGKILL: ffmpeg defers SIGTERM while blocked writing to a full pipe,
      # which deadlocked wait() when the consumer stopped early (2026-11-07).
      process.kill()
    process.wait()
    thread.join(timeout=5)
    process.stdout.close()
    if not thread.is_alive():
      process.stderr.close()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--limit-per-battle", type=int)
  parser.add_argument("--battle-limit", type=int, default=5)
  parser.add_argument("--battle-start-index", type=int, default=0)
  parser.add_argument("--start-offset", type=float, default=0)
  parser.add_argument("--vision-worker", type=Path)
  parser.add_argument("--sample-fps", type=float, default=2)
  args = parser.parse_args()
  if args.output_dir.exists():
    raise FileExistsError("choose a fresh output directory")
  args.output_dir.mkdir(parents=True)
  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry",
    MPLCONFIGDIR="/private/tmp/katacr-temporal-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)
  def no_network(*a, **k):
    raise OSError("offline extraction forbids network and device connections")
  socket.socket.connect = no_network
  socket.create_connection = no_network
  socket.getaddrinfo = no_network
  import numpy as np
  import cv2
  from offline_bbd_runtime import load_shadow
  shadow = load_shadow(args.output_dir)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.constants.label_list import idx2unit
  from katacr.policy.perceptron.utils import pixel2cell
  source = Path("/Users/leyanwang/Downloads/battle_of_BBD_aligned.json")
  blob = source.read_bytes()
  battles = sorted(json.loads(blob)["battles"], key=lambda b: b["video"]["start_s"])
  summaries = []
  started = time.monotonic()
  with (args.output_dir / "perception.log").open("x") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
    with shadow.KataCRRuntimePatches(shadow.DEFAULT_CHECKPOINT_ROOT, shadow.DEFAULT_PADDLEOCR_ROOT):
      from katacr.policy.perceptron.sar_builder import SARBuilder
      sar = SARBuilder(verbose=False)
      device = shadow.configure_sar_runtime(sar, "mps")
      vision = None
      if args.vision_worker:
        from katacr.build_dataset.utils.split_part import extract_bbox
        vision = subprocess.Popen([str(args.vision_worker)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        def recognize_crop(image):
          image = cv2.resize(image, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
          ok, encoded = cv2.imencode(".png", image)
          if not ok:
            raise ValueError("OCR crop encoding failed")
          vision.stdin.write(json.dumps([base64.b64encode(encoded).decode()])+"\n")
          vision.stdin.flush()
          result = json.loads(vision.stdout.readline())
          return result[0] if result else []
        def timer_vision(image, **kwargs):
          records = recognize_crop(image)
          sar.offline_timer_records = records
          text = " ".join(r["text"] for r in records if r["confidence"] >= .8).lower()
          match = re.search(r"(\d)\s*[:：•·.]\s*(\d\d)", text)
          if not match or not ("left" in text or "over" in text):
            return float("inf")
          remaining = int(match.group(1))*60+int(match.group(2))
          return (300 if "over" in text else 180)-remaining
        def elixir_vision(image, **kwargs):
          crop = extract_bbox(image, *shadow.IOS_ELIXIR_BBOX)
          records = recognize_crop(crop)
          sar.offline_elixir_records = records
          for record in sorted(records, key=lambda r: -r["confidence"]):
            if record["confidence"] >= .85 and record["text"].strip().isdigit() and 0 <= int(record["text"].strip()) <= 10:
              return int(record["text"].strip())
          return None
        sar.visual_fusion.ocr.process_part1 = timer_vision
        # Vision missed isolated elixir glyphs in paired smoke test. Keep the
        # existing Paddle single-line recognizer rather than silently filling.
        device["offline_ocr"] = "Vision timer (confidence gated), original Paddle elixir; no hand/unit override"
      for battle in battles[args.battle_start_index:args.battle_start_index+args.battle_limit]:
        sar.reset()
        states, rows = [], []
        start = battle["video"]["start_s"]
        # Last annotated play is not a trusted end-of-battle marker. Stop there.
        duration = max(e["t_sec"] for e in battle["events"]) + 1
        for frame_index, (pts, frame) in enumerate(video_frames(Path("/Users/leyanwang/Downloads/battle_of_BBD.MP4"), start+args.start_offset, duration-args.start_offset, args.limit_per_battle, args.sample_fps)):
          tick_start = time.monotonic()
          row = {"battle_tag": battle["battle_tag"], "index": frame_index, "source_pts": pts,
            "replay_seconds_aligned": pts-start, "valid": False, "errors": []}
          state = None
          try:
            info = sar.visual_fusion.process(frame)
            correction = info["card_correction"]
            timer = info.get("time")
            boxes=info["arena"].get_data()
            if boxes.ndim!=2 or boxes.shape[-1]!=8:
              raise ValueError("untracked detection layout: refusing to fabricate tracker IDs")
            row.update(cards=info["cards"], elixir=info["elixir"], card_correction=correction,
              timer_ocr=float(timer) if math.isfinite(float(timer)) else None,
              timer_residual=(float(timer)-(pts-start)) if math.isfinite(float(timer)) else None,
              detections=sar.visual_fusion.yolo.__class__.__name__,
              body_detections=[{"track_id": int(b[4]), "confidence": float(b[5]), "name": idx2unit[int(b[6])],
                "bel": int(b[7]), "xy": pixel2cell(np.asarray(b[:4]).reshape(2, 2).mean(0)).tolist()}
                for b in boxes if idx2unit[int(b[6])]not in {"bar","bar-level","tower-bar","king-tower-bar","dagger-duchess-tower-bar","skeleton-king-bar"}])
            if vision:
              row.update(timer_ocr_evidence=getattr(sar, "offline_timer_records", []),
                elixir_ocr_evidence="original Paddle classifier, no per-character confidence exposed")
            # Use only visual state; never seed hand/units using future JSON.
            sar.state_builder.update(info, set())
            state, filtered = offline_filter_units(sar.state_builder.get_state(verbose=False), idx2unit=idx2unit)
            for unit in state["unit_infos"]:
              unit.pop("body", None)  # not a policy feature; avoid redundant crops
              for bar_key in ("bar1","bar2"):
                if unit.get(bar_key) is not None:
                  unit[bar_key]=unit[bar_key].copy()
            row.update(unit_filter=filtered, units=len(state["unit_infos"]),
              bars=sum(u.get("bar1") is not None for u in state["unit_infos"]),
              units_summary=[{"cls": u["cls"], "name": idx2unit.get(u["cls"], "unknown"),
                "bel": u["bel"], "xy": np.asarray(u["xy"]).tolist()} for u in state["unit_infos"]])
            if not correction.get("accepted"):
              row["errors"].append("hand_or_next_ambiguous")
            if info["elixir"] is None or not 0 <= info["elixir"] <= 10:
              row["errors"].append("elixir_unknown")
            if row["timer_residual"] is None or abs(row["timer_residual"]) > 1.5:
              row["errors"].append("timer_alignment_unverified")
            row["valid"] = not row["errors"]
          except Exception as error:
            row["errors"].append(type(error).__name__+": "+str(error))
          states.append(state)
          row["perception_seconds"] = time.monotonic()-tick_start
          rows.append(row)
          if frame_index % 100 == 0:
            cv2.imwrite(str(args.output_dir / f'{battle["battle_tag"]}_{frame_index:05d}.jpg'), frame)
            log.flush()
            print(json.dumps({"battle": battle["battle_tag"], "frames": len(rows),
              "valid": sum(r["valid"] for r in rows), "elapsed": time.monotonic()-started}), file=__import__("sys").__stdout__, flush=True)
        data = {"state": states, "rows": rows, "battle": battle,
          "provenance": {"aligned_sha256": hashlib.sha256(blob).hexdigest(), "source_pts_used": True,
            "unknowns_not_filled": True, "quality": "machine_extracted_not_human_ground_truth"}}
        buffer = io.BytesIO()
        np.save(buffer, data, allow_pickle=True)
        replay_path = args.output_dir / (battle["battle_tag"]+".npy.xz")
        replay_path.write_bytes(lzma.compress(buffer.getvalue()))
        with (args.output_dir / (battle["battle_tag"]+".jsonl")).open("x") as target:
          for row in rows:
            target.write(json.dumps(row, default=lambda v: v.item() if hasattr(v, "item") else str(v))+"\n")
        summary = {"battle_tag": battle["battle_tag"], "frames": len(rows), "valid": sum(r["valid"] for r in rows),
          "state_path": str(replay_path), "sha256": hashlib.sha256(replay_path.read_bytes()).hexdigest(),
          "elapsed_seconds": time.monotonic()-started}
        summaries.append(summary)
        (args.output_dir / "summary.json").write_text(json.dumps({"phone_used": False, "device": device, "battles": summaries}, indent=2))
        print(json.dumps(summary), file=__import__("sys").__stdout__, flush=True)
      if vision:
        vision.stdin.close()
        vision.wait(timeout=10)


if __name__ == "__main__":
  main()
