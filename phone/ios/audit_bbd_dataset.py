"""Read-only ingestion of five user video-aligned battles, no phone/model.

Alignment notes are claims to verify, not instructions to execute. Never runs
the supplied alignment script or overwrites Downloads. No guessed SAR state.
"""
import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections import Counter
from pathlib import Path


def sha256(path):
  value = hashlib.sha256()
  with path.open("rb") as source:
    for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
      value.update(chunk)
  return value.hexdigest()


def audit(root, output, extract_frames=False):
  if output.exists():
    raise FileExistsError("choose a fresh output directory")
  names = ["battle_of_BBD.json", "battle_of_BBD_aligned.json", "battle_of_BBD_aligned.csv", "battle_of_BBD.MP4"]
  original_hashes = {name: sha256(root / name) for name in names}
  raw = json.loads((root / names[0]).read_text(encoding="utf-8-sig"))
  aligned = json.loads((root / names[1]).read_text(encoding="utf-8-sig"))
  with (root / names[2]).open(encoding="utf-8-sig", newline="") as source:
    table = list(csv.DictReader(source))
  probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
    "format=duration:stream=codec_type,width,height,r_frame_rate,avg_frame_rate,duration", "-of", "json", str(root / names[3])]))
  video = next(s for s in probe["streams"] if s["codec_type"] == "video")
  duration = float(probe["format"]["duration"])
  raw_by_tag = {b["battle_tag"]: b for b in raw}
  battles = aligned["battles"]
  errors, normalized, summaries = [], [], []
  if len(raw_by_tag) != len(raw) or len({b["battle_tag"] for b in battles}) != len(battles):
    errors.append("duplicate battle tags")
  if set(raw_by_tag) != {b["battle_tag"] for b in battles}:
    errors.append("raw/aligned battle mismatch")
  csv_counts = Counter((r["battle_tag"], round(float(r["video_t"]), 3), r["card"], r["is_bbd"], r["is_ability"],
                        r["x_view"], r["y_view"], round(float(r["t_sec"]), 5)) for r in table)
  event_counts = Counter()
  deck = {"hog-rider", "ice-spirit", "skeletons", "the-log", "cannon", "musketeer", "ice-golem", "fireball"}
  for battle in sorted(battles, key=lambda b: b["video"]["start_s"]):
    tag = battle["battle_tag"]
    raw_battle = raw_by_tag[tag]
    for key, value in raw_battle.items():
      if key != "events" and battle.get(key) != value:
        errors.append(f"{tag}: changed original metadata {key}")
    if len(battle["events"]) != len(raw_battle["events"]):
      errors.append(f"{tag}: event count mismatch")
    start = float(battle["video"]["start_s"])
    flip = battle["video"]["bbd_side_in_replay"] == "top"
    times = []
    own = []
    for index, (event, original) in enumerate(zip(battle["events"], raw_battle["events"])):
      for key, value in original.items():
        if event.get(key) != value:
          errors.append(f"{tag}/{index}: original event field changed: {key}")
      stamp = float(event["video_t"])
      if not math.isfinite(stamp) or not 0 <= stamp <= duration:
        errors.append(f"{tag}/{index}: outside video")
      if abs(stamp - start - float(event["t_tick"]) / 20) > .00051:
        errors.append(f"{tag}/{index}: timestamp formula mismatch")
      if abs(float(event["t_sec"]) - float(event["t_tick"]) / 20) > .00001:
        errors.append(f"{tag}/{index}: tick/second mismatch")
      if event["is_bbd"] != (event["side"] == "team"):
        errors.append(f"{tag}/{index}: wrong perspective flag")
      if event["x"] is not None:
        expected_x = min(max(18000 - event["x"] if flip else event["x"], 0), 17999)
        expected_y = min(max(32000 - event["y"] if flip else event["y"], 0), 31999)
        if (event["x_view"], event["y_view"]) != (expected_x, expected_y):
          errors.append(f"{tag}/{index}: coordinate formula mismatch")
      event_counts.update([(tag, round(stamp, 3), event["card"] or "", str(event["is_bbd"]), str(event["is_ability"]),
        str(event["x_view"]) if event["x_view"] is not None else "",
        str(event["y_view"]) if event["y_view"] is not None else "", round(float(event["t_sec"]), 5))])
      times.append(stamp)
      if event["is_bbd"] and not event["is_ability"]:
        own.append(event)
      normalized.append({"battle_tag": tag, "source_event_index": index, "video_path": str(root / names[3]),
        "video_t_seconds": stamp, "replay_tick": event["t_tick"], "replay_seconds": event["t_sec"],
        "perspective": "own" if event["is_bbd"] else "opponent", "card": event["card"],
        "is_ability": event["is_ability"], "deployment_xy_cells_top_left":
          [event["x_view"] / 1000, event["y_view"] / 1000] if event["x_view"] is not None else None,
        "raw_xy": [event["x"], event["y"]], "rotation_180_degrees": flip,
        "alignment_status": "formula_validated_visual_review_pending",
        "hand_slot": None, "hand": None, "next_card": None, "elixir": None,
        "unit_state": None, "tower_hp": None, "defense_success": None})
    if times != sorted(times):
      errors.append(f"{tag}: unsorted events")
    playable = [c for c in battle["team_deck"] if not c.startswith("tower-")]
    ordinary = len(playable) == 8 and set(playable) == deck
    summaries.append({"battle_tag": tag, "opponent": battle["opponent_name"], "winner": battle["winner"],
      "ordinary_2_6": ordinary, "video_start_seconds_claimed": start,
      "first_event_video_seconds": min(times), "last_event_video_seconds": max(times),
      "battle_end_seconds": None, "api_end_metadata_not_validated": battle["video"].get("api_end_s"),
      "events": len(times), "own_deployments": len(own), "rotation_180_degrees": flip,
      "opponent_special_cards": [c for c in battle["opponent_deck"] if c.endswith(("-hero", "-ev1"))],
      "sample_deployment_times": [own[0]["video_t"], own[-1]["video_t"]]})
  if csv_counts != event_counts:
    errors.append("CSV/aligned JSON event multiset differs")
  if errors:
    raise ValueError(json.dumps(errors, ensure_ascii=False))
  output.mkdir(parents=True)
  extracted = []
  if extract_frames:
    for battle in summaries:
      for label, stamp in zip(("early", "late"), battle["sample_deployment_times"]):
        for offset, phase in ((-.25, "before"), (.45, "after")):
          path = output / f'{battle["battle_tag"]}_{label}_{phase}.jpg'
          subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-n", "-ss", str(stamp+offset),
            "-i", str(root / names[3]), "-frames:v", "1", "-q:v", "3", str(path)], check=True)
          extracted.append({"file": str(path), "battle_tag": battle["battle_tag"],
            "event_video_t": stamp, "requested_video_t": stamp+offset,
            "review": "pending", "note": "Seek requested in seconds; exact selected PTS not independently recorded."})
  with (output / "events.jsonl").open("x") as target:
    for event in normalized:
      target.write(json.dumps(event, ensure_ascii=False)+"\n")
  if any(sha256(root / name) != original_hashes[name] for name in names):
    raise ValueError("source changed during ingestion")
  report = {"schema": "katacr.bbd_ingestion/v1", "phone_used": False, "source_files_sha256": original_hashes,
    "source_video": str(root / names[3]), "video": video, "duration_seconds": duration,
    "battles": summaries, "events": len(normalized), "csv_rows": len(table), "structural_errors": errors,
    "extracted_samples": extracted, "training_ready": False,
    "limitations": ["Input alignment formula consistency is not independent visual timing validation.",
      "Orientation inferred by supplied script from deployment y median; visual verification still required.",
      "Variable-rate video: do not equate nominal FPS or frame number with exact event time.",
      "Real hand slots/Next/elixir/unit bars/tower HP not extracted; unknown fields remain null.",
      "Five games from one recording are not five independent player/session groups.",
      "No train/test assignment or fitting performed on this new cohort."]}
  (output / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
  print(json.dumps({"battles": len(summaries), "events": len(normalized), "own_deployments": sum(b["own_deployments"] for b in summaries),
    "ordinary_2_6_all": all(b["ordinary_2_6"] for b in summaries), "errors": errors, "output": str(output)}), flush=True)
  return report


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, default=Path("/Users/leyanwang/Downloads"))
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--extract-samples", action="store_true")
  args = parser.parse_args()
  audit(args.root, args.output_dir, args.extract_samples)
