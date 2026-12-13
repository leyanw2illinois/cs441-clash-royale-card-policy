"""Compile silver-quality visual states with independently bracketed actions.

No future events enter perception. Failed hand rotation/time/position checks
stay in the audit and never become a guessed slot or an invented XY label.
"""
import argparse
import hashlib
import io
import json
import lzma
import math
from pathlib import Path


def verify_rotation(before, after, card):
  if len(before) != 5 or len(after) != 5 or len(set(before)) != 5 or len(set(after)) != 5:
    return None
  slots = [i for i in range(1, 5) if before[i] == card]
  if len(slots) != 1:
    return None
  slot = slots[0]
  expected = list(before[1:])
  expected[slot-1] = before[0]
  return slot if list(after[1:]) == expected else None


def recover_clock_gaps(rows, states, clock, max_gap=3.):
  """Offline, bounded timeline annotation; never replace contradictory OCR.

  Both anchors must be original timer observations in the same tracker segment.
  This is explicitly non-causal annotation, not an online clock estimator.
  """
  if not clock.get("verified"):
    return 0
  anchors = [i for i,r in enumerate(rows) if r.get("timer_residual") is not None
    and math.isfinite(r["timer_residual"]) and abs(r["timer_residual"]) <= 1.5]
  recovered = 0
  for left,right in zip(anchors,anchors[1:]):
    a,b=rows[left],rows[right]
    if b["source_pts"]-a["source_pts"]>max_gap or a.get("segment_id",0)!=b.get("segment_id",0):
      continue
    for i in range(left+1,right):
      row=rows[i]
      if (states[i] is None or row.get("timer_ocr") is not None
          or row.get("segment_id",0)!=a.get("segment_id",0)
          or "timer_alignment_unverified" not in row.get("errors",[])):
        continue
      elapsed=row.get("replay_seconds_aligned")
      if elapsed is None or not math.isfinite(elapsed) or not 0<=elapsed<=360:
        continue
      row["errors"]=[e for e in row["errors"] if e!="timer_alignment_unverified"]
      row["valid"]=not row["errors"]
      row["timeline_annotation"]={"anchor_indices":[left,right],
        "elapsed_seconds":elapsed,"max_gap_seconds":max_gap,
        "quality":"offline_two_sided_timeline_not_OCR_not_online"}
      states[i]={**states[i],"time":elapsed}
      recovered+=1
  return recovered


def compile_episode(data, recover_timeline=False, recover_cycle=False):
  import numpy as np
  rows = [dict(r) for r in data["rows"]]
  states = [dict(s) if s is not None else None for s in data["state"]]
  for row in rows:
    if row.get("next_roi_annotation") and row.get("original_card_correction",{}).get("raw_cards",[])[1:]!=row.get("card_correction",{}).get("raw_cards",[])[1:]:
      row["valid"]=False
      row["errors"]=[*row.get("errors",[]),"next_roi_hand_preprocessing_mismatch"]
      row["card_correction"]={**row["card_correction"],"accepted":False}
  battle = data["battle"]
  own = [e for e in battle["events"] if e["is_bbd"] and not e["is_ability"]]
  residuals=[float(r["timer_residual"])for r in rows if r.get("timer_residual")is not None
    and math.isfinite(float(r["timer_residual"]))and abs(float(r["timer_residual"]))<2]
  clock={"observations":len(residuals),"verified":False,"render_tolerance_seconds":.15,
    "assumption":"OCR elapsed=floor(video_pts-true_start) with explicit +/-150ms render/OCR transition tolerance; robust central 95% intervals"}
  if len(residuals)>=20:
    raw_lower=float(np.quantile([-r-1 for r in residuals],.975))
    raw_upper=float(np.quantile([-r for r in residuals],.025))
    lower,upper=raw_lower-.15,raw_upper+.15
    clock.update(raw_zero_tolerance_interval=[raw_lower,raw_upper],offset_interval_seconds=[lower,upper],median_residual=float(np.median(residuals)),
      verified=lower<=upper and lower<=.15 and upper>=-.15,
      limitation="Timer consistency is not a per-event elixir-spend timestamp or manual frame-accurate truth")
  if not clock["verified"]:
    for row in rows:
      row["valid"]=False
      row["errors"]=[*row.get("errors",[]),"global_clock_alignment_unverified"]
  clock_recovered=recover_clock_gaps(rows,states,clock) if recover_timeline else 0
  # Detect explicit stale-class/body disagreements. Unknown modern units
  # remain a limitation; confidence alone cannot turn them into ground truth.
  for row in rows:
    conflicts=[]
    for body in row.get("body_detections",[]):
      if body["confidence"]<.6:
        continue
      for unit in row.get("units_summary",[]):
        if body["bel"]==unit["bel"] and unit["name"]!="unknown" and body["name"]!=unit["name"]:
          distance=float(np.linalg.norm(np.asarray(body["xy"])-np.asarray(unit["xy"])))
          if distance<.05:
            conflicts.append({"body":body["name"],"state":unit["name"],"xy":unit["xy"]})
    if conflicts:
      row.update(valid=False,unit_class_conflicts=conflicts)
      row["errors"]=[*row.get("errors",[]),"unit_class_conflict"]
  # Offline annotation of a held card, not a guessed new draw. Seed only
  # from two strict earlier visual observations; three visible slots, Next,
  # costs and absence of a RECORDED PAST deployment must all corroborate.
  # Future target identity is never consulted to fill the selected slot.
  costs={"hog-rider":4,"ice-spirit":1,"skeletons":1,"the-log":2,"cannon":3,"musketeer":4,"ice-golem":2,"fireball":4}
  cycle_recovered=0
  if recover_cycle and clock["verified"]:
    try:
      from bbd_cycle_annotation import annotate_cycle
    except ModuleNotFoundError:
      from ios.bbd_cycle_annotation import annotate_cycle
    mapping={}
    for i,r in enumerate(rows):
      if states[i]is not None and r.get("card_correction",{}).get("accepted"):
        for name,code in zip(r["cards"],states[i]["cards"]):
          if name in mapping and mapping[name]!=int(code):raise ValueError("card vocabulary mismatch")
          mapping[name]=int(code)
    if set(costs)<=set(mapping):cycle_recovered=annotate_cycle(rows,states,battle["events"],mapping)
  strict=[]
  for index,row in enumerate(rows):
    if row["valid"] and not row.get("cycle_annotation"):
      strict.append(index)
      continue
    correction=row.get("card_correction",{})
    raw=correction.get("raw_cards",[])
    missing=[i for i,c in enumerate(raw)if c=="empty"]
    if row.get("errors") != ["hand_or_next_ambiguous"] or len(strict)<2 or len(raw)!=5 or len(missing)!=1 or missing[0]==0:
      continue
    first,pre=strict[-2:]
    if any(rows[i].get("segment_id",0)!=row.get("segment_id",0)for i in (first,pre)):
      continue
    before=rows[pre]["cards"]
    if before!=rows[first]["cards"] or row["source_pts"]-rows[pre]["source_pts"]>6:
      continue
    if any(rows[pre]["source_pts"]<e["video_t"]<=row["source_pts"]for e in own):
      continue
    if any(raw[i]!=before[i]for i in range(5)if i!=missing[0]):
      continue
    badges=correction.get("hand_costs")or[]
    confidence=correction.get("hand_cost_confidence")or[]
    if len(badges)!=4 or len(confidence)!=4 or any(badges[i-1]!=costs[before[i]]or confidence[i-1]<.9 for i in range(1,5)if i!=missing[0]):
      continue
    row.update(valid=True,cards=list(before),errors=[],held_slot_annotation={
      "slot":missing[0],"strict_seed_indices":[first,pre],"no_past_recorded_deployment":True,
      "three_visible_slots_and_next_match":True,"quality":"offline_past_event_corroborated_not_online_validated"})
    states[index]={**states[index],"cards":list(states[pre]["cards"])}
  audit, verified = [], []
  for ordinal, event in enumerate(own):
    t = event["video_t"]
    previous_t = own[ordinal-1]["video_t"] if ordinal else -math.inf
    next_t = own[ordinal+1]["video_t"] if ordinal+1 < len(own) else math.inf
    before = [i for i, r in enumerate(rows) if r["valid"] and not r.get("cycle_annotation") and max(t-3, previous_t+.2) <= r["source_pts"] <= t-.2]
    after = [i for i, r in enumerate(rows) if r["valid"] and not r.get("cycle_annotation") and t+.15 <= r["source_pts"] <= min(t+2.8, next_t-.1)]
    proof = {"event_index": ordinal, "card": event["card"], "video_t": t,
      "xy_cells": [event["x_view"]/1000, event["y_view"]/1000],
      "accepted": False, "spatial_verified": False, "reason": "no_stable_pre_post_pair"}
    found = None
    for pre in reversed(before):
      for j, post in enumerate(after):
        if rows[pre].get("segment_id",0)!=rows[post].get("segment_id",0):
          continue
        slot = verify_rotation(rows[pre]["cards"], rows[post]["cards"], event["card"])
        corroboration = next((i for i in after[j+1:] if rows[i]["source_pts"]-rows[post]["source_pts"] >= .15 and rows[i]["cards"][1:] == rows[post]["cards"][1:]), None)
        pre_e,post_e=rows[pre].get("elixir"),rows[post].get("elixir")
        if pre_e is None or post_e is None:
          continue
        # Even triple elixir cannot explain losing more than this ordinary
        # card's cost without another play (excluded by the event bracket).
        elapsed=rows[post]["source_pts"]-rows[pre]["source_pts"]
        if pre_e-post_e>costs[event["card"]]or post_e>min(10,pre_e-costs[event["card"]]+math.ceil(elapsed/.9)+1):
          continue
        if slot and corroboration is not None:
          found = pre, post, corroboration, slot
          break
      if found:
        break
    if found:
      pre, post, corroboration, slot = found
      x, y = proof["xy_cells"]
      # Independent spatial corroboration from newly appearing tracked body,
      # not from event coordinates copied into the detector's state.
      names = {"skeletons": {"skeleton"}, "the-log": {"the-log", "log"}}.get(event["card"], {event["card"]})
      previous_ids = {d["track_id"] for r in rows[max(0, pre-3):pre+1] for d in r.get("body_detections", [])}
      matches = []
      for r in rows:
        if not t+.1 <= r["source_pts"] <= min(t+1.6, next_t):
          continue
        for d in r.get("body_detections", []):
          distance = float(np.linalg.norm(np.asarray(d["xy"])-[x, y]))
          if d["name"] in names and d["bel"] == 0 and d["confidence"] >= .6 and d["track_id"] not in previous_ids and distance <= 3:
            matches.append({**d, "distance_cells": distance, "source_pts": r["source_pts"]})
      proof.update(accepted=True, reason="two_independent_post_frames_exact_hand_rotation", slot=slot,
        pre_index=pre, post_index=post, corroborating_index=corroboration,
        pre_pts=rows[pre]["source_pts"], post_pts=rows[post]["source_pts"],
        elixir_before=rows[pre]["elixir"],elixir_after=rows[post]["elixir"],
        elixir_status="physically consistent bound only; regeneration and integer display prevent exact cost-delta equality",
        timing_status="JSON timestamp inside independently observed hand transition bracket, not subframe proven",
        spatial_verified=bool(matches), spatial_evidence=matches[:3],
        position_label_source="API rotated deployment coordinate; coarse body corroboration required for position loss")
      verified.append(proof)
    audit.append(proof)
  return {"schema":"katacr.bbd_silver_training_episode/v1","rows": rows, "state": states, "battle": battle, "verified_actions": verified,
    "action_audit": audit,"clock_alignment_audit":clock,"cycle_annotations":cycle_recovered,"timeline_annotations":clock_recovered,"held_slot_annotations":sum("held_slot_annotation"in r for r in rows),
    "quality": "silver_visual_state_with_bracketed_API_actions",
    "provenance": data["provenance"], "reward": None,
    "limitations": ["Perception outputs, not human unit/HP ground truth; modern opponent classes may be wrong.",
      "No numeric tower HP/rewards invented. Fixed RTG conditioning must be explicit.",
      "Rejected actions must invalidate any training window that contains them; never silently convert to no-op.",
      "Held-slot annotations use only past strict observations and recorded past-event absence; corresponding online tracking not validated.",
      "Spatial verification is coarse <=3 cells for new tracked bodies, not exact deployment-pixel truth."]}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--input-dir", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--recover-timeline", action="store_true", help="Offline bounded OCR-gap annotation; preserve all other rejection reasons")
  parser.add_argument("--recover-cycle",action="store_true",help="Past-only cycle constraint annotation; never used to verify the same API action")
  args = parser.parse_args()
  if args.output_dir.exists():
    raise FileExistsError("fresh output directory required")
  args.output_dir.mkdir(parents=True)
  import numpy as np
  summaries = []
  for source in sorted(args.input_dir.glob("*.npy.xz")):
    # Only self-generated extraction artifacts, never arbitrary untrusted pickle.
    manifest = json.loads((args.input_dir/"summary.json").read_text())
    expected = next(r["sha256"] for r in manifest["battles"] if Path(r["state_path"]).name == source.name)
    blob = source.read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected:
      raise ValueError("extracted state hash differs")
    data = np.load(io.BytesIO(lzma.decompress(blob)), allow_pickle=True).item()
    compiled = compile_episode(data, recover_timeline=args.recover_timeline,recover_cycle=args.recover_cycle)
    buffer = io.BytesIO()
    np.save(buffer, compiled, allow_pickle=True)
    target = args.output_dir/source.name
    target.write_bytes(lzma.compress(buffer.getvalue()))
    (args.output_dir/(source.stem+".actions.json")).write_text(json.dumps(compiled["action_audit"], indent=2))
    summaries.append({"battle_tag": data["battle"]["battle_tag"], "frames": len(data["rows"]),
      "strict_valid_frames":sum(r["valid"]for r in data["rows"]),
      "valid_frames": sum(r["valid"] for r in compiled["rows"]), "own_actions": len(compiled["action_audit"]),
      "verified_actions": len(compiled["verified_actions"]),
      "held_slot_annotations":compiled["held_slot_annotations"],
      "timeline_annotations":compiled["timeline_annotations"],
      "cycle_annotations":compiled["cycle_annotations"],
      "clock_alignment":compiled["clock_alignment_audit"],
      "spatially_corroborated": sum(a["spatial_verified"] for a in compiled["verified_actions"]),
      "file": str(target), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
  (args.output_dir/"summary.json").write_text(json.dumps({"phone_used": False, "battles": summaries}, indent=2))
  print(json.dumps(summaries), flush=True)


if __name__ == "__main__":
  main()
