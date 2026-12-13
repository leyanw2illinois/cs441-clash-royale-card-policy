"""Chronological teacher-forced replay plan. No policy controls any device.

Recorded past actions are teacher inputs, NOT hypothetical model actions.
Unknown past actions reset history rather than being silently changed to no-op.
"""
import math


def replay_plan(data, event_indexes, unverified):
  rows,states=data["rows"],data["state"]
  events=[e for e in data["battle"]["events"]if e["is_bbd"]and not e["is_ability"]]
  audited={a["video_t"]:a for a in data["verified_actions"]}
  valid=[i for i,r in enumerate(rows)if r["valid"]and states[i]is not None]
  plans=[]
  for anchor in valid:
    row=rows[anchor]
    t=row["source_pts"]
    future=next((e for e in events if e["video_t"]>t),None)
    if future is None: continue  # last API event is not a trusted end marker
    last_bad=max((v for v in unverified if v<=t),default=-math.inf)
    history=[i for i in valid if last_bad+.05<rows[i]["source_pts"]<=t
      and rows[i].get("segment_id",0)==row.get("segment_id",0)]
    # Even good frames separated by long unobserved gaps are not continuous.
    cuts=[j for j in range(1,len(history))if rows[history[j]]["source_pts"]-rows[history[j-1]]["source_pts"]>1.1]
    if cuts: history=history[cuts[-1]:]
    history=history[-50:]
    if len(history)<4: continue
    if any(rows[history[0]]["source_pts"]<=rows[i]["source_pts"]<=t and i not in history for i in event_indexes):continue
    proof=audited.get(future["video_t"])
    slots=[i for i,c in enumerate(row["cards"][1:],1)if c==future["card"]]
    slot=slots[0]if len(slots)==1 else None
    delay=min(20,max(0,round((future["video_t"]-t)*5)))
    xy=[future["x_view"]/1000,future["y_view"]/1000]
    plans.append({"anchor":anchor,"indexes":history,"source_pts":t,
      "event_time":future["video_t"],"card":future["card"],
      "target":[slot-1 if slot else -1,int(xy[1]),int(xy[0]),delay],
      "position_ok":bool(proof and proof["spatial_verified"]and slot),
      "target_verified":proof is not None,"slot_known":slot is not None,
      "enemy_recent":any(not e["is_bbd"]and not e["is_ability"]and t-3<=e["video_t"]<=t for e in data["battle"]["events"])})
  return plans
