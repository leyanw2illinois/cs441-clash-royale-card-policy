"""Causal offline card-cycle annotation, seeded by strict visual observations.

Past recorded API deployments advance candidate queues. This is silver training
annotation, NOT evidence that the online vision/action confirmation can do this.
Unknown initial queue order is enumerated, never guessed from future plays.
"""
from itertools import permutations

COSTS={"hog-rider":4,"ice-spirit":1,"skeletons":1,"the-log":2,"cannon":3,"musketeer":4,"ice-golem":2,"fireball":4}


def advance(candidate,card):
  hand,queue=candidate
  if card not in hand:return None
  hand,queue=list(hand),list(queue)
  slot=hand.index(card)
  hand[slot]=queue.pop(0)
  queue.append(card)
  return tuple(hand),tuple(queue)


def annotate_cycle(rows,states,events,name_to_id):
  own=sorted([e for e in events if e["is_bbd"]and not e["is_ability"]],key=lambda e:e["video_t"])
  candidates=[]
  previous_seed=None
  cursor=0
  segment=None
  seed_time=None
  recovered=0
  for index,row in enumerate(rows):
    t=row["source_pts"]
    if row.get("segment_id",0)!=segment:
      candidates=[];previous_seed=None;segment=row.get("segment_id",0)
    while cursor<len(own)and own[cursor]["video_t"]+.35<=t:
      event=own[cursor]
      if candidates:candidates=[v for c in candidates if (v:=advance(c,event["card"]))is not None]
      previous_seed=None
      cursor+=1
    if any(abs(t-e["video_t"])<.35 for e in own):continue
    cards=row.get("cards",[])
    strict=(row.get("card_correction",{}).get("accepted")and len(cards)==5 and len(set(cards))==5 and all(c in COSTS for c in cards))
    if strict:
      matching=[c for c in candidates if list(c[0])==cards[1:]and c[1][0]==cards[0]]
      if matching:
        candidates=matching
      elif previous_seed and previous_seed[0]==cards and t-previous_seed[1]<=1.1:
        remaining=sorted(set(COSTS)-set(cards))
        candidates=[(tuple(cards[1:]),(cards[0],)+tail)for tail in permutations(remaining)]
        seed_time=t
      else:
        candidates=[]
      previous_seed=(cards,t)
      continue
    if not candidates or states[index]is None or row.get("errors")!=["hand_or_next_ambiguous"]:continue
    possibilities={tuple([c[1][0],*c[0]])for c in candidates}
    if len(possibilities)!=1:continue
    predicted=list(next(iter(possibilities)))
    correction=row.get("card_correction",{})
    if correction.get("raw_cards")!=predicted:continue
    fees=correction.get("hand_costs")or[]
    confidences=correction.get("hand_cost_confidence")or[]
    if len(fees)!=4 or len(confidences)!=4 or any(fees[i]!=COSTS[predicted[i+1]]or confidences[i]<.9 for i in range(4)):continue
    row.update(valid=True,cards=predicted,errors=[],cycle_annotation={"quality":"offline_past_API_and_visual_not_online_verified",
      "initial_seed_time":seed_time,"remaining_queue_candidates":len(candidates),"visible_five_identities_match":True})
    states[index]={**states[index],"cards":[name_to_id[c]for c in predicted]}
    recovered+=1
  return recovered
