"""6b: validate every distinct pool deck in crforge (reset accepted? each card played once without a fault?) and
write decks/deck_validation.json (status, slot flags used, fault text, archetype, tune / heldout split).
  ~/katacr-reproduction/envs/evt/bin/python -u validate_decks.py [--seconds 120]"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness                                                             # noqa: E402  (paths)
import numpy as np                                                         # noqa: E402
import cardnames as cn                                                     # noqa: E402
import simcore as sc                                                       # noqa: E402

SLOT = 576


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--seconds", type=float, default=120.0)
  p.add_argument("--envs", type=int, default=64)
  p.add_argument("--threads", type=int, default=8)
  a = p.parse_args()
  import torch
  from crforge_env import LadderConfig, VectorBattle
  pool = json.load(open(HERE / "decks" / "opp_decks_vs_hog26.json"))
  vocab = set(torch.load(harness.WEIGHTS / "pre_v3.pt", map_location="cpu")["vocab"])
  v1 = VectorBattle(1, 1, install=str(harness.INSTALL), tables=str(harness.TABLES))
  s = v1.schema
  EVO, HERO = int(s.slot_evolution), int(s.slot_hero)
  D = []
  for di, d in enumerate(pool["decks"]):
    base = [cn.split_variant(c)[0] for c in d["cards"]]
    var = [cn.split_variant(c)[1] for c in d["cards"]]
    e = {"i": di, "cards": d["cards"], "count": d["count"], "base": base, "archetype": cn.archetype(d["cards"]),
         "split": cn.split_of(d["cards"]), "key": cn.deck_key(d["cards"]),
         "not_in_vocab": [b for b in base if b not in vocab], "unmapped": [b for b in base if b not in cn.KEBAB2CF]}
    D.append(e)
    if e["unmapped"]:
      e["status"] = "unmapped_card"
      continue
    cf = [cn.KEBAB2CF[b] for b in base]
    full = [EVO if x == 1 else HERO if x == 2 else 0 for x in var]
    first = list(full)
    for flag in (EVO, HERO):                                   # keep only the first slot of each kind
      seen = False
      for k in range(8):
        if first[k] == flag:
          if seen:
            first[k] = 0
          seen = True
    tries = [("full", full)] + ([("first_of_each", first)] if first != full else []) + \
            ([("evolution_only", [x if x == EVO else 0 for x in first])] if HERO in first else []) + \
            ([("plain", [0] * 8)] if any(full) else [])
    e["cf"], e["reset_errors"] = cf, []
    for name, flags in tries:
      try:
        v1.reset([1], sc.HOG26_CF, cf, slots1=flags)
        e["flags"], e["flags_mode"] = flags, name
        break
      except ValueError as ex:
        e["reset_errors"].append(f"{name}: {str(ex)[:200]}")
    else:
      e["status"] = "reset_refused"
  v1.close()
  todo = [e for e in D if "flags" in e]
  print("decks", len(D), "reset accepted", len(todo), Counter(e.get("flags_mode") for e in todo), flush=True)
  n = a.envs
  v = VectorBattle(n, a.threads, install=str(harness.INSTALL), tables=str(harness.TABLES),
                   config=LadderConfig(decision_ticks=5))
  s = v.schema
  voc = list(v.vocabulary)
  HAND = np.ravel(s.header["hand_card"]).astype(int)
  COSTH = np.ravel(s.header["hand_cost"]).astype(int)
  v.set_autoreset(True)
  rng = np.random.default_rng(0)
  for b0 in range(0, len(todo), n):
    batch = todo[b0: b0 + n]
    pad = batch + [batch[-1]] * (n - len(batch))
    v.reset(list(range(100, 100 + n)), sc.HOG26_CF, [e["cf"] for e in pad], slots1=[e["flags"] for e in pad])
    played = [Counter() for _ in range(n)]
    live = np.ones(n, bool)
    live[len(batch):] = False
    res = [{"refused": Counter(), "fault": None, "not_modelled": 0} for _ in range(n)]
    for dstep in range(int(a.seconds * 4)):
      acts = np.zeros((n, 2), np.int32)
      tried = {}
      for i in np.flatnonzero(live):
        m = v.masks[i, 1]; o = v.observations[i, 1]
        hand = o[HAND]
        best = None
        for k in np.argsort(o[COSTH]):
          if hand[k] < 0:
            continue
          seg = m[1 + k * SLOT: 1 + (k + 1) * SLOT]
          if not seg.any():
            continue
          name = voc[int(hand[k])]
          pri = (played[i][name], int(o[COSTH][k]))
          if best is None or pri < best[0]:
            best = (pri, k, seg, name)
        todo_cards = [c for c in pad[i]["cf"] if played[i][c] == 0]
        hand_names = [voc[int(c)] if c >= 0 else None for c in hand]
        if best is not None:
          # play an unplayed card as soon as it is open; cycle the least-played cheapest card only when no
          # unplayed card is in the hand (so elixir is saved for an expensive unplayed one)
          if best[0][0] == 0 or not any(c in hand_names for c in todo_cards):
            acts[i, 1] = 1 + best[1] * SLOT + int(rng.choice(np.flatnonzero(best[2])))
            tried[i] = best[3]
        if rng.random() < 0.04:                                   # the Hog deck plays now and then: interactions
          m0 = v.masks[i, 0]
          idx = np.flatnonzero(m0[1:2305])
          if len(idx):
            acts[i, 0] = 1 + int(rng.choice(idx))
      v.actions[:] = acts
      v.step()
      for i in np.flatnonzero(live):
        si = v.seat_info(int(i), 1)
        if i in tried:
          if si["last_refusal"] == "NONE":
            played[i][tried[i]] += 1
          else:
            res[i]["refused"][f"{tried[i]}:{si['last_refusal']}"] += 1
        if si["fault"] != "none":
          res[i]["fault"] = f"{si['fault']}: {str(si['fault_message'])[:300]}"
        res[i]["not_modelled"] = max(res[i]["not_modelled"], int(si["not_modelled"]))
        if v.dones[i]:
          live[i] = False
      if not live.any():
        break
    for i, e in enumerate(batch):
      e["played"] = dict(played[i]); e["never_played"] = [c for c in e["cf"] if played[i][c] == 0]
      e["refused"] = dict(res[i]["refused"]); e["fault"] = res[i]["fault"]; e["not_modelled"] = res[i]["not_modelled"]
      bad_ref = [k for k in e["refused"] if k.endswith("NOT_MODELLED")]
      e["status"] = "fault" if e["fault"] else "not_modelled" if (bad_ref or e["not_modelled"]) else "usable"
    print("validated", min(b0 + n, len(todo)), "/", len(todo), Counter(e["status"] for e in todo if "status" in e), flush=True)
  v.close()
  total = sum(e["count"] for e in D)
  usable = [e for e in D if e["status"] == "usable"]
  playable = [e for e in usable if not e["not_in_vocab"]]
  fault_cards = Counter()
  for e in D:
    if e["status"] in ("fault", "not_modelled"):
      for k in e.get("refused", {}):
        if k.endswith("NOT_MODELLED"):
          fault_cards[k.split(":")[0]] += 1
  summ = {"n_decks": len(D), "n_battles": total, "status": dict(Counter(e["status"] for e in D)),
          "battles_by_status": {k: sum(e["count"] for e in D if e["status"] == k) for k in {e["status"] for e in D}},
          "usable_decks": len(usable), "usable_battle_share": sum(e["count"] for e in usable) / total,
          "usable_and_in_vocab_decks": len(playable), "usable_and_in_vocab_battle_share": sum(e["count"] for e in playable) / total,
          "flags_mode": dict(Counter(e.get("flags_mode") for e in D)),
          "decks_with_hero": sum(1 for e in D if any(c.endswith("-hero") for c in e["cards"])),
          "decks_with_evolution": sum(1 for e in D if any(c.endswith("-ev1") for c in e["cards"])),
          "fault_texts": dict(Counter((e.get("fault") or "")[:160] for e in D if e.get("fault")).most_common(12)),
          "not_modelled_cards": dict(fault_cards),
          "reset_errors": dict(Counter(x for e in D for x in e.get("reset_errors", [])).most_common(8)),
          "cards_never_played_in_usable": dict(Counter(c for e in usable for c in e["never_played"]).most_common(15)),
          "vocab_missing_cards": dict(Counter(c for e in D for c in e["not_in_vocab"])),
          "split": {sp: {"decks": sum(1 for e in playable if e["split"] == sp),
                         "battles": sum(e["count"] for e in playable if e["split"] == sp)} for sp in ("tune", "heldout")},
          "archetypes_tune": dict(Counter(e["archetype"] for e in playable if e["split"] == "tune"))}
  json.dump({"summary": summ, "decks": D}, open(HERE / "decks" / "deck_validation.json", "w"), indent=0)
  json.dump({"tune": [e["key"] for e in playable if e["split"] == "tune"],
             "heldout": [e["key"] for e in playable if e["split"] == "heldout"]},
            open(HERE / "decks" / "split.json", "w"), indent=0)
  json.dump(summ, open(HERE / "out" / "deck_validation_summary.json", "w"), indent=1)
  print(json.dumps(summ))


if __name__ == "__main__":
  main()
