"""Simulator-support check for one extra deck (agent E), the validate_decks.py test applied to one deck:
  python bsd_validate_deck.py --name user_gy_gobhut --cards furnace-ev1,ice-wizard-hero,knight-ev1,graveyard,poison,goblin-hut,skeletons,barbarian-barrel [--add]
Checks: every card in the model vocabulary and in cardnames.KEBAB2CF; crforge reset accepts the FULL slot flags
(-ev1 = evolution, -hero = hero); 16 games x 120 s where the deck's seat plays every card (cheapest least-played first)
against Hog 2.6: no fault, no NOT_MODELLED refusal, not_modelled counter 0, every card played at least once.
--add appends it to out/bsd/bsd_decks.json when usable (refuses if any bsd games exist)."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness            # noqa: E402
import simcore as sc      # noqa: E402
import cardnames as cn    # noqa: E402

SLOT = harness.SLOT if hasattr(harness, "SLOT") else None


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--name", required=True)
  p.add_argument("--cards", required=True)
  p.add_argument("--add", action="store_true")
  p.add_argument("--envs", type=int, default=16)
  a = p.parse_args()
  import torch
  from crforge_env import LadderConfig, VectorBattle
  cards = a.cards.split(",")
  base = [cn.split_variant(c)[0] for c in cards]
  var = [cn.split_variant(c)[1] for c in cards]
  vocab = set(torch.load(harness.WEIGHTS / "pre_v3.pt", map_location="cpu")["vocab"])
  rep = {"name": a.name, "cards": cards, "not_in_vocab": [b for b in base if b not in vocab],
         "unmapped": [b for b in base if b not in cn.KEBAB2CF]}
  ok = not rep["not_in_vocab"] and not rep["unmapped"]
  if ok:
    cf = [cn.KEBAB2CF[b] for b in base]
    v1 = VectorBattle(1, 1, install=str(harness.INSTALL), tables=str(harness.TABLES))
    EVO, HERO = int(v1.schema.slot_evolution), int(v1.schema.slot_hero)
    flags = [EVO if x == 1 else HERO if x == 2 else 0 for x in var]
    rep.update({"cf": cf, "flags": flags, "flag_codes": {"evolution": EVO, "hero": HERO}})
    try:
      v1.reset([1], sc.HOG26_CF, cf, slots1=flags)
      rep["reset"] = "accepted (full flags)"
    except ValueError as ex:
      rep["reset"] = "refused: " + str(ex)[:300]
      ok = False
    v1.close()
  if ok:
    n = a.envs
    v = VectorBattle(n, 2, install=str(harness.INSTALL), tables=str(harness.TABLES), config=LadderConfig(decision_ticks=5))
    s = v.schema
    slot = int(s.slot_size) if hasattr(s, "slot_size") else (int(s.first_ability) - 1) // 4
    voc = list(v.vocabulary)
    HAND = np.ravel(s.header["hand_card"]).astype(int)
    COSTH = np.ravel(s.header["hand_cost"]).astype(int)
    v.reset(list(range(100, 100 + n)), sc.HOG26_CF, [cf] * n, slots1=[flags] * n)
    rng = np.random.default_rng(0)
    played, refused, fault, nm = Counter(), Counter(), None, 0
    live = np.ones(n, bool)
    for _ in range(int(120 * 4)):
      acts = np.zeros((n, 2), np.int32)
      tried = {}
      for i in np.flatnonzero(live):
        m = v.masks[i, 1]; o = v.observations[i, 1]
        hand = o[HAND]
        best = None
        for k in np.argsort(o[COSTH]):
          if hand[k] < 0:
            continue
          seg = m[1 + k * slot: 1 + (k + 1) * slot]
          if not seg.any():
            continue
          name = voc[int(hand[k])]
          pri = (played[(i, name)], int(o[COSTH][k]))
          if best is None or pri < best[0]:
            best = (pri, k, seg, name)
        todo_c = [c for c in cf if played[(i, c)] == 0]
        hand_names = [voc[int(c)] if c >= 0 else None for c in hand]
        if best is not None and (best[0][0] == 0 or not any(c in hand_names for c in todo_c)):   # as validate_decks.py
          acts[i, 1] = 1 + best[1] * slot + int(rng.choice(np.flatnonzero(best[2])))
          tried[i] = best[3]
      v.actions[:] = acts
      v.step()
      for i in np.flatnonzero(live):
        si = v.seat_info(int(i), 1)
        if i in tried:
          if si["last_refusal"] == "NONE":
            played[(i, tried[i])] += 1
          else:
            refused[f"{tried[i]}:{si['last_refusal']}"] += 1
        if si["fault"] != "none":
          fault = f"{si['fault']}: {str(si['fault_message'])[:300]}"
        nm = max(nm, int(si["not_modelled"]))
        if v.dones[i]:
          live[i] = False
      if not live.any():
        break
    v.close()
    tot = Counter()
    for (i, c), k in played.items():
      tot[c] += k
    rep.update({"played": dict(tot), "never_played": [c for c in cf if tot[c] == 0 and not any(x.startswith(c) for x in tot)],
                "refused": dict(refused), "fault": fault, "not_modelled": nm, "slot_size": slot})
    bad = [k for k in refused if k.endswith("NOT_MODELLED")]
    ok = not fault and not bad and nm == 0 and not rep["never_played"]
  rep["status"] = "usable" if ok else "rejected"
  print(json.dumps(rep))
  (HERE / "out" / "bsd" / ("validate_" + a.name + ".json")).write_text(json.dumps(rep, indent=1))
  if a.add and ok:
    f = HERE / "out" / "bsd" / "bsd_decks.json"
    J = json.loads(f.read_text())
    assert not list((HERE / "out" / "bsd").glob("gen/*/*/games.jsonl")), "bsd games exist; D is frozen"
    if a.name not in [d["name"] for d in J["decks"]]:
      J["decks"].append({"id": len(J["decks"]), "name": a.name, "i": None, "count": None, "archetype": cn.archetype(cards),
                         "cards": cards, "cf": rep["cf"], "flags": rep["flags"], "source": "user request 2026-12-07"})
      J["rule"] += "; plus the user's deck " + a.name + " (validated by bsd_validate_deck.py)"
      f.write_text(json.dumps(J, indent=1))
      print("added as id", len(J["decks"]) - 1)


if __name__ == "__main__":
  main()
