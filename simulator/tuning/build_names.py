"""6a: check cardnames.KEBAB2CF against the crforge tables and the model vocabulary; write decks/card_names.json.
  ~/katacr-reproduction/envs/evt/bin/python build_names.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness                                                             # noqa: E402  (paths)
import cardnames as cn                                                     # noqa: E402


def main():
  import torch
  rows = {}
  for f in ("spells_characters", "spells_buildings", "spells_other"):
    d = json.load(open(harness.TABLES / f"{f}.json"))["rows"]
    for k, r in d.items():
      rows[k] = {"table": f, "cost": r["columns"].get("ManaCost"), "rarity": r["columns"].get("Rarity")}
  pool = json.load(open(HERE / "decks" / "opp_decks_vs_hog26.json"))
  base = sorted({cn.split_variant(c)[0] for d in pool["decks"] for c in d["cards"]})
  vocab = torch.load(harness.WEIGHTS / "pre_v3.pt", map_location="cpu")["vocab"]
  sys.path.insert(0, str(HERE / "vendor" / "event_policy"))
  from data import COST
  unmapped = [b for b in base if b not in cn.KEBAB2CF or cn.KEBAB2CF[b] not in rows]
  cost_diff = {b: [COST.get(b), rows[cn.KEBAB2CF[b]]["cost"]] for b in base
               if b not in unmapped and COST.get(b) != rows[cn.KEBAB2CF[b]]["cost"]}
  out = {"kebab_to_crforge": {b: cn.KEBAB2CF.get(b) for b in base}, "n_base_cards": len(base), "unmapped": unmapped,
         "not_in_model_vocab": [b for b in base if b not in vocab], "model_vocab_size": len(vocab),
         "cost_table_differs_from_crforge": cost_diff,
         "variants": {"-ev1": "schema.slot_evolution flag on that deck slot", "-hero": "schema.slot_hero flag on that deck slot"},
         "tables": "16.635.8"}
  json.dump(out, open(HERE / "decks" / "card_names.json", "w"), indent=1)
  print(json.dumps({k: out[k] for k in ("n_base_cards", "unmapped", "not_in_model_vocab", "cost_table_differs_from_crforge")}))


if __name__ == "__main__":
  main()
