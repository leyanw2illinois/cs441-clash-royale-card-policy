"""Rule-based hero / champion ability trigger (agent E, 2026-12-07).  Rule table: out/bsh/bsh_rules.json.

A model seat taps ability slot j when crforge's mask allows it (mask[first_ability + j]) and at least one enemy troop or
building (entity kind 1 / 2, side 1 in that seat's frame) is within RANGE tiles of the ability's own unit
(header ability_unit[j] = entity id).  RANGE by the champion's crforge name (first matching key, lower case), else
default.  No other condition (no elixir check: crforge's mask already says whether the ability can be used).
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TABLE = {
  "rule": "fire when mask allows and an enemy troop/building is within range tiles of the ability unit",
  "range_by_name_substring": [["archerqueen", 6.0], ["archer", 6.0], ["wizard", 6.0], ["bowler", 5.5], ["giant", 3.0],
                              ["knight", 2.5], ["goblin", 3.0], ["skeletonking", 3.0], ["goldenknight", 3.0],
                              ["monk", 3.0], ["mightyminer", 3.0], ["littleprince", 6.0]],
  "default_range": 5.0,
}


def write_table():
  d = HERE / "out" / "bsh"
  d.mkdir(parents=True, exist_ok=True)
  (d / "bsh_rules.json").write_text(json.dumps(TABLE, indent=1))


class AbilityRule:
  def __init__(self, schema, voc, seats=(0, 1), table=TABLE):
    self.s, self.voc, self.seats = schema, voc, set(seats)
    self.ichamp = np.ravel(schema.header["ability_champion"]).astype(int)
    self.iunit = np.ravel(schema.header["ability_unit"]).astype(int)
    self.ient = int(np.ravel(schema.header["entity_count"])[0])
    self.table, self.default = table["range_by_name_substring"], float(table["default_range"])
    self.cache = {}

  def range_of(self, champ_row):
    if champ_row not in self.cache:
      name = str(self.voc[champ_row]).lower().replace("_", "") if 0 <= champ_row < len(self.voc) else ""
      r = self.default
      for key, rr in self.table:
        if key in name:
          r = float(rr)
          break
      self.cache[champ_row] = (r, name)
    return self.cache[champ_row][0]

  def fire(self, o, seat, j):
    if seat not in self.seats:
      return False
    uid = int(o[self.iunit[j]])
    n = int(o[self.ient])
    if uid < 0 or n == 0:
      return False
    c = self.s.columns(o)
    ids = np.asarray(c["id"][:n])
    me = np.flatnonzero(ids == uid)
    if not len(me):
      return False
    x, y = float(c["x"][me[0]]), float(c["y"][me[0]])
    side, kind = np.asarray(c["side"][:n]), np.asarray(c["kind"][:n])
    en = np.flatnonzero((side == 1) & ((kind == 1) | (kind == 2)))
    if not len(en):
      return False
    dx = (np.asarray(c["x"][:n])[en] - x) / 1000.0
    dy = (np.asarray(c["y"][:n])[en] - y) / 1000.0
    r = self.range_of(int(o[self.ichamp[j]]))
    return bool((dx * dx + dy * dy <= r * r).any())
