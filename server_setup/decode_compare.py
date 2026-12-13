"""Offline decoding study on eval_heldout.py rows that carry p_sel / p_y / p_x.

Same model outputs, no retraining; only the rule that turns head
distributions into an action changes:
* argmax   upstream: argmax slot, argmax y, argmax x
* win1     per-axis argmax of p(c-1)+p(c)+p(c+1): the Bayes choice for the
           within-1 metric, because the model's y and x are independent
* win2     same with a 5-cell window (looser)
* noempty  slot argmax over slots whose card is not 'empty' (an empty slot
           cannot be played live: the action is rejected and the turn wasted)
* legal    y restricted to the live gate's own half (y >= 17) unless the card
           is Fireball (training_camp_live.py: MIN_LIVE_OWN_Y, ENEMY_HALF_TARGET_CARDS)
Extra columns: rej = share of plays the live own-half gate would reject;
live_both = card right, within 1 tile and not rejected.
Usage: decode_compare.py NAME=ROWS.json[@ep1,ep2] [...] [--out FILE]
"""
import json
import sys

import numpy as np


def win_argmax(p, k, lo=0):
  """argmax over centres >= lo of the (2k+1)-cell window mass; windows use every cell's probability (mass the model
  puts just across the boundary still supports the nearest legal cell).  Ties (rows store 4-decimal probabilities;
  a near-one-hot head ties c-1, c, c+1) go to the higher own probability."""
  p = np.asarray(p, float)
  score = (p if k == 0 else np.convolve(p, np.ones(2 * k + 1), "same")) + 1e-6 * p
  score[:lo] = -np.inf
  return int(np.argmax(score))


MIN_LIVE_OWN_Y, ENEMY_HALF_OK = 17, {"fireball"}


def decode(r, pos, card):
  legal = pos.endswith("_legal")
  k = {"argmax": 0, "win1": 1, "win2": 2}[pos.replace("_legal", "")]
  c = r["pred_card"]
  if card == "noempty":
    ps = np.array(r["p_sel"], float)
    ok = np.array([r["hand"][s + 1] != "empty" for s in range(4)])
    if ok.any():
      c = r["hand"][int(np.argmax(np.where(ok, ps, -1.0))) + 1]
  lo = MIN_LIVE_OWN_Y if legal and c not in ENEMY_HALF_OK else 0
  if k == 0 and not legal:
    x, y = r["pred_x"], r["pred_y"]
  else:
    x, y = win_argmax(r["p_x"], k), win_argmax(r["p_y"], k, lo)
  return c, x, y


VARIANTS = [("argmax", "argmax"), ("win1", "argmax"), ("win2", "argmax"), ("argmax_legal", "argmax"), ("win1_legal", "argmax")]


def stats(plays, pos, card):
  if not plays:
    return None
  n = len(plays)
  card_ok = within = both = rej = live_both = 0
  shift = 0
  for r in plays:
    c, x, y = decode(r, pos, card)
    co = c == r["expert_card"]
    w = max(abs(x - r["expert_x"]), abs(y - r["expert_y"])) <= 1
    rj = c not in ENEMY_HALF_OK and y < MIN_LIVE_OWN_Y
    card_ok += co; within += w; both += co and w; rej += rj; live_both += co and w and not rj
    shift += max(abs(x - r["pred_x"]), abs(y - r["pred_y"]))
  return {"n": n, "card": round(100 * card_ok / n, 1), "within1": round(100 * within / n, 1),
          "both": round(100 * both / n, 1), "rej": round(100 * rej / n, 1), "live_both": round(100 * live_both / n, 1),
          "moved": round(shift / n, 2)}


def main():
  specs = [a for a in sys.argv[1:] if "=" in a]
  out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
  fh = lambda r: "OYASSU" in r["episode"] or "lan77" in r["episode"]
  user = lambda r: not fh(r) and "golem" not in r["episode"]
  dfn = lambda r: r["expert_y"] >= 17 and r["enemy_on_our_half"]
  groups = {"fast_hog": fh, "fast_hog_defence": lambda r: fh(r) and dfn(r), "golem_ai": lambda r: "golem" in r["episode"],
            "user_games": user, "user_defence": lambda r: user(r) and dfn(r)}
  table = {}
  for spec in specs:
    name, path = spec.split("=", 1)
    keep = path.split("@", 1)[1].split(",") if "@" in path else None
    rows = [r for r in json.load(open(path.split("@", 1)[0])) if r["kind"] == "play" and "p_y" in r]
    if keep:
      rows = [r for r in rows if any(k in r["episode"] for k in keep)]
    empty_pred = sum(r["pred_card"] == "empty" for r in rows)
    print(f"{name}: {len(rows)} play rows with distributions; model picks an empty slot in {empty_pred} ({100 * empty_pred / max(1, len(rows)):.1f}%)")
    for stride in sorted({r["stride"] for r in rows}):
      for g, sel in groups.items():
        sub = [r for r in rows if r["stride"] == stride and sel(r)]
        if not sub:
          continue
        for pos, card in VARIANTS:
          table.setdefault(f"s{stride} {g}", {})[f"{name}:{pos}/{card}"] = stats(sub, pos, card)
  for key, res in table.items():
    print(key)
    for v, s in res.items():
      print(f"  {v:22s} n={s['n']:4d} card={s['card']:5.1f} w1={s['within1']:5.1f} both={s['both']:5.1f} rej={s['rej']:5.1f} live_both={s['live_both']:5.1f} moved={s['moved']}")
  if out:
    open(out, "w").write(json.dumps(table, indent=1))


if __name__ == "__main__":
  main()
