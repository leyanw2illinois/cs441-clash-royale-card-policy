"""Score eval_detector_roboflow.py output.  Units only (towers, bars, clock, text etc. excluded on both sides).

For each labelled unit: matched = some predicted unit box with IoU >= --iou (greedy, highest conf first, one pred per
label); card_ok = the predicted class has the same base card (KataCR '-evolution' suffix ignored); side_ok = predicted
bel matches (KataCR bel 1 = enemy, top of screen).  Groups: side x variant (normal / evolution / hero), plus
'normal, same cards' = normal-variant labels of exactly the base cards that also appear as evolution / hero, the
fair baseline.  95% Wilson intervals.  New cards (not in KataCR) reported separately (only 'matched' is meaningful).

Usage: python score_detector_roboflow.py RUN.jsonl [--conf 0.5] [--iou 0.3] [--out SUMMARY.json]
"""
import argparse, collections, json, math

NON_UNIT = {"king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower", "dagger-duchess-tower-bar",
            "tower-bar", "king-tower-bar", "bar", "bar-level", "clock", "emote", "text", "elixir", "selected",
            "skeleton-king-bar", "evolution-symbol", "ice-spirit-evolution-symbol", "dirt", "skeleton-king-skill",
            "tesla-evolution-shock"}


def iou(a, b):
  ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
  inter = ix * iy
  u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
  return inter / u if u > 0 else 0.0


def base(c):
  return c[:-len("-evolution")] if c and c.endswith("-evolution") else c


def wilson(k, n):
  if n == 0:
    return None
  z, p = 1.96, k / n
  d = 1 + z * z / n
  c = (p + z * z / (2 * n)) / d
  h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
  return [round(c - h, 3), round(c + h, 3)]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("run")
  ap.add_argument("--conf", type=float, default=0.5)
  ap.add_argument("--iou", type=float, default=0.3)
  ap.add_argument("--out", default=None)
  a = ap.parse_args()
  recs, n_img = [], 0
  for line in open(a.run):
    d = json.loads(line)
    if "skipped" in d:
      continue
    n_img += 1
    preds = sorted([p for p in d["pred"] if p["conf"] >= a.conf and p["cls"] not in NON_UNIT], key=lambda p: -p["conf"])
    gts = [g for g in d["gt"] if g["katacr"] not in NON_UNIT and g["rf"] != "TowerDown" and g["side"]]
    used = set()
    # match labels in order of best available IoU so a big unit does not steal a small one's box
    pairs = sorted(((iou(g["box"], p["box"]), gi, pi) for gi, g in enumerate(gts) for pi, p in enumerate(preds)), reverse=True)
    match = {}
    for v, gi, pi in pairs:
      if v < a.iou:
        break
      if gi in match or pi in used:
        continue
      match[gi] = pi; used.add(pi)
    for gi, g in enumerate(gts):
      p = preds[match[gi]] if gi in match else None
      recs.append({**{k: g[k] for k in ("rf", "katacr", "base", "side", "variant", "new")},
                   "matched": p is not None, "pred": p["cls"] if p else None,
                   "card_ok": bool(p and g["base"] and base(p["cls"]) == g["base"]),
                   "exact_ok": bool(p and g["katacr"] and p["cls"] == g["katacr"]),
                   "side_ok": bool(p and (p["bel"] == 1) == (g["side"] == "enemy"))})
  special_bases = {r["base"] for r in recs if r["variant"] != "normal" and r["base"]}

  def summarise(rows):
    n = len(rows)
    out = {"n": n}
    for k in ("matched", "card_ok", "side_ok"):
      s = sum(r[k] for r in rows)
      out[k] = round(s / n, 3) if n else None
      out[k + "_ci"] = wilson(s, n)
    out["card_and_side_ok"] = round(sum(r["card_ok"] and r["side_ok"] for r in rows) / n, 3) if n else None
    return out

  groups = collections.OrderedDict()
  known = [r for r in recs if not r["new"] and r["base"]]
  for side in ("enemy", "own"):
    for v in ("normal", "evolution", "hero"):
      groups[f"{side} {v}"] = summarise([r for r in known if r["side"] == side and r["variant"] == v])
    groups[f"{side} normal, same cards"] = summarise([r for r in known if r["side"] == side and r["variant"] == "normal"
                                                      and r["base"] in special_bases])
  evo_own_class = [r for r in known if r["variant"] == "evolution" and r["katacr"].endswith("-evolution")]
  groups["evolution with a KataCR evo class: exact class"] = {
    "n": len(evo_own_class), "exact_ok": round(sum(r["exact_ok"] for r in evo_own_class) / max(1, len(evo_own_class)), 3)}
  groups["new cards (not in KataCR): matched by any box"] = summarise([r for r in recs if r["new"]])
  per_class = {}
  for rf in sorted({r["rf"] for r in recs if r["variant"] != "normal"}):
    rows = [r for r in recs if r["rf"] == rf]
    per_class[rf] = {**summarise(rows), "predicted_as": collections.Counter(r["pred"] for r in rows).most_common(3)}
  summary = {"run": a.run, "images": n_img, "conf": a.conf, "iou": a.iou, "labels": len(recs), "groups": groups,
             "per_special_class": per_class}
  print(f"images {n_img}  unit labels {len(recs)}  conf>={a.conf}  IoU>={a.iou}")
  print(f"{'group':48s} {'n':>5s} {'found':>6s} {'card':>6s} {'side':>6s} {'card+side':>9s}")
  for k, g in groups.items():
    if "matched" in g:
      print(f"{k:48s} {g['n']:5d} {g['matched'] or 0:6.2f} {g['card_ok'] or 0:6.2f} {g['side_ok'] or 0:6.2f} {g['card_and_side_ok'] or 0:9.2f}"
            f"   card CI {g['card_ok_ci']}")
    else:
      print(f"{k:48s} {g['n']:5d}  exact {g['exact_ok']}")
  print("\nper evolution / hero class (n>=5):")
  for rf, g in sorted(per_class.items(), key=lambda kv: -kv[1]["n"]):
    if g["n"] >= 5:
      print(f"  {rf:20s} n {g['n']:3d} found {g['matched']:.2f} card {g['card_ok']:.2f}  predicted as {g['predicted_as']}")
  if a.out:
    json.dump(summary, open(a.out, "w"), indent=1)


if __name__ == "__main__":
  main()
