"""Write the KataCR-layout dataset + manifest + statistics from _labels/*.pkl and _frames/ (2026-11-17).

Kept frames:   <root>/images/part2/<battle_tag>/<battle_tag>_<step:05d>.jpg  (hard link to _frames/, same volume)
               + .txt next to it, one line per box: global_class_idx cx cy w h bel (normalised, bel 1 = enemy), boxes
               clipped to the image and dropped below 2 px (11-10 label writer).
               <root>/manifest.jsonl: one row per kept frame.
Dropped frames: <root>/dropped.jsonl (reasons + would-be label counts) and <root>/dropped_labels/<tag>/<stem>.txt
               (labels only; the image is _frames/<tag>/<step>.jpg) so a later rule change can recover them.
Statistics:    <root>/STATS.json.
Usage: write_dataset.py ROOT
"""
import json
import os
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rs_common as R  # noqa: E402

W, H = 576, 896
KEY_CARDS = ["ice-golem", "ice-wizard", "musketeer", "mini-pekka", "tombstone", "wizard", "electro-wizard", "witch",
             "furnace", "goblin-drill", "tesla", "miner", "cannon", "dart-goblin", "knight", "mega-knight", "valkyrie",
             "giant-skeleton", "hog-rider", "ice-spirit", "goblin-demolisher", "berserker", "firecracker", "bomb-tower",
             "balloon", "skeleton-barrel", "monk", "princess", "elixir-golem", "pekka", "lumberjack", "battle-ram",
             "magic-archer", "electro-spirit", "heal-spirit", "dark-prince", "little-prince", "bandit", "x-bow",
             "inferno-tower"]


def label_lines(labels):
  out = []
  for l in labels:
    x0, y0, x1, y1 = l["xyxy"]
    x0, x1 = max(0.0, x0), min(float(W), x1)
    y0, y1 = max(0.0, y0), min(float(H), y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
      continue
    out.append(f"{l['cls']} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f} {l['bel']}")
  return out


def main():
  root = Path(sys.argv[1])
  (root / "images/part2").mkdir(parents=True, exist_ok=True)
  man = open(root / "manifest.jsonl", "w")
  dman = open(root / "dropped.jsonl", "w")
  S = {"games": {}, "drop_rule_frames": Counter(), "drop_only_rule_frames": Counter(), "implausible_classes": Counter(),
       "nobox_cards": Counter()}
  card_game = defaultdict(lambda: defaultdict(Counter))      # (card, side) -> game -> counters
  seeds = defaultdict(Counter)
  play_index = {}
  for f in sorted((root / "_labels").glob("*.pkl")):
    g = pickle.load(open(f, "rb"))
    tag = g["tag"]
    tr_by = {t["id"]: t for t in g["tracks"]}
    gs = Counter()
    (root / "images/part2" / tag).mkdir(exist_ok=True)
    kept_boxes = Counter()
    for fr in g["frames"]:
      stem = f"{tag}_{fr['step']:05d}"
      lines = label_lines(fr["labels"])
      ntr = sum(l["src"] == "track" for l in fr["labels"])
      nch = sum(l["src"] == "track" and l["changed"] for l in fr["labels"])
      tinfo = []
      for tid in fr["tracks"]:
        t = tr_by[tid]
        tinfo.append({"tid": tid, "card": t["card"], "side": "opp" if t["side"] == 1 else "own", "source": t["source"],
                      "flag": t["kind"]})
      row = {"game": tag, "game_name": g["name"], "step": fr["step"], "frame_index": g["frame_of_step"][fr["step"]],
             "pts": round(g["pts_of_step"][fr["step"]], 4), "t_game": round(fr["T"], 3),
             "n_labels": len(lines), "n_teacher": sum(l["src"] == "teacher" for l in fr["labels"]),
             "n_relabel_boxes": ntr, "n_relabel_changed": nch, "n_teacher_suppressed": fr["n_supp"],
             "tracks": tinfo, "risk": fr.get("risk", [])}
      gs["frames"] += 1
      if fr["drops"]:
        rules = sorted({d.split(":")[0] for d in fr["drops"]})
        for r_ in rules:
          gs["drop_" + r_] += 1
          S["drop_rule_frames"][r_] += 1
        if len(rules) == 1:
          S["drop_only_rule_frames"][rules[0]] += 1
        for d in fr["drops"]:
          k, _, v = d.partition(":")
          if k == "implausible":
            S["implausible_classes"][v] += 1
          if k == "nobox":
            S["nobox_cards"][v] += 1
        (root / "dropped_labels" / tag).mkdir(parents=True, exist_ok=True)
        (root / "dropped_labels" / tag / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        dman.write(json.dumps({**row, "image_src": f"_frames/{tag}/{fr['step']:05d}.jpg", "drops": fr["drops"]}) + "\n")
        continue
      gs["kept"] += 1
      gs["kept_with_relabel"] += bool(ntr)
      gs["relabel_boxes"] += ntr
      gs["relabel_changed"] += nch
      gs["kept_risk"] += bool(row["risk"])
      img = root / "images/part2" / tag / f"{stem}.jpg"
      src = root / "_frames" / tag / f"{fr['step']:05d}.jpg"
      if not img.exists():
        os.link(src, img)
      (root / "images/part2" / tag / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
      man.write(json.dumps({"image": f"images/part2/{tag}/{stem}.jpg", **row}) + "\n")
      for l in fr["labels"]:
        if l["src"] == "track":
          t = tr_by[l["tid"]]
          kept_boxes[l["tid"]] += 1
    for t in g["tracks"]:
      c = card_game[(t["card"], t["side"])][tag]
      c["tracks"] += 1
      c["boxes"] += t["n"]
      c["kept_boxes"] += kept_boxes.get(t["id"], 0)
      c["flag_" + (t["kind"] or "plain")] += 1
    for p in g["plays"]:
      if p["single"]:
        seeds[("opp" if p["side"] == 1 else "own")][p.get("seed", "none")] += 1
        trk = tr_by.get(p.get("track")) if p.get("track") is not None else None
        play_index[(tag, round(p["t"], 2), p["card"], p["side"])] = (p, trk, kept_boxes.get(p.get("track"), 0))
        c = card_game[(p["card"], p["side"])][tag]
        c["plays"] += 1
        c["seed_" + p.get("seed", "none")] += 1
    S["games"][tag] = dict(gs)
  man.close(); dman.close()
  # never-recognised plays (base detector, analysis of 11-17)
  nr = {"definition": "opponent troop/building plays with raw_enemy_0.1 == None (no raw enemy box of the card's class "
                      "conf >= 0.1 within 4 cells, -0.3..+6 s), from rawbox_analysis.json / rawboxes_analysis_base.json",
        "plays": 0, "single_unit": 0, "with_track": 0, "with_kept_track_boxes": 0, "no_box_seed": 0, "not_single": 0,
        "by_card": defaultdict(Counter)}
  for path in (R.C1107 / "rawbox_analysis.json", R.CBBD / "rawboxes_analysis_base.json"):
    for p in json.load(open(path))["plays"]:
      if p["spell"] or p["raw_enemy_0.1"] is not None:
        continue
      base = R.split_card(p["card"])[0]
      nr["plays"] += 1
      c = nr["by_card"][base]
      c["n"] += 1
      hit = play_index.get((p["battle"], round(p["t"], 2), base, 1))
      if hit is None:
        nr["not_single"] += 1; c["not_single"] += 1
        continue
      nr["single_unit"] += 1
      pl, trk, kb = hit
      if trk is not None:
        nr["with_track"] += 1; c["track"] += 1
        nr["with_kept_track_boxes"] += kb > 0
        c["kept_boxes"] += kb
      else:
        nr["no_box_seed"] += 1; c["no_seed"] += 1
  nr["by_card"] = {k: dict(v) for k, v in nr["by_card"].items()}
  S["never_recognised"] = nr
  S["seeds"] = {k: dict(v) for k, v in seeds.items()}
  S["card_game"] = {f"{c}|{'opp' if s == 1 else 'own'}": {g: dict(v) for g, v in d.items()}
                    for (c, s), d in sorted(card_game.items())}
  S["totals"] = {"frames": sum(g["frames"] for g in S["games"].values()),
                 "kept": sum(g.get("kept", 0) for g in S["games"].values()),
                 "relabel_boxes_kept": sum(g.get("relabel_boxes", 0) for g in S["games"].values()),
                 "relabel_changed_kept": sum(g.get("relabel_changed", 0) for g in S["games"].values())}
  for k in ("drop_rule_frames", "drop_only_rule_frames", "implausible_classes", "nobox_cards"):
    S[k] = dict(S[k].most_common())
  (root / "STATS.json").write_text(json.dumps(S, indent=1))
  print(json.dumps({k: S[k] for k in ("totals", "drop_rule_frames", "drop_only_rule_frames", "seeds")}, indent=1))
  print(json.dumps({k: v for k, v in S["never_recognised"].items() if k != "by_card"}))


if __name__ == "__main__":
  main()
