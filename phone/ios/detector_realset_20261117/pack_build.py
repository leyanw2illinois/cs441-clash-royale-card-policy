"""Build the real-frame detector fine-tune bundle (train / val, KataCR layout) from the two 2026-11-17 real sets.

Inputs (read only, never modified):
  A  /Users/leyanwang/tools/datasets/realset_clock_20261117  clock-anchored auto labels of 13 recorded games
     (manifest.jsonl + _labels/<tag>.pkl for the per-box relabel info: tid, orig class / side / conf, 'changed')
  B  /Users/leyanwang/tools/datasets/realset_rf_20261117     Roboflow real screenshots (manifest.jsonl, train/val/test)
Split (fixed):
  TRAIN = A frames of the 8 games of 2026-11-07 + B train;  VAL = B val;
  TEST  = A frames of the 5 games of 2026-10-14 + B test  -> never written; asserted by path, tag and source sha256.
Selection:
  A: frames with any risk flag dropped (all A risk flags are 'untracked_building:<card>').  Base = greedy time
     thinning per game (keep a frame when >= 0.35 s after the last kept one, i.e. every 2nd 5 fps frame, ~0.4 s).
     Extra = clean frames not in the base that hold a relabel-track box with changed = True (class or side differs
     from the teacher box, or teacher conf < 0.5; build_labels.py), capped at 60 per track, evenly spaced.
  B: frames with layout_shifted or has_unmapped dropped; 2v2 kept.
Images: re-encoded JPEG q88 (no resize) if that shrinks the selected images by > 25 % vs the stored files, else copied
  byte for byte.  Never hard links (KataCR's verify_image_label may rewrite a corrupt JPEG in place).  Labels copied
  byte for byte, except with --drop-phantom-spells (used for the final bundle): set A lines of earthquake (50) /
  giant-snowball (27) are deleted unless a deck of that game has the card (team_deck / opp_deck in _labels/<tag>.pkl),
  and a frame left with no label is dropped (none of the selected frames was empty before).
Output: OUT/realset_bundle/{images/part2/{train_games/<tag>,train_rf,val_rf},train.txt,val.txt,bundle_manifest.json,
  README.md} and OUT/pack_build_report.json.
Usage: ~/venvs/katacr-mac/bin/python -I pack_build.py --drop-phantom-spells [--out DIR]
"""
import argparse
import hashlib
import json
import os
import pickle
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

KATACR = Path("/Users/leyanwang/tools/KataCR")
sys.path.insert(0, str(KATACR))
from katacr.constants.label_list import idx2unit  # noqa: E402

A_ROOT = Path("/Users/leyanwang/tools/datasets/realset_clock_20261117")
B_ROOT = Path("/Users/leyanwang/tools/datasets/realset_rf_20261117")
TRAIN_GAMES = ["08PY92C2CQGP", "09QPPRV99YVL", "089Y9898YYQY", "00YYYY9R99J0", "00YYYY9RYPJU", "00YYYY9RLGGV",
               "00GYYPUY2LRC", "00YYYY9QPUPV"]
TEST_GAMES = ["00YYY0RULR89", "00YYY0RUQVLR", "00YYY0RURCUQ", "00YYY0RUC80J", "09C9CLJGPP88"]
MIN_GAP_S = 0.35
CAP_PER_TRACK = 60
QUALITY = 88
REENCODE_MIN_SAVING = 0.25
PHANTOM_SPELLS = {27: "giant-snowball", 50: "earthquake"}   # global idx -> card; removed from set A when no deck has it
W, H = 576, 896
NON_UNIT = {"king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower", "dagger-duchess-tower-bar",
            "tower-bar", "king-tower-bar", "bar", "bar-level", "clock", "emote", "text", "elixir", "selected",
            "skeleton-king-bar", "evolution-symbol", "ice-spirit-evolution-symbol", "skeleton-king-skill"}


def sha256_file(p):
  h = hashlib.sha256()
  with open(p, "rb") as f:
    for b in iter(lambda: f.read(1 << 20), b""):
      h.update(b)
  return h.hexdigest()


def class_list_hash():
  names = [idx2unit[i] for i in range(len(idx2unit))]
  return names, hashlib.sha256(json.dumps(names).encode()).hexdigest()


def even_pick(seq, k):
  if len(seq) <= k:
    return list(seq)
  n = len(seq)
  return [seq[round(i * (n - 1) / (k - 1))] for i in range(k)]


def kept_box(l):   # same clip / 2 px rule as write_dataset.label_lines
  x0, y0, x1, y1 = l["xyxy"]
  return min(float(W), x1) - max(0.0, x0) >= 2 and min(float(H), y1) - max(0.0, y0) >= 2


def deck_bases(pk):
  out = set()
  for c in list(pk["team_deck"]) + list(pk["opp_deck"]):
    for suf in ("-ev1", "-ev2", "-hero"):
      if c.endswith(suf):
        c = c[: -len(suf)]
    out.add(c)
  return out


def select_a(drop_phantom, drop_prebattle=False):
  rows = [json.loads(l) for l in open(A_ROOT / "manifest.jsonl")]
  games = {r["game"] for r in rows}
  assert games == set(TRAIN_GAMES) | set(TEST_GAMES), games
  assert not set(TRAIN_GAMES) & set(TEST_GAMES)
  sel, per_game, risk_flags = [], {}, Counter()
  card = defaultdict(Counter)
  tids = defaultdict(set)
  phantom = {"removed_boxes": defaultdict(Counter), "kept_boxes_card_in_deck": defaultdict(Counter),
             "frames_dropped_empty": [], "frames_modified": 0}
  prebattle = []
  for g in TRAIN_GAMES:
    pk = pickle.load(open(A_ROOT / "_labels" / f"{g}.pkl", "rb"))
    decks = deck_bases(pk)
    fr_by_step = {f["step"]: f for f in pk["frames"]}
    tr_by = {t["id"]: t for t in pk["tracks"]}
    grows = sorted([r for r in rows if r["game"] == g], key=lambda r: r["t_game"])
    risky = [r for r in grows if r["risk"]]
    for r in risky:
      risk_flags.update(r["risk"])
    clean = [r for r in grows if not r["risk"]]
    base, last = set(), -1e9
    for r in clean:
      if r["t_game"] - last >= MIN_GAP_S - 1e-6:
        base.add(r["step"])
        last = r["t_game"]
    cand = defaultdict(list)     # tid -> steps (time order) of clean non-base frames with a changed box of the track
    for r in clean:
      if r["step"] in base:
        continue
      fr = fr_by_step[r["step"]]
      for tid in sorted({l["tid"] for l in fr["labels"] if l["src"] == "track" and l["changed"]}):
        cand[tid].append(r["step"])
    extra, capped = set(), {}
    for tid, steps in cand.items():
      pick = even_pick(steps, CAP_PER_TRACK)
      if len(steps) > CAP_PER_TRACK:
        capped[tid] = (len(steps), tr_by[tid]["card"])
      extra |= set(pick)
    keep = base | extra
    for r in clean:
      if r["step"] not in keep:
        continue
      fr = fr_by_step[r["step"]]
      txt = (A_ROOT / r["image"]).with_suffix(".txt")
      nlines = sum(1 for x in txt.read_text().splitlines() if x.strip())
      assert nlines == r["n_labels"], (txt, nlines, r["n_labels"])
      label_text, removed = None, Counter()
      if drop_phantom:
        src_lines = txt.read_text().splitlines()
        keep_lines = []
        for x in src_lines:
          if not x.strip():
            continue
          ci = int(x.split()[0])
          if ci in PHANTOM_SPELLS:
            if PHANTOM_SPELLS[ci] in decks:
              phantom["kept_boxes_card_in_deck"][g][PHANTOM_SPELLS[ci]] += 1
            else:
              removed[PHANTOM_SPELLS[ci]] += 1
              continue
          keep_lines.append(x)
        if removed:
          phantom["removed_boxes"][g].update(removed)
          if not keep_lines:
            phantom["frames_dropped_empty"].append({"image": r["image"], "t_game": r["t_game"], "removed": dict(removed)})
            keep.discard(r["step"])
            continue
          phantom["frames_modified"] += 1
          label_text = "\n".join(keep_lines) + "\n"
      if drop_prebattle:   # no king / queen tower box -> matchmaking / loading / VS screen, not an arena frame
        cur = label_text if label_text is not None else txt.read_text()
        if not any(x.split()[0] in ("0", "1") for x in cur.splitlines() if x.strip()):
          prebattle.append({"image": r["image"], "t_game": r["t_game"]})
          keep.discard(r["step"])
          continue
      for l in fr["labels"]:
        if l["src"] != "track" or not kept_box(l):
          continue
        t = tr_by[l["tid"]]
        key = f"{t['card']}|{'opp' if t['side'] == 1 else 'own'}|{t['kind'] or 'plain'}"
        c = card[key]
        c["boxes"] += 1
        c["changed"] += l["changed"]
        c["class_changed"] += l["cls"] != l["orig_cls"]
        c["side_changed"] += l["bel"] != l["orig_bel"]
        c["teacher_conf_lt_0.5"] += l["orig_conf"] < 0.5
        tids[key].add((g, l["tid"]))
      sel.append({"src": str(A_ROOT / r["image"]), "set": "A_clock", "game": g, "game_name": r["game_name"],
                  "step": r["step"], "t_game": r["t_game"], "selected_by": "base" if r["step"] in base else "extra",
                  "n_labels": r["n_labels"], "n_relabel_boxes": r["n_relabel_boxes"],
                  "n_relabel_changed": r["n_relabel_changed"],
                  "tracks": [t["card"] + ("/" + t["flag"] if t["flag"] else "") + "@" + t["side"] for t in r["tracks"]],
                  **({"label_text": label_text, "labels_removed": dict(removed)} if label_text is not None else {})})
    per_game[g] = {"manifest_frames": len(grows), "risk_dropped": len(risky), "clean": len(clean), "base": len(base),
                   "extra": len(extra), "phantom_emptied_dropped": sum(1 for d in phantom["frames_dropped_empty"]
                                                                       if f"/{g}/" in d["image"]),
                   "selected": len(keep), "tracks_with_extra_candidates": len(cand),
                   "tracks_capped": {str(k): v for k, v in capped.items()}}
  per_card = {}
  for k, c in sorted(card.items(), key=lambda kv: -kv[1]["boxes"]):
    per_card[k] = dict(c) | {"tracks": len(tids[k])}
  phantom["removed_boxes"] = {g: dict(c) for g, c in phantom["removed_boxes"].items()}
  phantom["kept_boxes_card_in_deck"] = {g: dict(c) for g, c in phantom["kept_boxes_card_in_deck"].items()}
  tot = Counter()
  for c in phantom["removed_boxes"].values():
    tot.update(c)
  phantom["removed_total"] = dict(tot)
  if drop_phantom:
    phantom["prebattle_dropped"] = prebattle if drop_prebattle else None
  return sel, per_game, dict(risk_flags), per_card, (phantom if drop_phantom else None)


def select_b():
  rows = [json.loads(l) for l in open(B_ROOT / "manifest.jsonl")]
  sel, stats = [], defaultdict(Counter)
  for r in rows:
    s = r["split"]
    st = stats[s]
    st["frames"] += 1
    st["2v2"] += r["is_2v2"]
    if s == "test":
      continue
    if r["layout_shifted"] or r["has_unmapped"]:
      st["dropped_layout_shifted"] += r["layout_shifted"]
      st["dropped_has_unmapped"] += r["has_unmapped"]
      st["dropped"] += 1
      continue
    st["kept"] += 1
    st["kept_2v2"] += r["is_2v2"]
    sel.append({"src": str(B_ROOT / r["image"]), "set": "B_roboflow", "split": s, "group": r["group"],
                "rf_source": r["source"], "is_2v2": r["is_2v2"], "n_evolution": r["n_evolution"],
                "n_hero": r["n_hero"], "n_gt": r["n_gt"], "n_pseudo": r["n_pseudo"]})
  return sel, {k: dict(v) for k, v in stats.items()}, rows


def test_sources(b_rows):
  files = []
  for g in TEST_GAMES:
    files += sorted((A_ROOT / "images/part2" / g).glob("*.jpg"))
  files += [B_ROOT / r["image"] for r in b_rows if r["split"] == "test"]
  files += sorted((B_ROOT / "images/part2/test").glob("*.jpg"))
  return sorted(set(files))


def count_labels(txts):
  per = defaultdict(lambda: [0, 0])    # name -> [own, enemy]
  for t in txts:
    for line in Path(t).read_text().splitlines():
      if line.strip():
        p = line.split()
        per[idx2unit[int(p[0])]][int(float(p[5]))] += 1
  return {k: {"own": v[0], "enemy": v[1]} for k, v in sorted(per.items(), key=lambda kv: -sum(kv[1]))}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", type=Path, default=Path("/Users/leyanwang/tools/datasets/realset_bundle_20261117"))
  ap.add_argument("--drop-phantom-spells", action="store_true",
                  help="set A: delete earthquake / giant-snowball boxes unless a deck of that game has the card; "
                       "drop frames this leaves without any label")
  ap.add_argument("--drop-prebattle", action="store_true",
                  help="set A: drop frames without any king-tower / queen-tower box (VS / loading / matchmaking screens "
                       "at battle start); needs --drop-phantom-spells")
  a = ap.parse_args()
  import cv2
  root = a.out / "realset_bundle"
  assert not root.exists(), f"{root} exists; refusing to overwrite"
  names, chash = class_list_hash()

  sel_a, per_game, risk_flags, per_card, phantom = select_a(a.drop_phantom_spells, a.drop_prebattle)
  sel_b, b_stats, b_rows = select_b()

  # ---- destination paths
  for s in sel_a:
    s["split"] = "train"
    s["path"] = f"images/part2/train_games/{s['game']}/{Path(s['src']).name}"
  for s in sel_b:
    s["path"] = f"images/part2/{'train_rf' if s['split'] == 'train' else 'val_rf'}/{Path(s['src']).name}"
  allsel = sel_a + sel_b
  assert len({s["path"] for s in allsel}) == len(allsel)

  # ---- leakage asserts: path / tag / byte identity against every TEST file
  tests = test_sources(b_rows)
  test_paths = {str(p) for p in tests}
  print(f"hashing {len(tests)} test images + {len(allsel)} selected images ...", flush=True)
  test_hash = {sha256_file(p) for p in tests}
  for s in allsel:
    assert s["src"] not in test_paths, s["src"]
    assert not any(g in s["src"] or g in s["path"] for g in TEST_GAMES), s["src"]
    assert "/images/part2/test/" not in s["src"], s["src"]
    s["src_sha256"] = sha256_file(s["src"])
    assert s["src_sha256"] not in test_hash, ("byte-identical to a TEST image", s["src"])
  b_test_groups = {r["group"] for r in b_rows if r["split"] == "test"}
  assert not {s["group"] for s in sel_b} & b_test_groups
  b_test_src = {r["source"] for r in b_rows if r["split"] == "test"}
  assert not {s["rf_source"] for s in sel_b} & b_test_src

  # ---- write images (re-encode decision over the whole selection) + labels
  orig_bytes = sum(os.path.getsize(s["src"]) for s in allsel)
  enc = {}
  new_bytes = 0
  for s in allsel:
    im = cv2.imread(s["src"])
    assert im is not None and im.shape[:2] == (H, W), (s["src"], None if im is None else im.shape)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
    assert ok
    new_bytes += len(buf)
    enc[s["path"]] = buf
  saving = 1 - new_bytes / orig_bytes
  reencode = saving > REENCODE_MIN_SAVING
  print(f"stored {orig_bytes / 1e6:.1f} MB, q{QUALITY} {new_bytes / 1e6:.1f} MB, saving {saving:.1%} -> "
        f"{'re-encode' if reencode else 'copy'}", flush=True)
  for s in allsel:
    dst = root / s["path"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    if reencode:
      dst.write_bytes(enc[s["path"]].tobytes())
    else:
      shutil.copyfile(s["src"], dst)
    with open(dst, "rb") as f:
      f.seek(-2, 2)
      assert f.read() == b"\xff\xd9", dst
    if "label_text" in s:
      dst.with_suffix(".txt").write_text(s.pop("label_text"))
      src_l = [x for x in Path(s["src"]).with_suffix(".txt").read_text().splitlines() if x.strip()]
      dst_l = [x for x in dst.with_suffix(".txt").read_text().splitlines() if x.strip()]
      assert len(src_l) - len(dst_l) == sum(s["labels_removed"].values()) and set(dst_l) <= set(src_l)
    else:
      shutil.copyfile(Path(s["src"]).with_suffix(".txt"), dst.with_suffix(".txt"))
      assert dst.with_suffix(".txt").read_bytes() == Path(s["src"]).with_suffix(".txt").read_bytes()
  del enc

  train = [s for s in allsel if s["split"] == "train"]
  val = [s for s in allsel if s["split"] == "val"]
  (root / "train.txt").write_text("".join(f"./{s['path']}\n" for s in train))
  (root / "val.txt").write_text("".join(f"./{s['path']}\n" for s in val))

  counts = {sp: count_labels([root / Path(s["path"]).with_suffix(".txt") for s in lst])
            for sp, lst in (("train", train), ("val", val))}
  side_tot = {sp: {"own": sum(v["own"] for v in c.values()), "enemy": sum(v["enemy"] for v in c.values()),
                   "own_units": sum(v["own"] for k, v in c.items() if k not in NON_UNIT),
                   "enemy_units": sum(v["enemy"] for k, v in c.items() if k not in NON_UNIT)}
              for sp, c in counts.items()}
  frames = {"train_games": {g: sum(s.get("game") == g for s in train) for g in TRAIN_GAMES},
            "train_rf": sum(s["set"] == "B_roboflow" for s in train), "val_rf": len(val),
            "train_total": len(train), "val_total": len(val)}
  frames["train_games_total"] = sum(frames["train_games"].values())
  empty = {sp: sum(1 for s in lst if not (root / Path(s["path"]).with_suffix(".txt")).read_text().strip())
           for sp, lst in (("train", train), ("val", val))}

  split_def = {"train": {"A_clock_games_2026-11-07": TRAIN_GAMES, "B_roboflow": "train"},
               "val": {"B_roboflow": "val"},
               "test_not_packed": {"A_clock_games_2026-10-14": TEST_GAMES, "B_roboflow": "test"}}
  rules = {"A": {"risk_flags_dropped": "any (all are untracked_building:<card>)", "risk_flag_counts": risk_flags,
                 "thinning": f"greedy per game by t_game, keep if >= {MIN_GAP_S} s after last kept (~every 2nd frame)",
                 "extra": "clean non-base frames with a relabel-track box changed=True (class or side != teacher, "
                          f"or teacher conf < 0.5), <= {CAP_PER_TRACK} per track, evenly spaced"},
           "B": {"dropped": "layout_shifted or has_unmapped", "2v2": "kept"},
           "images": {"reencoded": reencode, "jpeg_quality": QUALITY if reencode else None, "resize": False,
                      "stored_bytes": orig_bytes, "q88_bytes": new_bytes, "saving": round(saving, 4)},
           "labels": "copied byte for byte (global_class_idx cx cy w h bel, bel 1 = enemy)" + (
               "; set A: earthquake / giant-snowball lines deleted when no deck of the game has the card, frames left "
               "without labels dropped" if phantom else ""),
           "phantom_spells": phantom}
  man = {"created": "2026-11-17", "bundle": "realset_bundle_20261117",
         "katacr_class_list": {"n": len(names), "sha256_of_json_names": chash,
                               "label_list_py_sha256": sha256_file(KATACR / "katacr/constants/label_list.py")},
         "split": split_def, "rules": rules, "frames": frames, "empty_label_files": empty,
         "boxes_by_side": side_tot, "counts_per_class_side": counts,
         "set_A_per_game": per_game, "set_A_relabel_boxes_per_card_side_kind": per_card, "set_B_stats": b_stats,
         "leak_check": {"test_images_hashed": len(tests), "asserts": ["src path not a TEST path",
                        "no TEST game tag in src/dst", "src sha256 not equal to any TEST image sha256",
                        "B group and Roboflow source disjoint from B test"], "passed": True},
         "images": [{k: v for k, v in s.items()} for s in allsel]}
  json.dump(man, open(root / "bundle_manifest.json", "w"), indent=1)
  rep = {k: v for k, v in man.items() if k != "images"}
  json.dump(rep, open(a.out / "pack_build_report.json", "w"), indent=1)
  print(json.dumps({"frames": frames, "boxes_by_side": side_tot, "empty": empty, "reencode": reencode,
                    "saving": saving, "set_B": b_stats}, indent=1))


if __name__ == "__main__":
  main()
