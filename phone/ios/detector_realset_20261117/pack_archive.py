"""Write README.md into the bundle (from bundle_manifest.json + loader_check.json), then tar.gz the bundle, split the
archive into parts of at most 9,000,000 bytes and write SHA256SUMS (whole archive + every part) and archive_info.json.

Reassemble on the server:  cat realset_bundle_20261117.tar.gz.part* > realset_bundle_20261117.tar.gz
                           sha256sum -c SHA256SUMS   (macOS: shasum -a 256 -c SHA256SUMS)
                           tar xzf realset_bundle_20261117.tar.gz      -> realset_bundle/
Nothing is uploaded.
Usage: ~/venvs/katacr-mac/bin/python -I pack_archive.py [--out DIR]
"""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

PART = 9_000_000
NAME = "realset_bundle_20261117"


def sha(p):
  h = hashlib.sha256()
  with open(p, "rb") as f:
    for b in iter(lambda: f.read(1 << 20), b""):
      h.update(b)
  return h.hexdigest()


def readme(man, lc):
  f, r, sb = man["frames"], man["rules"], man["set_B_stats"]
  L = [f"# {NAME}: real-frame detector fine-tune bundle (KataCR layout)", "",
       "Built 2026-11-17 offline by `katacr_phone_io/ios/detector_realset_20261117/pack_build.py`; nothing in the inputs was changed.", "",
       "## Split (fixed)",
       f"- TRAIN = set A (clock-anchored auto labels) frames of the 8 games of 2026-11-07 ({', '.join(man['split']['train']['A_clock_games_2026-11-07'])}) + set B (Roboflow real screenshots) `train`.",
       "- VAL = set B `val`.",
       f"- TEST, **not in this bundle**: set A games of 2026-10-14 ({', '.join(man['split']['test_not_packed']['A_clock_games_2026-10-14'])}) + set B `test`. "
       "Asserted at build time: no source path / game tag of TEST, no source byte-identical (sha256) to any TEST image, B groups and Roboflow sources disjoint from B test.", "",
       "## Layout",
       "- `images/part2/train_games/<battle tag>/<tag>_<step>.jpg` + `.txt`  (set A)",
       "- `images/part2/train_rf/*.jpg` + `.txt`, `images/part2/val_rf/*.jpg` + `.txt`  (set B)",
       "- `train.txt`, `val.txt`: image paths `./images/part2/...` relative to the bundle root (ultralytics resolves `./` against the list file's folder).",
       "- Label line: `global_class_idx cx cy w h bel` (normalised, bel 1 = enemy), KataCR global class list "
       f"({man['katacr_class_list']['n']} names, sha256 of the JSON name list `{man['katacr_class_list']['sha256_of_json_names']}`, "
       f"label_list.py sha256 `{man['katacr_class_list']['label_list_py_sha256']}`). Each detector keeps only its own classes when loading.",
       "- `bundle_manifest.json`: per image source set, game / Roboflow group, flags, selection reason, source sha256; counts per class and side; split; rules.", "",
       "## Selection rules",
       f"- Set A: every frame with a risk flag dropped (flags in the 8 train games: {r['A']['risk_flag_counts']}). "
       f"Thinning: {r['A']['thinning']}. Extra: {r['A']['extra']} (no track reached the cap).",
       f"- Set B: {r['B']['dropped']} dropped; 2v2 kept.",
       f"- Images: {'re-encoded JPEG q%d, no resize' % r['images']['jpeg_quality'] if r['images']['reencoded'] else 'copied as stored'} "
       f"(stored {r['images']['stored_bytes'] / 1e6:.1f} MB -> q88 {r['images']['q88_bytes'] / 1e6:.1f} MB, saving {r['images']['saving']:.1%} > 25 %). Labels byte-identical to the inputs"
       + (" except the removed phantom spell lines (below)." if r.get("phantom_spells") else "."), "",
       "## Counts", "| part | frames |", "|---|---|"]
  for g, n in f["train_games"].items():
    L.append(f"| train_games/{g} | {n} |")
  L += [f"| train_games total | {f['train_games_total']} |", f"| train_rf | {f['train_rf']} (B train {sb['train']['frames']}: dropped {sb['train']['dropped']} = layout_shifted {sb['train']['dropped_layout_shifted']}, has_unmapped {sb['train']['dropped_has_unmapped']} (overlapping); 2v2 kept {sb['train']['kept_2v2']}) |",
        f"| val_rf | {f['val_rf']} (B val {sb['val']['frames']}: dropped {sb['val']['dropped']} = layout_shifted {sb['val']['dropped_layout_shifted']}, has_unmapped {sb['val']['dropped_has_unmapped']}; 2v2 kept {sb['val']['kept_2v2']}) |",
        f"| **train / val** | **{f['train_total']} / {f['val_total']}** |", ""]
  bs = man["boxes_by_side"]
  L += ["Boxes (global list, all classes): " + "; ".join(f"{sp}: own {v['own']}, enemy {v['enemy']} (units own {v['own_units']}, enemy {v['enemy_units']})" for sp, v in bs.items()), ""]
  L += ["## Loader check (KataCR `verify_image_label`, unpatched)", "| detector | split | files ok | raised | boxes | enemy units | own units |", "|---|---|---|---|---|---|---|"]
  for dn, rd in lc["detectors"].items():
    for sp, x in rd.items():
      L.append(f"| {dn} | {sp} | {x.get('ok', 0)} | {x.get('raised', 0)} | {x['boxes_total']} | {x['enemy_units']} | {x['own_units']} |")
  nraise = sum(x.get("raised", 0) for rd in lc["detectors"].values() for x in rd.values())
  L += ["", ("No label file raises." if not nraise else
        f"{nraise} files raise: KataCR's reader fails with AxisError when no box survives the detector's class filter. "
        "`pack_smoke_train.py` patches that in process (empty label)."), "",
        "Train boxes of selected classes (enemy / own):", "| class | detector1 | detector2 |", "|---|---|---|"]
  keys = lc["key_classes"] + lc["evolution_classes_present"]
  for k in keys:
    c1 = lc["detectors"]["detector1"]["train"]["key"].get(k)
    c2 = lc["detectors"]["detector2"]["train"]["key"].get(k)
    fmt = lambda c: f"{c['enemy']} / {c['own']}" if c else "-"
    L.append(f"| {k} | {fmt(c1)} | {fmt(c2)} |")
  ph = r.get("phantom_spells")
  if ph:
    L += ["", "## Phantom spell labels removed (set A)",
          "The set-A teacher labels contain `earthquake` / `giant-snowball` boxes, mostly in the first 3 s of a game "
          "(battle-start overlay detected as a spell). Every such box was deleted when neither deck of that game has the "
          "card; boxes are kept where a deck has it. All other labels are byte-identical to the input.",
          f"- removed per game: {ph['removed_boxes']}  (total {ph['removed_total']})",
          f"- kept (card in a deck): {ph['kept_boxes_card_in_deck']}",
          f"- frames modified: {ph['frames_modified']}; frames dropped because no label was left: "
          f"{len(ph['frames_dropped_empty'])} ({', '.join(Path(d['image']).stem for d in ph['frames_dropped_empty'])})"]
    if ph.get("prebattle_dropped"):
      pb = ph["prebattle_dropped"]
      L += [f"- non-arena frames dropped (--drop-prebattle): {len(pb)} set-A frames without any king / queen tower box "
            f"(all at t_game <= {max(d['t_game'] for d in pb):.2f} s; matchmaking / loading / VS screens with spurious "
            "labels): " + ", ".join(Path(d["image"]).stem for d in pb)]
  else:
    L += ["", "## Known label issue (not changed)",
          "Set A teacher labels contain `earthquake` / `giant-snowball` boxes although the decks lack those cards; "
          "rebuild with pack_build.py --drop-phantom-spells to remove them."]
  if not (ph and ph.get("prebattle_dropped") is not None):
    root = Path(lc.get("_bundle", "")) if lc.get("_bundle") else None
    towerless = [im for im in man["images"] if im["set"] == "A_clock" and root is not None and not any(
        x.split()[0] in ("0", "1") for x in (root / im["path"]).with_suffix(".txt").read_text().splitlines() if x.strip())]
    if towerless:
      L += ["", "## Known remaining issue (not changed)",
            f"{len(towerless)} set-A frames (all at t_game <= {max(im['t_game'] for im in towerless):.1f} s) have no king / "
            "queen tower box: they are matchmaking / loading / VS screens, not arena frames, and their labels (hog-rider, "
            "fireball, skeleton, emote, clock, ...) are spurious. `pack_build.py --drop-phantom-spells --drop-prebattle` "
            "drops them: " + ", ".join(Path(im["path"]).stem for im in towerless)]
  L += ["", "## Training", "Warm start example (real frames only; the author's 35 % real / 65 % synthetic mix needs the generator and is a server job): "
        "`pack_smoke_train.py` (copies the checkpoint, asserts class names/order = checkpoint = data.yaml, applies the empty-label patches)."]
  return "\n".join(L) + "\n"


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", type=Path, default=Path("/Users/leyanwang/tools/datasets/realset_bundle_20261117"))
  a = ap.parse_args()
  root = a.out / "realset_bundle"
  arch = a.out / "archive"
  assert not arch.exists(), f"{arch} exists"
  man = json.load(open(root / "bundle_manifest.json"))
  lc = json.load(open(a.out / "loader_check.json"))
  lc["_bundle"] = str(root)
  rd = root / "README.md"
  assert not rd.exists()
  rd.write_text(readme(man, lc))
  arch.mkdir()
  tgz = arch / f"{NAME}.tar.gz"
  files = sorted(p for p in root.rglob("*") if p.is_file())
  assert not any(p.name.endswith(".cache") for p in files)
  with tarfile.open(tgz, "w:gz", compresslevel=6) as tf:
    for p in files:
      ti = tf.gettarinfo(str(p), arcname=str(Path("realset_bundle") / p.relative_to(root)))
      ti.uid = ti.gid = 0
      ti.uname = ti.gname = ""
      with open(p, "rb") as fh:
        tf.addfile(ti, fh)
  parts = []
  with open(tgz, "rb") as f:
    i = 0
    while True:
      b = f.read(PART)
      if not b:
        break
      pp = arch / f"{NAME}.tar.gz.part{i:03d}"
      pp.write_bytes(b)
      parts.append(pp)
      i += 1
  assert all(p.stat().st_size <= PART for p in parts)
  sums = [(sha(tgz), tgz.name)] + [(sha(p), p.name) for p in parts]
  (arch / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for h, n in sums))
  # reassembly check
  h = hashlib.sha256()
  for p in parts:
    h.update(p.read_bytes())
  assert h.hexdigest() == sums[0][0]
  info = {"archive": tgz.name, "archive_bytes": tgz.stat().st_size, "archive_sha256": sums[0][0], "n_parts": len(parts),
          "part_max_bytes": PART, "bundle_files": len(files), "bundle_bytes": sum(p.stat().st_size for p in files)}
  (arch / "archive_info.json").write_text(json.dumps(info, indent=1))
  print(json.dumps(info, indent=1))


if __name__ == "__main__":
  main()
