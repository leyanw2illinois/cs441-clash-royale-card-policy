"""Live wiring == benchmark rule?  (offline, cached dev frames, no phone)

Builds the live runner's SARBuilder configuration, installs
``LiveUnitPostprocess`` exactly as ``LiveModelRuntime`` does, feeds cached
frames with their capture times and the replay's own plays (as the live loop
feeds its confirmed plays), and checks per frame that

* the policy state keeps the author's unit format (no helper keys), and
* (class, side, position) of every unit equals the offline
  ``UnitPostprocessor`` applied to the same frame's unprocessed units.
"""
import argparse
import json
import sys
from pathlib import Path

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--variant", default="anchor_deck")
  p.add_argument("--game", default="09QPPRV99YVL_GoatedDude67")   # dev split
  p.add_argument("--seconds", type=float, default=60.0)
  p.add_argument("--output", type=Path, required=True)
  args = p.parse_args()
  import perception_extract as X
  import perception_truth as T
  import unit_postprocess as U
  X.offline_environment()
  game = [g for g in T.load_user_games(with_sar=False) if g.stem == args.game][0]
  if game.split != "dev":
    raise SystemExit("verification uses dev games only")
  rec = X.FullSarRecorder()
  from katacr.constants.label_list import idx2unit
  builder = rec.sar.state_builder
  raw_get_state = builder.get_state           # recorder-annotated, unprocessed
  live = U.LiveUnitPostprocess(rec.sar, args.variant)
  offline = U.UnitPostprocessor(U.parse_rules(args.variant), idx2unit=idx2unit, own_units=T.deck_units(T.OUR_DECK))
  plays = sorted((p.wall, p.card, p.cell) for p in game.team_plays())
  rec.reset()
  offline.reset()
  src = T.U_SOURCES[game.source]
  frames = X.cached_frames(T.DEFAULT_CACHE / src["cache"], game.walls[0], game.walls[0] + args.seconds, every=2)
  k, n, mismatches, extra_keys, changed = 0, 0, 0, 0, 0
  examples = []
  for wall, image in frames:
    while k < len(plays) and plays[k][0] <= wall:
      live.note_own_play(plays[k][1], plays[k][2], plays[k][0])
      offline.note_own_play(plays[k][1], plays[k][2], plays[k][0])
      k += 1
    live.set_now(wall)
    if rec.sar.update(image) is None:
      continue
    raw = raw_get_state()["unit_infos"]          # unprocessed (before the live wrapper)
    out = builder.get_state()["unit_infos"]      # what the policy would receive
    flat = [{"cls": u.get("cls"), "bel": u.get("bel"), "xy": u.get("xy"), **(u.get("_bench") or {})} for u in raw]
    expect = offline.process(flat, now=wall)
    got = [(u.get("cls"), u.get("bel"), [round(float(v), 3) for v in u["xy"]]) for u in out]
    want = [(u.get("cls"), u.get("bel"), [round(float(v), 3) for v in u["xy"]]) for u in expect]
    n += 1
    extra_keys += any(set(u) - {"xy", "cls", "bel", "body", "bar1", "bar2", "_bench"} for u in out)
    changed += got != [(u.get("cls"), u.get("bel"), [round(float(v), 3) for v in u["xy"]]) for u in raw]
    if got != want:
      mismatches += 1
      if len(examples) < 3:
        examples.append({"wall": wall, "live": got, "offline": want})
  rec.close()
  report = {"schema": "katacr.unit_postprocess_live_equivalence/v1", "phone_used": False, "variant": args.variant,
            "game": args.game, "frames": n, "frames_changed_by_postprocess": changed,
            "frames_live_vs_offline_mismatch": mismatches, "frames_with_helper_keys_leaked": extra_keys,
            "live_stats": dict(live.pp.stats), "examples": examples}
  args.output.write_text(json.dumps(report, indent=1, default=str))
  print(json.dumps(report, default=str)[:2000])


if __name__ == "__main__":
  main()
