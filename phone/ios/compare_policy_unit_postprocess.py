"""Does --unit-postprocess change what the policy decides?  (offline counterfactual)

Replays recorded Training Camp games through the live perception
configuration at a live-like cadence.  Every ready frame produces one state;
two identical policy instances receive the same history (the bot's real
plays from the live log as previous actions) except that one sees the author's
units and the other the post-processed units.  Per frame we compare the
policy's outputs: would it play now (delay <= --max-delay), which slot, which
cell, and P(delay <= max-delay).  No phone, no network.
"""
import argparse
import json
import sys
from pathlib import Path

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--recordings", nargs="+", required=True, help="keys of perception_truth.B_PAIRS")
  p.add_argument("--variant", default="anchor_deck")
  p.add_argument("--policy-dir", type=Path, required=True)
  p.add_argument("--policy-epoch", type=int, required=True)
  p.add_argument("--hz", type=float, default=2.5)
  p.add_argument("--max-delay", type=int, default=8)
  p.add_argument("--output", type=Path, required=True)
  args = p.parse_args()
  import perception_extract as X
  import perception_truth as T
  import unit_postprocess as U
  X.offline_environment()
  rec = X.FullSarRecorder()
  import training_camp_shadow as shadow
  from katacr.constants.label_list import idx2unit
  from policy_unit_filter import filter_policy_units
  policies = [shadow.PolicyRuntime(args.policy_dir, args.policy_epoch, 3.0) for _ in range(2)]
  report = {"schema": "katacr.policy_unit_postprocess_counterfactual/v1", "phone_used": False,
            "variant": args.variant, "policy_dir": str(args.policy_dir), "policy_epoch": args.policy_epoch,
            "max_delay": args.max_delay, "recordings": {}}
  rows_all = []
  for key in args.recordings:
    _split, live = T.B_PAIRS[key]
    t0, t1, plays = T.load_bot_plays(live)
    plays = [pl for pl in plays if pl.cell and pl.slot]
    rec.reset()
    for pol in policies:
      pol.reset_episode()
    pp = U.UnitPostprocessor(U.parse_rules(args.variant), idx2unit=idx2unit, own_units=T.deck_units(T.OUR_DECK))
    noted = used = 0
    last_ready = None
    rows = []
    for wall, image in X.mjpeg_frames([str(T.PHONE_DATA / key)], t0, t1, fps=args.hz):
      while noted < len(plays) and plays[noted].place_wall <= wall:
        pp.note_own_play(plays[noted].card, plays[noted].cell, plays[noted].place_wall)
        noted += 1
      updated = rec.sar.update(image)
      if updated is None:
        continue
      info, _ = updated
      ready, _reason = shadow._frame_readiness(info, int(len(info["arena"].get_data())))
      if not ready:
        continue
      state = rec.sar.state_builder.get_state(verbose=False)
      state, _ = filter_policy_units(state, idx2unit=idx2unit)
      raw = state["unit_infos"]
      flat = [{"cls": u.get("cls"), "bel": u.get("bel"), "xy": u.get("xy"), "_i": i, **(u.get("_bench") or {})}
              for i, u in enumerate(raw)]
      kept = pp.process(flat, now=wall)
      strip = lambda u: {k: v for k, v in u.items() if k != "_bench"}
      state_a = dict(state, unit_infos=[strip(u) for u in raw])
      units_b = []
      for u in kept:
        orig = strip(raw[u["_i"]])
        orig["cls"], orig["bel"] = u["cls"], u["bel"]
        units_b.append(orig)
      state_b = dict(state, unit_infos=units_b)
      changed = [(u.get("cls"), u.get("bel")) for u in state_a["unit_infos"]] != [(u.get("cls"), u.get("bel")) for u in units_b]
      # previous action: our play placed since the last ready frame (author format)
      action = {"card_id": 0, "xy": None}
      while used < len(plays) and plays[used].place_wall <= wall:
        if last_ready is None or plays[used].place_wall > last_ready:
          action = {"card_id": int(plays[used].slot), "xy": [float(plays[used].cell[0]), float(plays[used].cell[1])]}
        used += 1
      last_ready = wall
      for pol, st in zip(policies, (state_a, state_b)):
        pol.add_observation(st, action, 0.0)
      if policies[0].history_steps < 2:
        continue
      out = []
      for pol in policies:
        s = pol.suggest()
        probs = s["delay_statistics"]["probabilities"]
        out.append({"slot": int(s["slot"]), "x": int(s["x"]), "y": int(s["y"]), "delay": int(s["delay"]),
                    "p_play": float(sum(probs[:args.max_delay + 1]))})
      a, b = out
      rows.append({"wall": wall, "changed": changed, "a": a, "b": b})
    rows_all += rows
    report["recordings"][key] = summarize(rows, args.max_delay)
    print(json.dumps({key: report["recordings"][key]}), flush=True)
  report["all"] = summarize(rows_all, args.max_delay)
  rec.close()
  args.output.write_text(json.dumps(report, indent=1))
  print(json.dumps(report["all"]))


def summarize(rows, max_delay):
  def stats(sel):
    n = len(sel)
    if not n:
      return {"frames": 0}
    play_a = sum(r["a"]["delay"] <= max_delay for r in sel)
    play_b = sum(r["b"]["delay"] <= max_delay for r in sel)
    return {
      "frames": n,
      "would_play_a": round(play_a / n, 4), "would_play_b": round(play_b / n, 4),
      "play_decision_differs": round(sum((r["a"]["delay"] <= max_delay) != (r["b"]["delay"] <= max_delay) for r in sel) / n, 4),
      "slot_differs": round(sum(r["a"]["slot"] != r["b"]["slot"] for r in sel) / n, 4),
      "cell_differs": round(sum((r["a"]["x"], r["a"]["y"]) != (r["b"]["x"], r["b"]["y"]) for r in sel) / n, 4),
      "mean_p_play_a": round(sum(r["a"]["p_play"] for r in sel) / n, 4),
      "mean_p_play_b": round(sum(r["b"]["p_play"] for r in sel) / n, 4),
    }
  return {"all_frames": stats(rows), "frames_where_units_changed": stats([r for r in rows if r["changed"]]),
          "units_changed_share": round(sum(r["changed"] for r in rows) / max(1, len(rows)), 4)}


if __name__ == "__main__":
  main()
