"""Build the ghost pool: FirstLight replays whose one side played OUR deck; the other side becomes an open-loop ghost.
(gh_, 2026-12-07; see gh_core.py for the pieces and gh_run.py for the games.)

  python gh_pool.py --inspect                                  # schema of the first payloads, no output written
  python gh_pool.py --deck hog26 [--hero_policy skip_if_used|skip_deck] [--holdout_key '{tag}']
  python gh_pool.py --deck hog26 --validate                    # crforge accepts every ghost deck (order + flags)?

Rules
- Hold-out side only: holdout_hash(holdout_key) % 50 == 0 (the FirstLight validation rule of train_big.py / fl_* /
  ab_pretrain; pre_v3 itself never saw FirstLight).  --holdout_key is the string those scripts hashed as the battle
  id; default '{tag}' = the corpus replay_tag.
- Replays listed in <corpus>/exclude_replay_tags.txt (firstlight_overlap.py: battles that are also in our own data)
  are dropped.
- Our deck: a name of out/bsd/bsd_decks.json (our side's base cards must equal it, forms ignored; our seat plays the
  bsd deck with its own flags).  hog26 = event_policy HOG26.
- Ghost side: 8 distinct base cards, all in cardnames.KEBAB2CF and the pre_v3 vocabulary, no mirror, no ability used
  (hero_policy skip_deck also drops any -hero card), a deal order under which every recorded play is in hand.
Output: out/gh/pool_<deck>.jsonl (entries sorted by crc32 of the entry id, so --ghosts N takes a fixed subset) and
out/gh/pool_<deck>.stats.json (every skip reason, the frame check, end-tick sources)."""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor" / "event_policy"))
import gh_core as gc                     # noqa: E402

CORPUS = Path.home() / "katacr-reproduction" / "data" / "hf_firstlight"


def our_cards(deck: str):
  from data import HOG26                 # vendored event_policy/data.py
  if deck == "hog26":
    return list(HOG26), None
  D = json.load(open(HERE / "out" / "bsd" / "bsd_decks.json"))["decks"]
  for d in D:
    if d["name"] == deck:
      return [gc.base(c) for c in d["cards"]], d
  raise SystemExit(f"deck {deck!r} not in out/bsd/bsd_decks.json")


def supported_cards():
  import torch
  import cardnames as cn
  w = Path.home() / "katacr-reproduction" / "event_policy" / "out" / "pre_v3.pt"
  vocab = set(torch.load(w, map_location="cpu", weights_only=False)["vocab"])
  return {c for c in cn.KEBAB2CF if c in vocab}


def payloads(corpus: Path, limit=None):
  import pyarrow.parquet as pq
  files = sorted(glob.glob(str(corpus / "replays" / "*.parquet")))
  if not files:
    raise SystemExit(f"no replays/*.parquet under {corpus}")
  n = 0
  for fn in files:
    t = pq.read_table(fn, columns=["replay_tag", "payload_json"]).to_pydict()
    for tag, pj in zip(t["replay_tag"], t["payload_json"]):
      yield tag, pj
      n += 1
      if limit and n >= limit:
        return


def inspect(corpus: Path, n=3):
  import pyarrow.parquet as pq
  files = sorted(glob.glob(str(corpus / "replays" / "*.parquet")))
  print("replays parquet files:", len(files), "schema:", pq.read_schema(files[0]))
  af = sorted(glob.glob(str(corpus / "actions" / "*.parquet")))
  if af:
    print("actions schema:", pq.read_schema(af[0]))
  for tag, pj in payloads(corpus, n):
    p = json.loads(pj)
    b = p.get("battle", {})
    print("== tag", tag, "| payload keys", sorted(p), "| battle keys", sorted(b))
    print("   team keys", sorted(b.get("team", {})), "| player keys", sorted((b.get("team", {}).get("players") or [{}])[0]))
    print("   deck[0]", json.dumps(((b.get("team", {}).get("players") or [{}])[0].get("deck") or [None])[0])[:300])
    print("   scalar battle fields", {k: v for k, v in b.items() if isinstance(v, (int, float, str)) and len(str(v)) < 60})
    ev = p.get("events") or []
    print("   events", len(ev), "first", json.dumps(ev[:2])[:600], "last", json.dumps(ev[-1:])[:300])
    bt, why = gc.payload_to_battle(tag, p)
    print("   -> battle", why, "" if bt is None else {k: bt[k] for k in ("team_deck", "opp_deck", "end_tick", "end_src",
                                                                    "team_crowns", "opp_crowns")})


def validate(entries):
  """crforge reset of every distinct ghost (deck order, flags) against our deck; returns (ok ids, refusals)."""
  import harness                         # crforge paths (server)
  import simcore as sc
  import cardnames as cn
  from crforge_env import VectorBattle
  v = VectorBattle(1, 1, install=str(harness.INSTALL), tables=str(harness.TABLES))
  EVO, HERO = int(v.schema.slot_evolution), int(v.schema.slot_hero)
  seen, bad = {}, {}
  for e in entries:
    key = (tuple(e["ghost_deck"]), tuple(e["ghost_flags"]))
    if key in seen:
      continue
    cf = [cn.KEBAB2CF[c] for c in e["ghost_deck"]]
    flags = [EVO if f == 1 else HERO if f == 2 else 0 for f in e["ghost_flags"]]
    try:
      v.reset([1], sc.HOG26_CF, cf, slots1=flags)
      seen[key] = True
    except ValueError as ex:
      seen[key] = False
      bad[",".join(e["ghost_deck"])] = str(ex)[:200]
  v.close()
  ok = [e for e in entries if seen[(tuple(e["ghost_deck"]), tuple(e["ghost_flags"]))]]
  return ok, bad


def main():
  p = argparse.ArgumentParser(allow_abbrev=False)
  p.add_argument("--corpus", default=str(CORPUS))
  p.add_argument("--deck", default="hog26")
  p.add_argument("--hero_policy", default="skip_if_used", choices=["skip_if_used", "skip_deck"])
  p.add_argument("--holdout_key", default="{tag}", help="format string of the hashed battle id; {tag} = replay_tag")
  p.add_argument("--holdout_mod", type=int, default=gc.HOLDOUT_MOD)
  p.add_argument("--exclude", default=None, help="default <corpus>/exclude_replay_tags.txt (must exist)")
  p.add_argument("--inspect", action="store_true")
  p.add_argument("--validate", action="store_true", help="crforge-check the built pool and rewrite it")
  p.add_argument("--limit", type=int, default=0, help="read only the first N replays (testing)")
  p.add_argument("--outdir", default=str(HERE / "out" / "gh"))
  a = p.parse_args()
  corpus, out = Path(a.corpus), Path(a.outdir)
  if a.inspect:
    inspect(corpus)
    return
  out.mkdir(parents=True, exist_ok=True)
  fpool, fstats = out / f"pool_{a.deck}.jsonl", out / f"pool_{a.deck}.stats.json"
  if a.validate:
    entries = [json.loads(l) for l in open(fpool)]
    ok, bad = validate(entries)
    st = json.load(open(fstats))
    st["validate"] = {"before": len(entries), "after": len(ok), "refused_decks": bad}
    fpool.write_text("".join(gc.dumps_entry(dict(e, validated=True)) + "\n" for e in ok))
    fstats.write_text(json.dumps(st, indent=1))
    print(json.dumps(st["validate"]))
    return
  from data import side_view, SPELLS     # vendored event_policy/data.py (the training-data frame)
  ex_path = Path(a.exclude) if a.exclude else corpus / "exclude_replay_tags.txt"
  if not ex_path.is_file():
    raise SystemExit(f"exclude list missing: {ex_path} (run event_policy/firstlight_overlap.py first)")
  exclude = {l.strip() for l in open(ex_path) if l.strip()}
  cards, _ = our_cards(a.deck)
  sup = supported_cards()
  st = Counter()
  entries = []
  for tag, pj in payloads(corpus, a.limit or None):
    st["replays"] += 1
    if not gc.in_holdout(a.holdout_key.format(tag=tag), a.holdout_mod):
      continue
    st["holdout"] += 1
    if tag in exclude:
      st["skip_excluded_tag"] += 1
      continue
    b, why = gc.payload_to_battle(tag, json.loads(pj))
    if b is None:
      st["skip_" + why] += 1
      continue
    s = {}
    entries += gc.make_entries(b, cards, side_view, supported=sup, hero_policy=a.hero_policy, stats=s)
    st.update(s)
  entries.sort(key=lambda e: (gc.holdout_hash(e["id"]), e["id"]))
  own = [gc.own_half_share(e, SPELLS | {"miner", "goblin-drill", "goblin-barrel", "graveyard"}) for e in entries]
  hits, tot = sum(h for h, _ in own), sum(n for _, n in own)
  ends = Counter(e["end_src"] or "none" for e in entries)
  stats = {"deck": a.deck, "our_cards": cards, "hero_policy": a.hero_policy, "holdout_key": a.holdout_key,
           "holdout_mod": a.holdout_mod, "exclude_file": str(ex_path), "n_excluded_listed": len(exclude),
           "counts": dict(st), "entries": len(entries),
           "frame_check_ghost_troops_on_own_half": round(hits / max(tot, 1), 4), "frame_check_n": tot,
           "end_tick_sources": dict(ends), "ghost_plays_per_entry": round(sum(len(e["plays"]) for e in entries) / max(len(entries), 1), 1),
           "supported_cards": len(sup)}
  if tot and hits / tot < 0.85:
    stats["FRAME_WARNING"] = "ghost troops are not mostly on their own half: check the corpus coordinates"
  fpool.write_text("".join(gc.dumps_entry(e) + "\n" for e in entries))
  fstats.write_text(json.dumps(stats, indent=1))
  print(json.dumps(stats))


if __name__ == "__main__":
  main()
