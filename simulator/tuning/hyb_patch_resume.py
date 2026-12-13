# hyb: make hyb_run / hyb_harness resume per game (keep finished games of a killed chunk, run only the missing seeds)
p = 'hyb_harness.py'
s = open(p).read()
old = '    fout = open(out_dir / "games.jsonl", "w")\n'
new = '    fout = open(out_dir / "games.jsonl", "a")  # hyb_run keeps the finished games of an interrupted run\n'
assert old in s
s = s.replace(old, new)
open(p, 'w').write(s)
p = 'hyb_run.py'
s = open(p).read()
old = '    seeds = list(range(a.lo, a.hi + 1))\n'
new = '''    seeds_all = list(range(a.lo, a.hi + 1))
    gp = out / "games.jsonl"
    keep, have = [], set()
    if gp.is_file():  # resume: keep complete records of this run's seeds, drop a torn last line
        for line in open(gp):
            try:
                g_ = json.loads(line)
            except ValueError:
                continue
            if g_.get("seed") in seeds_all and g_["seed"] not in have:
                have.add(g_["seed"])
                keep.append(json.dumps(g_) + "\\n")
        gp.write_text("".join(keep))
    seeds = [x for x in seeds_all if x not in have]
    print("resume: %d games kept, %d to run" % (len(have), len(seeds)), flush=True)
'''
assert old in s
s = s.replace(old, new)
old = '''    meta = HH.run(specs, seeds, out, fls, policy, arm,'''
new = '''    if not seeds:
        (out / "hyb_done.json").write_text(json.dumps({"games": len(seeds_all), "wall_s": 0, "resumed": len(have)}))
        print("HYB_DONE (all kept)", out, flush=True)
        return
    meta = HH.run(specs, seeds, out, fls, policy, arm,'''
assert old in s
s = s.replace(old, new)
s = s.replace('seed0=seeds[0], temp=1.0', 'seed0=a.lo, temp=1.0')
s = s.replace('(out / "hyb_done.json").write_text(json.dumps({"games": len(seeds), "wall_s"', '(out / "hyb_done.json").write_text(json.dumps({"games": len(seeds_all), "resumed": len(have), "wall_s"')
open(p, 'w').write(s)
print("ok")
