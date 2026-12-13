# hyb: hyb_run --max_new N runs at most N missing seeds of the run and exits (memory: each process exits after one
# wave); hyb_done.json only when every seed of the run is in games.jsonl.
p = 'hyb_run.py'
s = open(p).read()
old = '    p.add_argument("--envs", type=int, default=64)\n'
assert old in s
s = s.replace(old, old + '    p.add_argument("--max_new", type=int, default=0)\n')
old = '    print("resume: %d games kept, %d to run" % (len(have), len(seeds)), flush=True)\n'
assert old in s
s = s.replace(old, '''    if a.max_new:
        seeds = seeds[:a.max_new]
''' + old)
old = '    mem = round(torch.cuda.max_memory_reserved() / 2**20) if torch.cuda.is_available() else 0\n'
assert old in s
s = s.replace(old, old + '''    if len(have) + len(seeds) < len(seeds_all):
        print("HYB_PART", out, len(have) + len(seeds), "of", len(seeds_all), flush=True)
        return
''')
open(p, 'w').write(s)
print('ok')
