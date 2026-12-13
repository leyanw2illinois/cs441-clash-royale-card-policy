p = "flt_gate.py"
s = open(p).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)
rep('''    with ThreadPoolExecutor(a.par) as ex:
        rcs = list(ex.map(go, jobs))
''', '''    # the mirror part (bsd2_gate.py --reference) runs at the same time with the slots the fl chunks leave free
    mg = D / "mirror" / "gate.json"
    todo = [j for j in jobs if not (D / "fl" / (j[0][j[0].index("--name") + 1] + "__fl") / "flt_done.json").is_file()]
    n_fl = min(a.par - 1, len(todo)) if todo else 0
    mproc = None
    if not mg.is_file():
        mproc = subprocess.Popen([sys.executable, "-u", str(HERE / "bsd2_gate.py"), "--cand", a.cand, "--dir", str(D / "mirror"),
                                  "--decks", a.decks, "--games", str(a.mirror_games), "--seed_base", str(a.mirror_base),
                                  "--par", str(max(1, a.par - n_fl)), "--reference"], stdout=open(D / "logs" / "mirror.log", "a"),
                                 stderr=subprocess.STDOUT, cwd=str(HERE))
    with ThreadPoolExecutor(max(1, n_fl)) as ex:
        rcs = list(ex.map(go, jobs))
    mrc = mproc.wait() if mproc is not None else 0
''')
rep('''    mg = D / "mirror" / "gate.json"
    if not mg.is_file():
        rc = subprocess.run([sys.executable, "-u", str(HERE / "bsd2_gate.py"), "--cand", a.cand, "--dir", str(D / "mirror"),
                             "--decks", a.decks, "--games", str(a.mirror_games), "--seed_base", str(a.mirror_base),
                             "--par", str(a.par), "--reference"], stdout=open(D / "logs" / "mirror.log", "a"),
                            stderr=subprocess.STDOUT, cwd=str(HERE)).returncode
        if rc != 0 or not mg.is_file():
            print("GATE_ERROR mirror gate failed rc", rc, flush=True)
            sys.exit(2)
''', '''    if mrc != 0 or not mg.is_file():
        print("GATE_ERROR mirror gate failed rc", mrc, flush=True)
        sys.exit(2)
''')
rep("(2) bsd2_gate.py --reference (same jobs", "(2) bsd2_gate.py --reference, run concurrently with (1) (same jobs")
open(p, "w").write(s)
print("OK")
