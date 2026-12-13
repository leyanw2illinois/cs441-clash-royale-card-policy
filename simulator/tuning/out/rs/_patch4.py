s = open("rs_go.py").read()
old = 'PLANS = {"main": jobs_main}\n'
assert s.count(old) == 1
new = '''def jobs_abl():
    """cost ablations (mirror, privileged, 100 seeds x both seats): K 3 / H 6, and search at 30 % of would-be plays."""
    J = []
    for nm, extra in (("k3h6", ["--K", "3", "--H", "6"]), ("f30", ["--frac", "0.3"])):
        for seat in (0, 1):
            J.append(("m_priv_%s_s%d_c0" % (nm, seat), ["--opp", "mirror", "--mode", "priv", "--seat", str(seat), "--games", "100",
                                                        "--seed0", "290000"] + extra))
    return J


PLANS = {"main": jobs_main, "abl": jobs_abl}
'''
s = s.replace(old, new)
open("rs_go.py", "w").write(s)
print("patched")
