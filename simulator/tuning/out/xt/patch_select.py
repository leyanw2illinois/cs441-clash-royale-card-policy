p='xt_train.py'; s=open(p).read()
rep=[('''    p.add_argument("--margin", type=float, default=0.25)''','''    p.add_argument("--margin", type=float, default=0.25)
    p.add_argument("--select", default="rule", choices=["rule", "last"], help="last = keep the final step (no leash rule)")'''),
('''            if ok and ev["search_val"] < best[0]:''','''            if (ok and ev["search_val"] < best[0]) or (a.select == "last" and step == a.steps):'''),
('''                 "xt_tau": a.tau, "xt_tol": a.tol, "xt_xloss": a.xloss, "xt_margin": a.margin})''','''                 "xt_tau": a.tau, "xt_tol": a.tol, "xt_xloss": a.xloss, "xt_margin": a.margin, "xt_select": a.select})''')]
for o,n in rep:
    assert s.count(o)==1, o[:50]
    s=s.replace(o,n)
open(p,'w').write(s)
