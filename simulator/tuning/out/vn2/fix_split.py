p = '/home/leyanw2/katacr-reproduction/sim/tuning/vn2_train.py'
s = open(p).read()
R = [('''    ap.add_argument("--summary", default="summary_a2.txt")
''', '''    ap.add_argument("--summary", default="summary_a2.txt")
    ap.add_argument("--split", default="mod", choices=["mod", "hash"])   # hash: split decoupled from the mirror deck
'''),
('''    sm = A["seed"] % 10
''', '''    sm = A["seed"] % 10 if a.split == "mod" else ((A["seed"].astype(np.int64) * 2654435761) % 4294967296) % 10
'''),
('''    sp = O / "pred_rep_vn2_mlp.npy"
    if a.out != "vn2_mlp" and sp.is_file():''', '''    sp = O / ("pred_rep_vn2_mlp%s.npy" % ("_h" if a.split == "hash" else ""))
    if not a.out.startswith("vn2_mlp") and sp.is_file():'''),
('''    L = ["%s (model %s)  rows %d''', '''    L = ["%s (model %s, split %s)  rows %d'''),
('''        a.out, a.model, n, ng, curve[-1][0]''', '''        a.out, a.model, a.split, n, ng, curve[-1][0]'''),
]
for o, n in R:
    assert s.count(o) == 1, o
    s = s.replace(o, n)
open(p, 'w').write(s)
print('ok')
