p = 'hyb_report.py'
s = open(p).read()
old = '''def load(name):
    p = R / name / "games.jsonl"
    if not (R / name / "hyb_done.json").is_file():
        return None
    out = {}
    for line in open(p):'''
new = '''def load(name):
    """runs/NAME, or the chunks runs/NAME_c0, _c1, ... (all must be done)."""
    dirs = [R / name] if (R / name).is_dir() else sorted(R.glob(name + "_c[0-9]"))
    if not dirs or not all((d / "hyb_done.json").is_file() for d in dirs):
        return None
    out = {}
    for line in (l for d in dirs for l in open(d / "games.jsonl")):'''
if old in s:
    open(p, 'w').write(s.replace(old, new))
    print('patched')
