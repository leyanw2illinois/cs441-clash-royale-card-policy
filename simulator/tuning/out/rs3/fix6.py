import os
p = 'rs3_prof2.py'
s = open(p).read()
H = '''

def fields_of(x):
    import dataclasses
    if dataclasses.is_dataclass(x):
        return {f.name: getattr(x, f.name) for f in dataclasses.fields(x)}
    if hasattr(x, "_asdict"):
        return x._asdict()
    return dict(vars(x))


def act_eq(a, b):
    try:
        fa, fb = fields_of(a), fields_of(b)
        n = 0
        for k, va in fa.items():
            vb = fb.get(k)
            if torch.is_tensor(va):
                n += 1
                if not (torch.is_tensor(vb) and va.shape == vb.shape and torch.equal(va.cpu(), vb.cpu())):
                    return False
        return n > 0
    except Exception:                   # noqa: BLE001
        return False
'''
R = [('    return round(x[len(x) // 2], 2)\n', '    return round(x[len(x) // 2], 2)\n' + H),
     ('same += int(torch.equal(oc.actions.to("cpu"), ag))', 'same += int(act_eq(oc.actions.to("cpu"), ag))')]
for o, n in R:
    assert s.count(o) == 1, o[:50]; s = s.replace(o, n)
open(p + '.tmp', 'w').write(s); os.replace(p + '.tmp', p)
print('ok')
