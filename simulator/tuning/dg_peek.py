import json, sys
g = json.loads(open(sys.argv[1]).readline())
def show(o, p, d):
    if d > 3: return
    if isinstance(o, dict):
        for k, v in o.items():
            t = type(v).__name__
            ex = ''
            if isinstance(v, list): ex = 'len' + str(len(v)) + ' ' + (repr(v[0])[:120] if v else '')
            elif not isinstance(v, dict): ex = repr(v)[:60]
            print(p + k, t, ex)
            if isinstance(v, dict): show(v, p + k + '.', d + 1)
show(g, '', 0)
