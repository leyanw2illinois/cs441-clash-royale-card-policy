import re, pathlib
root = pathlib.Path.home() / 'katacr-reproduction/sim/crforge'
out = []
for f in root.rglob('*.java'):
    if '/build/' in str(f): continue
    s = f.read_text(errors='ignore')
    for m in re.finditer(r'@Fidelity\b', s):
        i = m.start(); depth = 0; j = s.find('(', i)
        if j < 0 or j - i > 12: seg = s[i:i+200]
        else:
            k = j
            while k < len(s):
                if s[k] == '(': depth += 1
                elif s[k] == ')':
                    depth -= 1
                    if depth == 0: break
                k += 1
            seg = s[i:k+1]
        after = s[k+1:k+300].strip().split('\n')[0] if j >= 0 else ''
        out.append(str(f.relative_to(root)) + ' :: ' + ' '.join(seg.split()) + ' :: ' + after)
pathlib.Path('out/dg/fidelity_all.txt').write_text('\n'.join(out))
print(len(out))
