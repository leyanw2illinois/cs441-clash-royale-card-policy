s = open("probe_counter.py").read()
assert 'torch.device("cpu")' in s
s = s.replace('torch.device("cpu")', 'DEV')
s = s.replace('p = logits.softmax(-1).numpy()', 'p = logits.softmax(-1).cpu().numpy()')
s = s.replace('for k in range(4)], 1).numpy()', 'for k in range(4)], 1).cpu().numpy()')
s = s.replace('ZERO_VAR = False', 'ZERO_VAR = False\nDEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")', 1)
open("probe_counter.py", "w").write(s)
print("PATCHED")
