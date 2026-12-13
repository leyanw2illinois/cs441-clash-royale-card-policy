"""One-off: make setup/eval_heldout.py also store p_sel / p_y / p_x and the within-1 decode (pred_y_w, pred_x_w).
Backs up the original to setup/eval_heldout.before_pdist.py; aborts without writing if the target block is not found exactly once."""
from pathlib import Path
p = Path(__file__).resolve().parent / "eval_heldout.py"
s = p.read_text()
old = '''        for j, (_, _, _, meta) in enumerate(batch):
          pd = np.exp(delay[j] - delay[j].max()); pd = pd / pd.sum()
          meta.update(pred_slot=int(sel[j].argmax()) + 1, pred_y=int(y[j].argmax()), pred_x=int(x[j].argmax()),
                      pred_delay=int(delay[j].argmax()), p_delay=[round(float(v), 5) for v in pd])
          rows.append(meta)'''
new = '        soft = lambda v: (lambda e: e / e.sum())(np.exp(v - v.max()))\n        win = np.ones(3)\n        for j, (_, _, _, meta) in enumerate(batch):\n          pd, py, px, ps = soft(delay[j]), soft(y[j]), soft(x[j]), soft(sel[j])\n          meta.update(pred_slot=int(sel[j].argmax()) + 1, pred_y=int(y[j].argmax()), pred_x=int(x[j].argmax()),\n                      pred_delay=int(delay[j].argmax()), p_delay=[round(float(v), 5) for v in pd],\n                      # full head distributions for offline decoding studies, plus the within-1 decode:\n                      # per axis argmax of p(c-1)+p(c)+p(c+1) (Bayes choice for within-1 given the model\'s y/x independence)\n                      p_sel=[round(float(v), 4) for v in ps], p_y=[round(float(v), 4) for v in py],\n                      p_x=[round(float(v), 4) for v in px],\n                      pred_y_w=int(np.convolve(py, win, "same").argmax()), pred_x_w=int(np.convolve(px, win, "same").argmax()))\n          rows.append(meta)'
assert s.count(old) == 1, "target block not found exactly once; nothing written"
(p.parent / "eval_heldout.before_pdist.py").write_text(s)
p.write_text(s.replace(old, new))
print("patched", p)
