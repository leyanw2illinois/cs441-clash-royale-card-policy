import json, numpy as np, torch, argparse
import train_big as B
dev = torch.device("cuda")
ck = torch.load("out/pre_v3.pt", map_location="cpu"); cards = ck["vocab"]
a = argparse.Namespace(**ck["args"])
m = B.make_model(len(cards), cards, a, dev); m.load_state_dict(ck["state"])
for nm in ("hf.npz", "fl_smoke.npz"):
  d = np.load("cache/" + nm)
  bh = d["battle_hash"]; sel = np.where(bh % 50 == 0)[0] if nm == "hf.npz" else np.arange(len(bh))
  sel = sel[:30000]
  A = {k: torch.as_tensor(d[k][sel]).to(dev) for k in d.files if k in B.T_KEYS}
  lab = {k: A[k].cpu().numpy().astype(np.int64) for k in ("label", "x", "y")}
  i = np.arange(len(sel)); R = B.evaluate(m, A, i, dev, True)
  h = d["hand"][sel]; hc = d["h_card"][sel]
  print(nm, len(sel), "pre_v3 all-deck", B.quick(R, lab, i), "y", round(lab["y"].mean(), 2), "x", round(lab["x"].mean(), 2), "unk-hand", round(float((h == 1).mean()), 4),
        "unk-hist", round(float((hc == 1).sum() / (hc > 0).sum()), 4), "ctx", np.round(d["ctx"][sel].mean(0)[[0, 5, 6, 7, 8, 9]], 3).tolist(), "hvar", round(float((d["hand_var"][sel] > 0).mean()), 3))
