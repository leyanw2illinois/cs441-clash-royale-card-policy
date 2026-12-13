"""dissect (2026-12-11): forward cost of our card model xi_r1 (EventPolicy, 46 tokens) at batch 1 and 8, GPU and CPU 1 thread."""
import sys, time, json, torch
from pathlib import Path
KR = Path.home() / "katacr-reproduction"
sys.path.insert(0, str(KR / "event_policy"))
from model import EventPolicy
torch.set_num_threads(1)
ck = torch.load(KR / "event_policy" / "out" / "xi_r1.pt", map_location="cpu", weights_only=False)
a = ck["args"]
sd = ck["state"]
n_cards = sd["card.weight"].shape[0]
m = EventPolicy(n_cards, sd["cost"], d=a["d"], layers=a["layers"], heads=a["heads"], drop=a["drop"])
print("load", m.load_state_dict(sd, strict=False))
m.eval()
def batch(B, dev):
    K = 40
    r = lambda hi, *s: torch.randint(1, hi, s, device=dev)
    return {"hand": r(n_cards, B, 4), "hand_var": torch.zeros(B, 4, dtype=torch.long, device=dev), "next": r(n_cards, B),
            "h_card": r(n_cards, B, K), "h_who": r(3, B, K), "h_var": torch.zeros(B, K, dtype=torch.long, device=dev),
            "h_age": r(24, B, K), "h_rank": r(13, B, K), "h_agef": torch.rand(B, K, device=dev), "h_x": r(19, B, K),
            "h_y": r(33, B, K), "ctx": torch.rand(B, 12, device=dev)}
out = {}
for dev in ("cuda", "cpu"):
    mm = m.to(dev)
    for B in (1, 8):
        b = batch(B, dev)
        with torch.inference_mode():
            for _ in range(5):
                mm.all_placements(b)
            if dev == "cuda":
                torch.cuda.synchronize()
            ts = []
            for _ in range(30):
                t0 = time.perf_counter()
                mm.all_placements(b)
                if dev == "cuda":
                    torch.cuda.synchronize()
                ts.append(1000 * (time.perf_counter() - t0))
        ts.sort()
        out["%s_b%d_ms_median" % (dev, B)] = round(ts[len(ts) // 2], 2)
print(json.dumps(out))
(Path("out/dissect") / "bench_ours.json").write_text(json.dumps(out))
