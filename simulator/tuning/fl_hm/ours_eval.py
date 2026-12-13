"""fl_hm (2026-12-11, NEW file): our event policy (xi_r1 card model + t_pre_bin_kin_init timing model, tau 0.055) on the
states of the crforge replay v3 run with shadows (out/replay1/var_flshadow/).

Inputs per evaluation tick T (state BEFORE anything submitted at T):
  history  = every play of both sides the replay EXECUTED at a tick < T, at time tick / 20, cell = the RoyaleAPI JSON
             cell (x // 1000, y // 1000; screen frame, opponent king y = 0), card = base slug (evolution flags dropped,
             as live_policy does);
  hand     = the model's own convention (deck order minus the last 4 own plays, next = oldest of those 4) once 4 own
             plays exist, else the replay's 4 hand slots and next_card;
  elixir   = the replay's seat-0 elixir minus reserved (pending plays), / 1e4.
Evaluated at every odd tick 91..4399 (includes the 0.1 s rows grid 495, 497, ...) and at every user play tick.
Writes fl_hm/ours_xi_r1.npz.
"""
import gzip
import json
import sys
from pathlib import Path

KR = Path.home() / "katacr-reproduction"
EP = KR / "event_policy"
sys.path.insert(0, str(EP))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                     # noqa: E402
import torch                           # noqa: E402
torch.set_num_threads(4)
from live_policy import EventPolicyLive   # noqa: E402  (fl_hm/live_policy.py = byte copy of the Mac event_policy/live_policy.py)
from model import H, W                 # noqa: E402

import os
RUN = KR / "sim" / "tuning" / "out" / "replay1" / os.environ.get("FLSH_RUN", "var_flshadow")
B = json.load(open(KR / "sim" / "tuning" / "out" / "replay1" / "battle_20261210_00YYYJLGPQRC.json"))[0]
SLUG2CF = {"hog-rider": "HogRider", "fireball": "Fireball", "the-log": "Log", "ice-golem": "IceGolemite",
           "skeletons": "Skeletons", "musketeer": "Musketeer", "cannon": "Cannon", "ice-spirit": "IceSpirits"}
CF2SLUG = {v: k for k, v in SLUG2CF.items()}
DECK = [c for c in B["team_deck"] if c != "tower-princess"]
assert sorted(DECK) == sorted(SLUG2CF), DECK

res = json.load(open(RUN / "replay_result.json"))
st = json.load(gzip.open(RUN / "flsh_state_log.json.gz", "rt"))["rows"]
S = {r[0]: r for r in st}
# executed plays -> screen cells from the JSON event they replay
ev = {(0 if e["side"] == "team" else 1, int(e["t_tick"])): e for e in B["events"] if not e["is_ability"] and e["x"] is not None}
plays = []
for p in res["plays"]:
    if p["at"] is None:
        continue
    e = ev[(p["side"], p["rec_t"])]
    plays.append((int(p["at"]), p["side"], p["card"], int(e["x"]) // 1000, int(e["y"]) // 1000, p["rec_t"]))
plays.sort()
own_ticks = sorted(p[0] for p in plays if p[1] == 0)
ticks = sorted(set(range(91, 4400, 2)) | set(own_ticks))

pol = EventPolicyLive(str(EP / "out" / "xi_r1.pt"), str(EP / "out" / "t_pre_bin_kin_init.pt"), tau=0.055, device="cpu")
pol.reset()
j = 0
own = []
out = {k: [] for k in ("tick", "p_play", "pc", "grids", "hand", "next", "elixir", "hand_src", "replay_hand", "pending")}
for T in ticks:
    while j < len(plays) and plays[j][0] < T:
        a, sd, c, x, y, _ = plays[j]
        (pol.own_play if sd == 0 else pol.opp_play)(a / 20.0, c, x, y)
        if sd == 0:
            own.append(c)
        j += 1
    r = S[T]
    slots = [CF2SLUG.get(c) for c in r[1]]
    pend = r[2]
    if len(own) >= 4:
        recent = own[-4:]
        hand = [c for c in DECK if c not in recent]
        nxt = recent[0]
        src = "convention"
        if len(hand) != 4:
            hand, nxt, src = [c for c in DECK if c in slots], CF2SLUG.get(r[3]), "replay(dup_recent)"
    else:
        hand = [c for c in DECK if c in slots]
        nxt = CF2SLUG.get(r[3])
        src = "replay"
    el = max(0.0, (r[4] - r[5]) / 1e4)
    d = pol.sample(T / 20.0, hand, nxt, el)
    p_play, pc, lp = pol.forward(d)
    g = torch.stack([lp[k].exp().view(H, W) for k in range(4)]).numpy().astype(np.float16)
    out["tick"].append(T); out["p_play"].append(p_play); out["pc"].append(np.asarray(pc, np.float32))
    out["grids"].append(g); out["hand"].append([DECK.index(c) for c in hand]); out["next"].append(DECK.index(nxt) if nxt in DECK else -1)
    out["elixir"].append(el); out["hand_src"].append(src)
    out["replay_hand"].append([DECK.index(c) if c in DECK else -1 for c in slots]); out["pending"].append(pend)
np.savez_compressed(Path(__file__).resolve().parent / os.environ.get("OURS_NPZ", "ours_xi_r1.npz"), tick=np.array(out["tick"]), p_play=np.array(out["p_play"], np.float32),
                    pc=np.stack(out["pc"]), grids=np.stack(out["grids"]), hand=np.array(out["hand"]), next=np.array(out["next"]),
                    elixir=np.array(out["elixir"], np.float32), hand_src=np.array(out["hand_src"]),
                    replay_hand=np.array(out["replay_hand"]), pending=np.array(out["pending"]), deck=np.array(DECK),
                    plays=np.array([[p[0], p[1], p[3], p[4], p[5]] for p in plays]), play_cards=np.array([p[2] for p in plays]))
print("OURS_DONE evals", len(ticks), "own plays", len(own_ticks), "hand_src", {s: out["hand_src"].count(s) for s in set(out["hand_src"])})
