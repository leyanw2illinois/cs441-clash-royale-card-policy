"""Smoke test: start FirstLight serve_policy, send a minimal ObservationV1, ask for an action."""
import json, subprocess, sys, time, os
from native_runner.contracts import (ObservationV1, ObservationTier, PlayerStateV1, TowerStateV1, ActionMaskV1,
    ActionKind, EpisodeConfigV1)
from native_runner.match_factory import STANDARD_DECK

COST = {26000000: 3, 26000001: 3, 26000005: 3, 28000001: 3, 28000000: 4, 26000003: 5, 26000014: 4, 26000018: 4}

def towers():
    rows = ((1, 0, "king", 9000, 3000), (2, 0, "princess_left", 3500, 6500), (3, 0, "princess_right", 14500, 6500),
            (4, 1, "king", 9000, 29000), (5, 1, "princess_left", 3500, 25500), (6, 1, "princess_right", 14500, 25500))
    return tuple(TowerStateV1(entity_id=e, owner=o, tower_kind=k, position=(x, y), hitpoints=3000.0, max_hitpoints=3000.0,
                              tower_troop_id=(None if k == "king" else 159000000)) for e, o, k, x, y in rows)

def obs(tick, elixir):
    hand = STANDARD_DECK[:4]
    rows = [[r < 16 for _ in range(18)] for r in range(32)]
    pm = {str(s): {"card_id": c, "effective_cost": float(COST[c]), "form_code": 0, "shape": [32, 18], "row_major": rows}
          for s, c in enumerate(hand)}
    return ObservationV1(tier=ObservationTier.FAIR, owner=0, tick=tick, episode_id="smoke", phase="regulation",
        players=(PlayerStateV1(owner=0, elixir_exact=elixir, elixir_visible=elixir, hand=hand, next_card=STANDARD_DECK[4],
                     deck=STANDARD_DECK, cycle=STANDARD_DECK[4:], private_state_visible=True,
                     metadata={"hand_slot_by_card": {str(c): s for s, c in enumerate(hand)},
                               "hand_runtime_by_slot": {str(s): {"form_code": 0} for s in range(4)}}),
                 PlayerStateV1(owner=1)),
        towers=towers(),
        action_mask=ActionMaskV1(kinds={ActionKind.WAIT.value: True, ActionKind.PLAY_CARD.value: True},
                                 hand_slots=tuple(COST[c] <= elixir for c in hand), placement_masks=pm,
                                 reasons={"effective_elixir": elixir, "reserved_elixir": 0.0})).to_dict()

def main(ckpt):
    ep = EpisodeConfigV1(ruleset_id="crforge-adapter", deck0=STANDARD_DECK, deck1=STANDARD_DECK, seed=0, decision_hz=4.0).to_dict()
    t0 = time.time()
    p = subprocess.Popen([sys.executable, "-m", "native_runner.training.v4.serve_policy", "--checkpoint", ckpt, "--device", "cpu"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    def ask(req):
        p.stdin.write(json.dumps(req) + "\n"); p.stdin.flush(); return json.loads(p.stdout.readline())
    r = ask({"op": "start", "episode": ep, "observation": obs(0, 5.0), "initial_elixir": {"0": 5.0, "1": 5.0}})
    print("start", round(time.time() - t0, 1), "s", json.dumps(r)[:160])
    for t in range(5, 90, 5):
        r = ask({"op": "observe", "observation": obs(t, min(10.0, 5 + t / 56))})
        if not r.get("ok"): print("observe fail", r); break
    ms = []
    for t in range(90, 400, 5):
        r = ask({"op": "act", "observation": obs(t, min(10.0, 5 + t / 56))})
        if not r.get("ok"): print("act fail", r); break
        ms.append(r["inference_ms"])
        if r["actions"] and r["actions"][0].get("kind") != "wait":
            a = r["actions"][0]
            print("med_ms", sorted(ms)[len(ms)//2], "act", t, a.get("kind"), a.get("hand_slot"), a.get("card_id"), a.get("target_grid"), a.get("subcell_offset"), round(r["inference_ms"], 1)); break
    else:
        print("no action through tick 400; last inference_ms", r.get("inference_ms"))
    ask({"op": "end"}); p.stdin.close(); p.wait(); print("SMOKE_DONE")

if __name__ == "__main__":
    main(sys.argv[1])
