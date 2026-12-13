"""fli (2026-12-09): FirstLight-vs-FirstLight data games, or learner-vs-FirstLight evaluation games (NEW file).

  python fli_run.py --name N --mode flfl|vs --teacher general|everlight --deck K --games G --seed0 S --seed_lo LO --seed_hi HI
                    [--card CK (vs)] [--plain] [--envs 64 --threads 2 --device cuda --outdir out/fli/...] [--shadow K]

teacher general  : v1 General checkpoint (third_party/FirstLight_CR checkpoints/General/checkpoint-step-00000460.pt),
                   adapter fl_seat2:FLSeat2 with v1 fixes mult,pend,events,cards,phase (as flt).
teacher everlight: yes-delay tree (third_party/FirstLight_CR_yes_delay put first on sys.path, check_code_tree()),
                   third_party/fl_everlight/v15-general-il100-kl5e-2-v80.pt, adapter fl_seat_ev:FLSeatEv with its default
                   fixes mult,events,cards,phase and jitter 0..3 (NOTES.md section 8).
Both batched on the GPU through flt_fl.FLBatch (argmax).  Deck K from out/bsd/bsd_decks.json on BOTH seats (mirror), with its
evolution / hero flags unless --plain.  vs: learner CK in seat 0 with flt_gate's greedy settings (tau 0.055, lock 1.0,
opp_info perfect, legal = crforge mask), FirstLight in seat 1.
Writes OUT/<name>__fli/: games.jsonl, meta.json, fli_run.json, and fli_done.json LAST.  Seeds asserted in [seed_lo, seed_hi].
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KR = Path.home() / "katacr-reproduction"
TP = KR / "third_party"
TEACHERS = {
    "general": {"root": TP / "FirstLight_CR", "ckpt": TP / "FirstLight_CR" / "checkpoints" / "General" / "checkpoint-step-00000460.pt",
                "adapter": "fl_seat2:FLSeat2", "fix": "mult,pend,events,cards,phase"},
    "everlight": {"root": TP / "FirstLight_CR_yes_delay", "ckpt": TP / "fl_everlight" / "v15-general-il100-kl5e-2-v80.pt",
                  "adapter": "fl_seat_ev:FLSeatEv", "fix": None},
}


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--name", required=True)
    p.add_argument("--mode", required=True, choices=["flfl", "vs"])
    p.add_argument("--teacher", required=True, choices=sorted(TEACHERS))
    p.add_argument("--deck", type=int, default=0)
    p.add_argument("--plain", action="store_true")
    p.add_argument("--card", default="")
    p.add_argument("--tau", type=float, default=0.055)
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--seed0", type=int, required=True)
    p.add_argument("--seed_lo", type=int, required=True)
    p.add_argument("--seed_hi", type=int, required=True)
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--outdir", default=str(HERE / "out" / "fli"))
    p.add_argument("--shadow", type=int, default=0)
    a = p.parse_args()
    assert a.seed_lo <= a.seed0 and a.seed0 + a.games - 1 <= a.seed_hi, "seeds outside the allowed range"
    assert a.seed0 + a.games <= 500000, "seeds >= 500000 are reserved"
    assert a.mode == "flfl" or a.card, "--card is required in vs mode"
    out = Path(a.outdir) / (a.name + "__fli")
    if (out / "fli_done.json").is_file():
        print("skip (done):", out)
        return
    T = TEACHERS[a.teacher]
    os.environ["FL_ROOT"] = str(T["root"])
    if a.teacher == "everlight":
        os.environ["FL_BRANCH"] = "everlight"
        os.environ.pop("FL_FIX", None)
    for p_ in (str(TP / "fl_pylib"), str(T["root"])):          # the selected tree FIRST on the path
        while p_ in sys.path:
            sys.path.remove(p_)
        sys.path.insert(0, p_)
    sys.path.insert(0, str(HERE))
    import torch                    # noqa: E402
    torch.set_num_threads(1)
    import simcore as sc            # noqa: E402
    import bs_harness as BH         # noqa: E402,F401  (adds the crforge site dir)
    import flt_fl                   # noqa: E402
    import fli_harness              # noqa: E402
    if a.teacher == "everlight":
        from fl_seat_ev import check_code_tree
        check_code_tree()
    import native_runner
    assert Path(native_runner.__file__).resolve().is_relative_to(T["root"].resolve()), native_runner.__file__
    DECKS = json.load(open(HERE / "out" / "bsd" / "bsd_decks.json"))["decks"]
    deck_cf = DECKS[a.deck]["cf"]
    flags = [0] * 8 if a.plain else list(DECKS[a.deck]["flags"])
    fixes = set(T["fix"].split(",")) if T["fix"] else None
    fl = flt_fl.FLBatch(T["ckpt"], device=a.device, fixes=fixes, adapter=T["adapter"])
    policy, arm = None, None
    if a.mode == "vs":
        from bs_policy import BSBatchPolicy
        from ck_run_cfg import resolve, TIMING
        policy = BSBatchPolicy(resolve(a.card), TIMING, a.device, mode="greedy", seed0=a.seed0)
        arm = {"name": a.name, "tau": a.tau, "shield": False, "shield_opts": None,
               "live": sc.LiveParams(lock_mean=1.0, r_troop=0.6, opp_info="perfect"), "legal": "mask", "log_ticks": False,
               "strict": False}
    meta = fli_harness.run(a.mode, a.games, a.seed0, out, fl, deck_cf, flags, policy=policy, arm=arm, n_envs=a.envs,
                           threads=a.threads, shadow=a.shadow, tag=a.name)
    (out / "fli_run.json").write_text(json.dumps({"mode": a.mode, "teacher": a.teacher, "fl_ckpt": str(T["ckpt"]),
                                                  "adapter": T["adapter"], "deck": a.deck, "plain": a.plain,
                                                  "card": str(resolve(a.card)) if a.mode == "vs" else "", "tau": a.tau,
                                                  "seed0": a.seed0, "games": a.games}))
    mem = round(torch.cuda.max_memory_reserved() / 2**20) if torch.cuda.is_available() else 0
    (out / "fli_done.json").write_text(json.dumps({"games": a.games, "wall_s": meta["wall_s"], "games_per_h": meta["games_per_h"],
                                                   "cuda_max_reserved_mib": mem}))
    print("FLI_RUN_DONE", out, meta["wall_s"], "s", meta.get("shadow", ""), flush=True)


if __name__ == "__main__":
    main()
