"""rs3 (2026-12-10): where does one FL model call (65-85 ms) go?  Measurement only (NEW file).

  python rs3_prof2.py [--t0 1800] [--seed 294219]   -> out/rs3/prof/prof2.json, prof2.txt

One plain game (xi_r1 vs FL General, rs3_run harness).  At the first FL call with tick >= t0, for batch 1 / 8 / 32 of
fresh rs3_fast clones on the same observation (median of 5 repeats, fresh clones each time):
  obs        adapter observation (CPU, per row)
  tensorize  V4 tensorizer + concatenate (CPU)
  h2d        hb.to_model_input(cuda) incl. synchronize (host -> device)
  fwd        model.act on the GPU incl. synchronize
  d2h        actions.to("cpu")
  cpu_fwd    the same forward with a CPU copy of the checkpoint, 1 thread (inputs built on the CPU), and whether its
             argmax actions equal the GPU's
  kernels    CUDA kernel launches in one GPU forward (torch.profiler), if available
Then the process exits (no rs3_done.json)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch                    # noqa: E402
import rs3_run as RR            # noqa: E402
import rs3_fast as RF           # noqa: E402

FF = RR.FR.flt_fl
OUT = HERE / "out" / "rs3" / "prof"


def sync():
    torch.cuda.synchronize()


def med(x):
    x = sorted(x)
    return round(x[len(x) // 2], 2)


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


class Prof2FL(RR.RegFL):
    T0 = 1800

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._p2done = False

    def step(self, items):
        if not self._p2done:
            for (G, of, mf, tick) in items:
                if tick >= self.T0 and G.started and G.n_act > 0:
                    self._p2done = True
                    try:
                        self._prof(G, of, mf)
                    except BaseException:       # noqa: BLE001  (the harness would swallow it)
                        import traceback
                        OUT.mkdir(parents=True, exist_ok=True)
                        (OUT / "prof2.txt").write_text("prof2 failed:\n" + traceback.format_exc()[-1500:])
                        print("RS3_PROF2_FAIL\n" + traceback.format_exc()[-1500:], flush=True)
                        os._exit(1)
        return super().step(items)

    @torch.inference_mode()
    def _prof(self, G, of, mf):
        cpu = torch.device("cpu")
        mcpu = FF.load_policy_v4(self.ckpt, device=cpu).model
        mcpu.eval()
        R = {"threads": torch.get_num_threads()}
        for nb in (1, 8, 32):
            T = {k: [] for k in ("obs", "tensorize", "h2d", "fwd", "d2h", "cpu_in", "cpu_fwd")}
            same = 0
            for rep in range(5):
                Xs = [RF.clone_fast(G, self) for _ in range(nb)]
                t = time.perf_counter()
                obs = [X._ob(of, mf) for X in Xs]
                T["obs"].append((time.perf_counter() - t) * 1e3)
                t = time.perf_counter()
                hbs = [X.tz.tensorize(ob, validate=False) for X, ob in zip(Xs, obs)]
                hb = hbs[0] if len(hbs) == 1 else FF.concatenate_padded_tensor_records(tuple(hbs))
                T["tensorize"].append((time.perf_counter() - t) * 1e3)
                sync(); t = time.perf_counter()
                mb = hb.to_model_input(self.dev)
                st = FF.RecurrentPolicyStateV4(hidden=torch.cat([X.state.hidden for X in Xs]),
                                               cell=torch.cat([X.state.cell for X in Xs]))
                es = torch.tensor([X.first for X in Xs], dtype=torch.bool, device=self.dev)
                sync(); T["h2d"].append((time.perf_counter() - t) * 1e3)
                t = time.perf_counter()
                o = self.model.act(mb, st, episode_start=es, validate=False)
                sync(); T["fwd"].append((time.perf_counter() - t) * 1e3)
                t = time.perf_counter()
                ag = o.actions.to("cpu")
                T["d2h"].append((time.perf_counter() - t) * 1e3)
                t = time.perf_counter()
                mbc = hb.to_model_input(cpu)
                stc = FF.RecurrentPolicyStateV4(hidden=st.hidden.cpu(), cell=st.cell.cpu())
                esc = es.cpu()
                T["cpu_in"].append((time.perf_counter() - t) * 1e3)
                t = time.perf_counter()
                oc = mcpu.act(mbc, stc, episode_start=esc, validate=False)
                T["cpu_fwd"].append((time.perf_counter() - t) * 1e3)
                same += int(act_eq(oc.actions.to("cpu"), ag))
                if nb == 8 and rep == 4:
                    try:
                        from torch.profiler import profile, ProfilerActivity
                        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pr:
                            self.model.act(mb, st, episode_start=es, validate=False)
                            sync()
                        ev = pr.key_averages()
                        R["kernels_b8"] = int(sum(e.count for e in ev if getattr(e, "device_type", None) is not None
                                                  and "CUDA" in str(e.device_type)))
                        R["cuda_launch_calls_b8"] = int(sum(e.count for e in ev if e.key == "cudaLaunchKernel"))
                        R["top_cpu_ops_b8"] = [[e.key, round(e.cpu_time_total / 1e3, 2), e.count] for e in
                                               sorted(ev, key=lambda e: -e.self_cpu_time_total)[:8]]
                    except Exception as e:      # noqa: BLE001
                        R["prof_err"] = str(e)[:200]
            R["b%d" % nb] = {k: med(v) for k, v in T.items()}
            R["b%d" % nb]["cpu_actions_equal"] = "%d/5" % same
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "prof2.json").write_text(json.dumps(R, indent=1))
        L = ["rs3 FL call breakdown (median of 5, ms per CALL; 9-12 other rs3 processes share the GPU slice and CPUs)"]
        for nb in (1, 8, 32):
            L.append("  batch %2d: %s" % (nb, R["b%d" % nb]))
        for k in ("kernels_b8", "cuda_launch_calls_b8", "top_cpu_ops_b8", "prof_err"):
            if k in R:
                L.append("  %s: %s" % (k, R[k]))
        (OUT / "prof2.txt").write_text("\n".join(L) + "\n")
        print("RS3_PROF2_DONE\n" + "\n".join(L), flush=True)
        os._exit(0)


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--t0", type=int, default=1800)
    p.add_argument("--seed", type=int, default=294219)
    a = p.parse_args()
    assert 294200 <= a.seed <= 294219
    Prof2FL.T0 = a.t0
    RR.RegFL = Prof2FL
    sys.argv = ["rs3_run.py", "--name", "Q%d" % a.t0, "--mode", "off", "--games", "1", "--seed0", str(a.seed),
                "--outdir", str(OUT)]
    RR.main()
    print("game ended before the profile point", flush=True)


if __name__ == "__main__":
    main()
