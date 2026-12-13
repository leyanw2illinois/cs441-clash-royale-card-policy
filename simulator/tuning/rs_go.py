"""rs (2026-12-09): job driver for the rollout-search study (NEW file).  Resumable: rs_run.py skips finished chunks.

  nohup python rs_go.py [PLAN] > out/rs/rs_go.log 2>&1 &

Runs the plan's jobs in order with 1 process until ALL_DONE_FLT is in out/flt/full/flt_go.log, then up to MAXPAR
(default 3).  Prints RS_JOB lines, a report (rs_report.py) after every finished job, and ALL_DONE_RS at the end."""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
FLT_LOG = HERE / "out" / "flt" / "full" / "flt_go.log"
MAXPAR = 3
OUTD = HERE / "out" / "rs"


def jobs_main():
    J = []
    for c in range(1):
        s0 = 290000 + 50 * c
        J.append(("m_off_c%d" % c, ["--opp", "mirror", "--mode", "off", "--games", "100", "--seed0", str(s0)]))
        for seat in (0, 1):
            J.append(("m_priv_s%d_c%d" % (seat, c), ["--opp", "mirror", "--mode", "priv", "--seat", str(seat), "--games", "100", "--seed0", str(s0)]))
        f0 = 291000 + 50 * c
        J.append(("fl_off_c%d" % c, ["--opp", "fl", "--mode", "off", "--games", "100", "--seed0", str(f0)]))
        J.append(("fl_priv_c%d" % c, ["--opp", "fl", "--mode", "priv", "--games", "100", "--seed0", str(f0)]))
    for c in range(1):
        s0 = 290000 + 50 * c
        for seat in (0, 1):
            J.append(("m_fair_s%d_c%d" % (seat, c), ["--opp", "mirror", "--mode", "fair", "--seat", str(seat), "--games", "100", "--seed0", str(s0)]))
        J.append(("fl_fair_c%d" % c, ["--opp", "fl", "--mode", "fair", "--games", "100", "--seed0", str(291000 + 50 * c)]))
    return J


def jobs_abl():
    """cost ablations (mirror, privileged, 100 seeds x both seats): K 3 / H 6, and search at 30 % of would-be plays."""
    J = []
    for nm, extra in (("k3h6", ["--K", "3", "--H", "6"]), ("f30", ["--frac", "0.3"])):
        for seat in (0, 1):
            J.append(("m_priv_%s_s%d_c0" % (nm, seat), ["--opp", "mirror", "--mode", "priv", "--seat", str(seat), "--games", "100",
                                                        "--seed0", "290000"] + extra))
    return J


PLANS = {"main": jobs_main, "abl": jobs_abl}


def par_now():
    try:
        return MAXPAR if "ALL_DONE_FLT" in FLT_LOG.read_text() else 1
    except OSError:
        return 1


def main():
    plan = sys.argv[1] if len(sys.argv) > 1 else "main"
    J = PLANS[plan]()
    (OUTD / "logs").mkdir(parents=True, exist_ok=True)
    todo = [j for j in J if not (OUTD / j[0] / "rs_done.json").is_file()]
    print("RS_PLAN", plan, "jobs", len(J), "todo", len(todo), flush=True)
    run = []
    while todo or run:
        for p in list(run):
            if p[1].poll() is not None:
                run.remove(p)
                print("RS_JOB done", p[0], "rc", p[1].returncode, "wall %.0f s" % (time.time() - p[2]), time.strftime("%H:%M:%S"), flush=True)
                subprocess.run(["nice", "-n", "10", PY, str(HERE / "rs_report.py")], cwd=str(HERE))
        while todo and len(run) < par_now():
            name, args = todo.pop(0)
            log = open(OUTD / "logs" / (name + ".log"), "a")
            p = subprocess.Popen(["nice", "-n", "10", PY, "-u", str(HERE / "rs_run.py"), "--name", name] + args,
                                 stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE))
            run.append((name, p, time.time()))
            print("RS_JOB start", name, " ".join(args), time.strftime("%H:%M:%S"), flush=True)
        time.sleep(10)
    print("ALL_DONE_RS", flush=True)


if __name__ == "__main__":
    main()
