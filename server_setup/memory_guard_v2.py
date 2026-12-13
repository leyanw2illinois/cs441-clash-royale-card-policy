"""Run a command in its own process group; stop the whole group (main +
DataLoader workers) if the session cgroup comes within --margin-gb of its
limit.  Report goes to --report."""
import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--margin-gb", type=float, default=3.0)
p.add_argument("--report", required=True)
p.add_argument("cmd", nargs=argparse.REMAINDER)
a = p.parse_args()
cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
limit = int(Path("/sys/fs/cgroup/memory.max").read_text())
threshold = limit - int(a.margin_gb * 1024 ** 3)
child = subprocess.Popen(cmd, start_new_session=True)
print("GUARD child", child.pid, "limit_gb", round(limit / 1024 ** 3, 1), "threshold_gb", round(threshold / 1024 ** 3, 1), flush=True)
peak, triggered, t0 = 0, False, time.time()
while child.poll() is None:
  cur = int(Path("/sys/fs/cgroup/memory.current").read_text()); peak = max(peak, cur)
  if cur >= threshold:
    triggered = True
    print("GUARD triggered at", round(cur / 1024 ** 3, 2), "GB; stopping process group", flush=True)
    os.killpg(child.pid, signal.SIGTERM)
    try: child.wait(timeout=10)
    except subprocess.TimeoutExpired: os.killpg(child.pid, signal.SIGKILL); child.wait()
    break
  time.sleep(0.5)
rep = {"exit_code": child.wait(), "limit_gb": round(limit / 1024 ** 3, 2), "peak_gb": round(peak / 1024 ** 3, 2),
       "guard_triggered": triggered, "minutes": round((time.time() - t0) / 60, 1), "cmd": cmd}
Path(a.report).write_text(json.dumps(rep, indent=1)); print("GUARD_REPORT", json.dumps(rep), flush=True)
