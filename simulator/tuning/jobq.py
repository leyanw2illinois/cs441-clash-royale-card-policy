"""Run shell commands from a file, N at a time.  python jobq.py jobs.txt 4 out/p3/jobq.log"""
import subprocess
import sys
import time

jobs = [l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]
n, log = int(sys.argv[2]), sys.argv[3]
running, i = [], 0
while i < len(jobs) or running:
  while i < len(jobs) and len(running) < n:
    running.append((subprocess.Popen(jobs[i], shell=True), jobs[i], time.time()))
    i += 1
  time.sleep(2)
  for r in running[:]:
    if r[0].poll() is not None:
      running.remove(r)
      open(log, "a").write(f"DONE rc={r[0].returncode} {time.time() - r[2]:.0f}s {r[1][:160]}\n")
open(log, "a").write(f"ALLDONE {sys.argv[1]}\n")
