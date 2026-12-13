import json, subprocess, sys, time
from pathlib import Path
base=Path('/home/leyanw2/katacr-reproduction')
limit=int(Path('/sys/fs/cgroup/memory.max').read_text())
threshold=limit-1024**3
peak=0; guard_triggered=False; started=time.perf_counter()
p=subprocess.Popen(sys.argv[1:])
print('MEMORY_GUARD_CHILD_PID',p.pid,'LIMIT',limit,'THRESHOLD',threshold,flush=True)
while p.poll() is None:
    current=int(Path('/sys/fs/cgroup/memory.current').read_text()); peak=max(peak,current)
    if current>=threshold:
        guard_triggered=True
        print('MEMORY_GUARD_TRIGGERED',current,'terminating only child',p.pid,flush=True)
        p.terminate()
        try: p.wait(timeout=5)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
        break
    time.sleep(1)
r={'child_pid':p.pid,'exit_code':p.wait(),'memory_limit_bytes':limit,'reserved_bytes':1024**3,'cgroup_peak_bytes':peak,'guard_triggered':guard_triggered,'seconds':time.perf_counter()-started}
(base/'logs/memory-guard.json').write_text(json.dumps(r,indent=2)+'\n')
print('MEMORY_GUARD_REPORT',json.dumps(r),flush=True)
sys.exit(137 if guard_triggered else r['exit_code'])
