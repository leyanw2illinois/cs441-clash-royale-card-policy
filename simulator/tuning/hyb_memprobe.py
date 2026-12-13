"""hyb: where does hyb_run's memory grow? Runs hyb_run.main (A vs FL General, 4 envs, seeds 299590-299593, output to
out/hyb/memprobe/) with tracemalloc; every 45 s prints RSS and the top Python allocation growth by file:line."""
import os, sys, signal, tracemalloc, resource
sys.argv = ["hyb_run.py", "--name", "memprobe", "--agent", "A", "--opp", "general", "--lo", "299590", "--hi", "299593",
            "--envs", "4", "--outdir", os.path.expanduser("~/katacr-reproduction/sim/tuning/out/hyb/memprobe")]
tracemalloc.start(8)
snap0 = [None]


def rss():
    return int(open("/proc/self/statm").read().split()[1]) * 4096 // 2**20


def tick(sig, frm):
    s = tracemalloc.take_snapshot()
    cur, peak = tracemalloc.get_traced_memory()
    print("MEM rss_mb %d traced_mb %.0f" % (rss(), cur / 2**20), flush=True)
    if snap0[0] is not None:
        for st in s.compare_to(snap0[0], "lineno")[:6]:
            print("  GROW", str(st)[:220], flush=True)
    else:
        snap0[0] = s
    signal.alarm(45)


signal.signal(signal.SIGALRM, tick)
signal.alarm(45)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hyb_run
hyb_run.main()
