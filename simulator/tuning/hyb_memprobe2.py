"""hyb: memory growth source, take 2: F vs FL General (no our model), 4 envs, seeds 299590-299593 -> out/hyb/memprobe2/;
every 60 s: RSS, traced MB, top-4 growth since the 60 s snapshot grouped by full traceback (8 frames)."""
import os, sys, signal, tracemalloc
sys.argv = ["hyb_run.py", "--name", "memprobe2", "--agent", "F", "--opp", "general", "--lo", "299590", "--hi", "299593",
            "--envs", "4", "--outdir", os.path.expanduser("~/katacr-reproduction/sim/tuning/out/hyb/memprobe")]
tracemalloc.start(10)
snap0 = [None]
k = [0]


def rss():
    return int(open("/proc/self/statm").read().split()[1]) * 4096 // 2**20


def tick(sig, frm):
    k[0] += 1
    s = tracemalloc.take_snapshot()
    cur, peak = tracemalloc.get_traced_memory()
    print("MEM t %d rss_mb %d traced_mb %.0f" % (60 * k[0], rss(), cur / 2**20), flush=True)
    if snap0[0] is None:
        snap0[0] = s
    elif k[0] % 2 == 1:
        for st in s.compare_to(snap0[0], "traceback")[:4]:
            print("  GROW %.1f MB n %d" % (st.size_diff / 2**20, st.count_diff), flush=True)
            for fr in st.traceback.format()[-16:]:
                print("     ", fr.strip()[:150], flush=True)
    signal.alarm(60)


signal.signal(signal.SIGALRM, tick)
signal.alarm(60)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hyb_run
hyb_run.main()
