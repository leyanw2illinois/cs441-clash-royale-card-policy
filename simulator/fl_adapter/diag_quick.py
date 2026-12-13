"""2026-12-08 partial-run peek at diag.jsonl (unfinished games included)."""
import json, sys
for d in sys.argv[1:]:
    R = [json.loads(l) for l in open(d + "/diag.jsonl")]
    n = len(R); A = [r for r in R if r["req"]]
    full = [r for r in R if r["el"] - r["res"] >= 9.9]
    hog = sum(r["req"][0][0] == 26000021 for r in A)
    fch = [r for r in R if r.get("fc")]
    print(d.split("/")[-1], "dec", n, "act%", round(100 * len(A) / n, 1), "full%", round(100 * len(full) / n, 1),
          "wait@full%", round(100 * sum(not r["req"] for r in full) / max(1, len(full)), 1), "hog", hog, "/", len(A),
          "forced-hog%", round(100 * sum(r["fc"][0] == 26000021 for r in fch) / max(1, len(fch)), 1),
          "pa@10", round(sum(r["pa"] for r in full) / max(1, len(full)), 3), "maxtick", max(r["tick"] for r in R))
