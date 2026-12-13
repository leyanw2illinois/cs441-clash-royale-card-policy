import json, sys, glob, collections
for mode in ("vs", "flplays", "flplain"):
    for d in sorted(glob.glob("out/flt/dev/decks_%s/d*__fl" % mode)):
        G = [json.loads(l) for l in open(d + "/games.jsonl")]
        if not G:
            continue
        sk = collections.Counter()
        for g in G:
            for k, v in g["fl"]["adapter"].items():
                if k.startswith("skip_unknown"):
                    sk[k[13:]] += v
        err = sum(g["fl"]["n_errors"] for g in G)
        e1 = next((g["fl"]["errors"][0][:70] for g in G if g["fl"]["errors"]), "")
        W = sum(g["winner"] == 0 for g in G); Lo = sum(g["winner"] == 1 for g in G)
        pm = sum(g["fl"]["plays"] for g in G) / max(1e-9, sum(g["t_end"] for g in G)) * 60
        lk = sum(g["fl"]["leak"] for g in G) / len(G)
        print(mode, d.split("/")[-1][:-4], "n", len(G), "ours W-L %d-%d" % (W, Lo), "FL plays/min %.1f leak %.1f" % (pm, lk),
              "err", err, e1, "| skipped rows", dict(sk.most_common(4)))
