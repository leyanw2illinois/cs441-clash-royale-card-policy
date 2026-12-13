import pyarrow.parquet as pq, glob, collections, json
D="/home/leyanw2/katacr-reproduction/data/hf_firstlight/"
fa=sorted(glob.glob(D+"actions/*.parquet"))[:3]
srcs=collections.Counter(); au=collections.Counter(); ex=None; npl=collections.Counter()
for p in fa:
  t=pq.read_table(p).to_pylist()
  for r in t:
    if r["kind"]!="activate_ability": continue
    s=r["ability_source_candidates"] or []
    srcs["|".join(s)]+=1; au[str(r["ability_source_authoritative"])]+=1
    npl[(r["card_play_number"], r["replay_tick_20hz"] is None)]+=0
    if ex is None and len(s)==1 and s[0].endswith("-hero"): ex={k:r[k] for k in r if k not in ("event_json","schema_version")}; ej=r["event_json"]
print(srcs.most_common(25)); print(au.most_common(5)); print(ex); print(ej[:500])
fr=sorted(glob.glob(D+"replays/*.parquet"))[0]
R=pq.read_table(fr,columns=["payload_json"]).column(0).to_pylist()[:3000]
h=collections.Counter(); hk=collections.Counter()
for pj in R:
  b=json.loads(pj)["battle"]
  for s in ("team","opponent"):
    hs=[x["card_key"] for x in b[s]["players"][0]["deck"] if x["card_key"].endswith("-hero")]
    h[len(hs)]+=1; hk.update(hs)
print("heroes per deck", h, hk.most_common())
