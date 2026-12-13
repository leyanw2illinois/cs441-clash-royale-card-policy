import json, sys
r = json.load(open(sys.argv[1]))
cards = ["cannon", "musketeer", "the-log", "ice-golem", "skeletons", "ice-spirit", "fireball", "hog-rider"]
ages = ["0.5", "1.0", "2.0", "3.0", "4.0", "6.0"]
part = int(sys.argv[2])
names = [k for k in r if k not in ("n_states", "baseline")]
if part == 0:
    print("base", " ".join(str(round(100 * r["baseline"][c])) for c in cards))
for n in names[part * 4: part * 4 + 4]:
    print("#", n)
    for c in cards:
        print(c[:4], " ".join(str(round(100 * r[n][a][c])) for a in ages))
    if "response" in r[n]:
        q = r[n]["response"]; print("resp", q["card"], q["age"], round(q["same_lane"], 2), " ".join(k[:4] + str(round(100 * v)) for k, v in q["zones"].items()))
