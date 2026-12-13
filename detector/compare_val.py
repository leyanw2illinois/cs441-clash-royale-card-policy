import json, sys
b = json.load(open(sys.argv[1])); c = json.load(open(sys.argv[2]))
print("base map50 %.3f map %.3f | new map50 %.3f map %.3f" % (b["map50"], b["map"], c["map50"], c["map"]))
d = sorted((c["per_class"][k]["map50"] - v["map50"], k) for k, v in b["per_class"].items() if k in c["per_class"])
print("worst", [(k, round(x, 2)) for x, k in d[:8]])
print("best", [(k, round(x, 2)) for x, k in d[-8:]])
