"""crforge 16.635.8 table rows (name, global_id) vs FirstLight 15.535 entity archetype catalog (node names, global ids).
Writes identity_map.json: per crforge row name the FL archetype key and global id to send as native_data_global_id."""
import gzip, json, os
T = os.path.expanduser("~/katacr-reproduction/sim/crforge-cache/tables/16.635.8")
FL = os.path.expanduser("~/katacr-reproduction/third_party/FirstLight_CR/native_runner/data/competitive")
cat = json.load(gzip.open(FL + "/model_catalogs.json.gz"))["catalogs"]["entity_archetype_catalog"]
fl_char = {name: gid for gid, name in cat["character_global_ids"]}
fl_node = {}
for key, node in zip(cat["archetype_keys"], cat["archetype_node_ids"]):
    if node:
        fl_node[node.split(".", 1)[1]] = key
for alias, canon in cat["archetype_node_aliases"]:
    fl_node.setdefault(alias.split(".", 1)[1], canon)
cf = {}
for table in ("characters", "buildings", "projectiles", "area_effect_objects"):
    for name, row in json.load(open(f"{T}/{table}.json"))["rows"].items():
        cf[name] = (table, int(row.get("global_id", -1)))
out, stats = {}, {"same_gid": 0, "moved_gid": 0, "name_only": 0, "cf_only": 0}
moved = []
for name, (table, gid) in sorted(cf.items()):
    key = None; fl_gid = None
    if name in fl_char:
        fl_gid = fl_char[name]; key = "form:" + name
    elif name in fl_node:
        key = fl_node[name]
        ns, raw = key.split(":", 1)
        fl_gid = int(raw) if ns in ("projectile", "area") else None
    if key is None:
        stats["cf_only"] += 1
        continue
    if fl_gid == gid:
        stats["same_gid"] += 1
    elif fl_gid is not None and fl_gid < 2 ** 31 and fl_gid // 1000000 == gid // 1000000:
        stats["moved_gid"] += 1; moved.append((name, gid, fl_gid))
    else:
        stats["name_only"] += 1
    out[name] = {"table": table, "cf_gid": gid, "fl_key": key, "fl_gid": fl_gid}
fl_names = set(fl_char) | set(fl_node)
stats["fl_only"] = len(fl_names - set(cf))
json.dump({"stats": stats, "map": out, "moved": moved, "fl_only": sorted(fl_names - set(cf))},
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "identity_map.json"), "w"), indent=1)
print(stats); print("moved", moved[:6]); print("fl_only", sorted(fl_names - set(cf))[:25])
