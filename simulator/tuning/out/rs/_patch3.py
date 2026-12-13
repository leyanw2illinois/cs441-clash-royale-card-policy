s = open("rs_search.py").read()
def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (a, s.count(a))
    s = s.replace(a, b)
rep("        self.changed = {\"searched\": 0, \"kept\": 0, \"other_play\": 0, \"wait\": 0}\n",
    "        self.changed = {\"searched\": 0, \"kept\": 0, \"other_play\": 0, \"wait\": 0}\n        self.t_print = time.time()\n")
rep("                d.update({\"card\": card, \"x\": int(x), \"y\": int(y), \"slot_index\": reqs[it[\"ri\"]][\"hand\"].index(card)})\n        return out\n",
    "                d.update({\"card\": card, \"x\": int(x), \"y\": int(y), \"slot_index\": reqs[it[\"ri\"]][\"hand\"].index(card)})\n        if time.time() - self.t_print > 60:\n            self.t_print = time.time()\n            st = self.searcher.stats\n            print(\"[rs] t_game %.1f | searches %d, %.3f s each | fork %.0f s, step %.0f s, pol %.0f s, rows %d, targets %d | %s\" % (\n                items[0][\"t\"], st[\"searches\"], st[\"wall\"] / max(1, st[\"searches\"]), st[\"fork_s\"], st[\"step_s\"], st[\"pol_s\"],\n                st[\"rows\"], st[\"targets\"], self.changed), flush=True)\n        return out\n")
open("rs_search.py", "w").write(s)
print("patched")
