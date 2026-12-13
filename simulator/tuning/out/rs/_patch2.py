s = open("rs_search.py").read()
def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (a, s.count(a))
    s = s.replace(a, b)
rep("    def decide_batch(self, reqs):\n        if not reqs:\n            return []\n        assert self.mode",
    "    def decide_batch(self, reqs, fast=False):\n        if not reqs:\n            return []\n        with torch.autocast(\"cuda\", dtype=torch.bfloat16, enabled=bool(fast) and str(self.dev).startswith(\"cuda\")):\n            return self._decide(reqs)\n\n    @torch.no_grad()\n    def _decide(self, reqs):\n        assert self.mode")
rep("        self.n_slots = n_slots\n        self.R = _VB(n_slots, threads, install=str(BH.INSTALL), tables=str(BH.TABLES),\n                     config=LadderConfig(decision_ticks=dtk, max_ticks=8000))\n        deck = list(deck or sc.HOG26_CF)\n        self.R.reset([290000] * n_slots, deck, deck)\n",
    "        self.n_slots = n_slots\n        self.deck = list(deck or sc.HOG26_CF)\n        self.Rs = {}\n        self.mk_vec = lambda m: _VB(m, threads, install=str(BH.INSTALL), tables=str(BH.TABLES),\n                                    config=LadderConfig(decision_ticks=dtk, max_ticks=8000))\n        self.R = self.vec(16)\n")
rep("    # ---------------------------------------------------------------------------------------------------- helpers\n",
    "    # ---------------------------------------------------------------------------------------------------- helpers\n    def vec(self, n):\n        \"\"\"The smallest rollout vector (16, 32, ... n_slots) holding n targets (idle targets are stepped too).\"\"\"\n        m = 16\n        while m < n and m < self.n_slots:\n            m *= 2\n        m = min(max(m, n), self.n_slots) if n > 16 else 16\n        if m not in self.Rs:\n            R = self.mk_vec(m)\n            R.reset([290000] * m, self.deck, self.deck)\n            self.Rs[m] = R\n        return self.Rs[m]\n\n")
rep("        R, n = self.R, len(tasks)\n", "        n = len(tasks)\n        R = self.R = self.vec(n)\n")
rep("self.pol.decide_batch(reqs)):", "self.pol.decide_batch(reqs, fast=True)):")
open("rs_search.py", "w").write(s)
print("patched")
