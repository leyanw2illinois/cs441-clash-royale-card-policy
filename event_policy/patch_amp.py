s = open("model.py").read()
a = "return F.log_softmax(self.pos_head(torch.cat([sel, g], -1)), -1)"
assert a in s
open("model.py", "w").write(s.replace(a, "return F.log_softmax(self.pos_head(torch.cat([sel, g], -1)).float(), -1)", 1))
s = open("train_big.py").read()
a = "  logits, logp = model(b)\n  l_card = F.cross_entropy(logits, b[\"label\"]"
assert a in s
s = s.replace(a, "  with torch.autocast(\"cuda\", dtype=torch.bfloat16, enabled=bool(getattr(a, \"amp\", False))):\n    logits, logp = model(b)\n  logits = logits.float()\n  l_card = F.cross_entropy(logits, b[\"label\"]", 1)
a = "  p.add_argument(\"--device\", default=\"cuda\")\n"
assert a in s
s = s.replace(a, a + "  p.add_argument(\"--amp\", action=\"store_true\", help=\"bfloat16 autocast for the forward pass (training only)\")\n", 1)
open("train_big.py", "w").write(s)
print("PATCHED")
