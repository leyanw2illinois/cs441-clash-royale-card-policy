"""Digest of eval_heldout.py rows for a cross-machine check: sha256 over the sorted
(episode, anchor, kind, stride, pred_slot, pred_x, pred_y, pred_delay) tuples, plus a
probability fingerprint.  Usage: rows_digest.py ROWS.json"""
import hashlib
import json
import sys

rows = json.load(open(sys.argv[1]))
key = sorted((r["episode"], r["anchor"], r["kind"], r["stride"], r["pred_slot"], r["pred_x"], r["pred_y"], r["pred_delay"])
             for r in rows)
digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()
fp = sorted((r["episode"], r["anchor"], r["kind"], r["stride"], round(max(r["p_sel"]), 2), round(max(r["p_y"]), 2),
             round(max(r["p_x"]), 2), round(max(r["p_delay"]), 2)) for r in rows if "p_y" in r)
print("rows", len(rows), "argmax_digest", digest[:16], "prob_fingerprint", hashlib.sha256(json.dumps(fp).encode()).hexdigest()[:16])
print("first rows:", key[:3])
