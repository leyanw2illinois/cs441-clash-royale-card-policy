"""2026-12-09 FL_DIAG=1 log for the Everlight seat (fl_seat_ev): same json lines as fl_diag.Diag, so diag_analyze.py
reads them, plus: bins (FL delay bin of each planned play), jit (jitter ticks), stick (planned touch tick),
sub (tick crforge got the first play), npa (pending_actions shown), afb (affordable_from_bin per open slot).
A decision's line is written when its first play is given to crforge (acc = crforge accepted) or dropped
(ex None, acc False); decisions without a play are written at once."""
import json

from fl_diag import Diag


class DiagEv(Diag):
    def __init__(self, svc, path):
        super().__init__(svc, path)
        self.waiting = {}

    def before(self, g, tick, of, ob, schema):
        super().before(g, tick, of, ob, schema)
        rs = ob["action_mask"].get("reasons", {})
        self.rec["npa"] = len(ob.get("pending_actions") or ())
        self.rec["afb"] = (rs.get("affordable_from_bin") or {}).get("slots")
        self.rec["eff"] = rs.get("effective_elixir")

    def after_plan(self, actions, plans, fl):
        self.after(actions, 1 if plans else 0, None, fl)     # parent writes the line now only when nothing is planned
        if plans and self.rec is not None:
            r, self.rec = self.rec, None
            r["bins"] = [p["bin"] for p in plans]
            r["jit"] = plans[0]["jit"]
            r["stick"] = plans[0]["stick"]
            self.waiting[id(plans[0])] = r

    def accepted_ev(self, ok, p, info):
        r = self.waiting.pop(id(p), None)
        if r is None:
            return                                          # a second play of the same decision
        r["ex"] = list(info) if info else None
        r["acc"] = bool(ok)
        r["sub"] = p.get("sub")
        self.f.write(json.dumps(r) + "\n")
        self.f.flush()
