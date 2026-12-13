import os
p = 'rs3_prof2.py'
s = open(p).read()
R = [('self.done = False', 'self._p2done = False'), ('if not self.done:', 'if not self._p2done:'),
     ('                    self.done = True\n                    self._prof(G, of, mf)\n',
      '                    self._p2done = True\n                    try:\n                        self._prof(G, of, mf)\n                    except BaseException:       # noqa: BLE001  (the harness would swallow it)\n                        import traceback\n                        OUT.mkdir(parents=True, exist_ok=True)\n                        (OUT / "prof2.txt").write_text("prof2 failed:\\n" + traceback.format_exc()[-1500:])\n                        print("RS3_PROF2_FAIL\\n" + traceback.format_exc()[-1500:], flush=True)\n                        os._exit(1)\n')]
for o, n in R:
    assert s.count(o) == 1, o[:50]; s = s.replace(o, n)
open(p + '.tmp', 'w').write(s); os.replace(p + '.tmp', p)
print('ok')
