import os
def patch(p, R):
    s = open(p).read()
    for o, n in R:
        assert s.count(o) == 1, (p, o[:60]); s = s.replace(o, n)
    open(p + '.tmp', 'w').write(s); os.replace(p + '.tmp', p)
patch('rs3_go.sh', [
('NP=5\nrunq() {', 'NP=9   # 23:4x coordinator: up to ~12 python processes on the 12-CPU pod (single-threaded each)\nexport OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1\nrunq() {'),
('  while pgrep -u "$USER" -f "rs3_run.py --name" > /dev/null; do sleep 30; done   # restarted queue: let orphaned chunks end first\n', ''),
('      [ -f $O/$1.c$s/rs3_done.json ] && continue   # resume: skip finished chunks\n',
 '      [ -f $O/$1.c$s/rs3_done.json ] && continue   # resume: skip finished chunks\n      pgrep -u "$USER" -f "rs3_run.py --name $1.c$s " > /dev/null && continue   # still running from an earlier queue\n'),
('296040:5 296045:5 296050:5 296055:5 296060:4"', '296040:3 296043:3 296046:3 296049:3 296052:3 296055:3 296058:2 296060:2 296062:2"'),
('  $PY rs3_report.py arms > $O/logs/arms.log 2>&1\n', '  while pgrep -u "$USER" -f "rs3_run.py --name" > /dev/null; do sleep 30; done   # chunks of an earlier queue\n  $PY rs3_report.py arms > $O/logs/arms.log 2>&1\n'),
('  N=18; [ -f $O/RUN_ABL ]', '  N=22; [ -f $O/RUN_ABL ]'),
])
patch('rs3_prof_go.sh', [("-gt 4 ]", "-gt 11 ]"), ("at most 4 rs3_run.py", "at most 11 rs3_run.py")])
print('ok')
