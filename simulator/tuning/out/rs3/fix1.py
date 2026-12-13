import os
def patch(p, R):
    s = open(p).read()
    for o, n in R:
        assert s.count(o) == 1, (p, o[:60]); s = s.replace(o, n)
    open(p + '.tmp', 'w').write(s); os.replace(p + '.tmp', p)
patch('rs3_go.sh', [
('runq() {\n  xargs -P 4 -L 1', 'runq() {\n  xargs -P 5 -L 1'),
('if [ ! -f $O/DONE_S1 ]; then\n  cat > $O/jobs_s1.txt', 'if [ ! -f $O/DONE_S1 ]; then\n  while pgrep -u "$USER" -f "rs3_run.py --name T" > /dev/null; do sleep 20; done   # restarted queue: let running smoke jobs end\n  cat > $O/jobs_s1.txt'),
('  add() {  # arm extra-args\n    for s in 296000 296016 296032 296048; do\n      echo "$1.$s rs3_run.py --name $1.c$s --games 16 --seed0 $s $2" >> $O/jobs_s2.txt; done\n  }',
 '  add() {  # arm extra-args; 8 chunks of 8 games (5 processes; short chunks lose little when the login expires)\n    for s in 296000 296008 296016 296024 296032 296040 296048 296056; do\n      [ -f $O/$1.c$s/rs3_done.json ] && continue   # resume: skip finished chunks\n      echo "$1.$s rs3_run.py --name $1.c$s --games 8 --seed0 $s $2" >> $O/jobs_s2.txt; done\n  }'),
('# step 1 smoke + timing', '# 5 processes, 8-game chunks in step 2.\n# step 1 smoke + timing'),
('EOF\n  runq $O/jobs_s1.txt', 'EOF\n  for n in T30 T20 T10 Tf; do [ -f $O/smoke/$n/rs3_done.json ] && sed -i "/^$n /d" $O/jobs_s1.txt; done   # resume: skip finished\n  runq $O/jobs_s1.txt'),
('  N=$(grep -c . $O/jobs_s2.txt)\n  [ "$(ls $O/*.c*/rs3_done.json | wc -l)" -eq "$N" ]', '  N=32; [ -f $O/DO_R30 ] && N=40\n  [ "$(ls $O/*.c*/rs3_done.json | wc -l)" -eq "$N" ]'),
])
patch('rs3_report.py', [
('est. 64-game arm min (4 procs x 16)', 'est. 64-game arm min (5 procs, 8 x 8-game chunks)'),
('est = j["wall_s"] * 16.0 / n / 60.0', 'est = j["wall_s"] * 8.0 / n * 8.0 / 5.0 / 60.0'),
('estimate = smoke wall x 16 / games, no credit', 'estimate = smoke wall x 8 / games x 8 chunks / 5 procs, no credit'),
])
print('ok')
