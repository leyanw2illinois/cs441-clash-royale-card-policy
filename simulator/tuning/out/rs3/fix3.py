import os
def patch(p, R):
    s = open(p).read()
    for o, n in R:
        assert s.count(o) == 1, (p, o[:60]); s = s.replace(o, n)
    open(p + '.tmp', 'w').write(s); os.replace(p + '.tmp', p)
patch('rs3_go.sh', [
('xargs -P 4 -L 1', 'xargs -P $NP -L 1'),
('runq() {', 'NP=5\nrunq() {'),
('  add() {  # arm extra-args; 8 chunks of 8 games (5 processes; short chunks lose little when the login expires)\n    for s in 296000 296008 296016 296024 296032 296040 296048 296056; do\n      [ -f $O/$1.c$s/rs3_done.json ] && continue   # resume: skip finished chunks\n      echo "$1.$s rs3_run.py --name $1.c$s --games 8 --seed0 $s $2" >> $O/jobs_s2.txt; done\n  }',
 '  CH="296000:8 296008:8 296016:8 296024:8 296032:8 296040:8 296048:8 296056:8"\n  add() {  # arm extra-args; chunks seed0:games from $CH\n    for sg in $CH; do s=$(echo $sg | cut -d: -f1); g=$(echo $sg | cut -d: -f2)\n      [ -f $O/$1.c$s/rs3_done.json ] && continue   # resume: skip finished chunks\n      echo "$1.$s rs3_run.py --name $1.c$s --games $g --seed0 $s $2" >> $O/jobs_s2.txt; done\n  }'),
('  add R20 "--mode fair --roll fl --H 20"', '  # 23:2x: R20 games 296040-296063 as 5 shorter chunks on 5 processes (wave 1 = 5 x 8 games took about 2.6 h)\n  CH="296000:8 296008:8 296016:8 296024:8 296032:8 296040:5 296045:5 296050:5 296055:5 296060:4"\n  add R20 "--mode fair --roll fl --H 20"'),
('  N=16; [ -f $O/RUN_ABL ]', '  N=18; [ -f $O/RUN_ABL ]'),
])
patch('rs3_prof_go.sh', [("-gt 3 ]", "-gt 4 ]"), ("at most 3 rs3_run.py", "at most 4 rs3_run.py")])
print('ok')
