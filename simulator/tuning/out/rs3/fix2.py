import os
def patch(p, R):
    s = open(p).read()
    for o, n in R:
        assert s.count(o) == 1, (p, o[:60]); s = s.replace(o, n)
    open(p + '.tmp', 'w').write(s); os.replace(p + '.tmp', p)
patch('rs3_go.sh', [
('# 5 processes, 8-game chunks in step 2.', '# 4 processes (1 CPU worker left for profiling), 8-game chunks in step 2.\n# 21:1x coordinator: step 2 = F0 + R20 only (R10/Fold/R30 only if out/rs3/RUN_ABL); distillation only if out/rs3/GO_DISTILL.'),
('xargs -P 5 -L 1', 'xargs -P 4 -L 1'),
('if [ ! -f $O/DONE_S2 ]; then\n  : > $O/jobs_s2.txt', 'if [ ! -f $O/DONE_S2 ]; then\n  while pgrep -u "$USER" -f "rs3_run.py --name" > /dev/null; do sleep 30; done   # restarted queue: let orphaned chunks end first\n  : > $O/jobs_s2.txt'),
('  add R10 "--mode fair --roll fl --H 10"\n  add Fold "--mode fair --roll fli_ge --H 10"\n  [ -f $O/DO_R30 ] && add R30 "--mode fair --roll fl --H 30"',
 '  if [ -f $O/RUN_ABL ]; then\n    add R10 "--mode fair --roll fl --H 10"\n    add Fold "--mode fair --roll fli_ge --H 10"\n    [ -f $O/DO_R30 ] && add R30 "--mode fair --roll fl --H 30"\n  fi'),
('  N=32; [ -f $O/DO_R30 ] && N=40', '  N=16; [ -f $O/RUN_ABL ] && N=32 && [ -f $O/DO_R30 ] && N=40'),
('if [ -f $O/RULE_MET ]; then\n', 'if [ -f $O/RULE_MET ] && [ ! -f $O/GO_DISTILL ]; then echo "== RULE_MET ($(cat $O/RULE_MET)); distillation waits for out/rs3/GO_DISTILL"; exit 0; fi\nif [ -f $O/RULE_MET ]; then\n'),
])
print('ok')
