# hyb: hyb_go.sh takes ENVS (envs per process, default 32), SKIP (grep -v pattern of run names already running) and
# caps the JVM heap (JAVA_TOOL_OPTIONS -Xmx1g); memory note in out/hyb/logs/memwatch.txt
p = 'hyb_go.sh'
s = open(p).read()
old = 'cat $JOBS | xargs'
new = '''[ -z "$ENVS" ] && ENVS=32
[ -z "$SKIP" ] && SKIP=NONE_SKIPPED
export JAVA_TOOL_OPTIONS=-Xmx1g
grep -v -E -- "--name ($SKIP) " $JOBS | sed "s/$/ --envs $ENVS/" | xargs'''
assert old in s
s = s.replace(old, new)
open(p, 'w').write(s)
print('ok')
