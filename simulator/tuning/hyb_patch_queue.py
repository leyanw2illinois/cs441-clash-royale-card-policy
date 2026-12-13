# hyb 19:46: A passed the pre-registered dev rule -> 'conf' mode puts the confirmation jobs FIRST and keeps the
# unfinished dev jobs (mirrors, then A2) after them.
p = 'hyb_queue.sh'
s = open(p).read()
old = '''  : > $Q
  for a in A X F; do for c in 0 1 2 3;'''
new = '''  mv $Q $Q.dev
  : > $Q
  for a in A X F; do for c in 0 1 2 3;'''
assert old in s
s = s.replace(old, new)
old = '''; done; done
fi
'''
new = '''; done; done
  cat $Q.dev >> $Q
fi
'''
assert old in s
s = s.replace(old, new)
open(p, 'w').write(s)
print('ok')
