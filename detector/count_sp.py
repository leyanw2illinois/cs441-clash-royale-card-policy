import sys,collections,os
sys.path.insert(0,os.path.expanduser('~/katacr-reproduction/KataCR'))
from katacr.constants.label_list import idx2unit
P=os.path.expanduser('~/katacr-detector/data/Clash-Royale-Detection-Dataset/images/part2/')
SP={'arrows','freeze','giant-snowball','lightning','zap','rage','goblin-barrel','earthquake','fireball','tornado','the-log','poison','rocket'}
def count(files):
  c=collections.Counter()
  for f in files:
    t=os.path.splitext(f)[0]+'.txt'
    if not os.path.exists(t): continue
    for l in open(t):
      s=l.split()
      if s and idx2unit[int(float(s[0]))] in SP: c[idx2unit[int(float(s[0]))]]+=1
  return c
av=[l.strip() if l.strip().startswith('/') else P+l.strip() for l in open(P+'yolo_annotation.txt') if l.strip()]
print('authorval',sorted(count(av).items()))
rt=[l.strip() for l in open(os.path.expanduser('~/katacr-detector/data/realset/test.txt')) if l.strip()]
print('realtest',sorted(count(rt).items()))
tr=[l.strip() for l in open(os.path.expanduser('~/katacr-detector/data/realset/train.txt')) if l.strip()]
print('realtrain',sorted(count(tr).items()))
