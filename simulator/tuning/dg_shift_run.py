"""dg_ intervention: bsd_run.py with the LEARNER's Hog Rider placements moved by DY rows (policy frame) - everything
else unchanged.  usage: dg_shift_run.py --dy N [--yset Y] <bsd_run.py args>
--dy +1 moves every learner hog-rider play one row further from the river (own frame of the logged plays, seat 0:
larger y); --yset Y instead sets y to Y when the play is at y Y+1 (e.g. back row -> bridge row)."""
import sys
argv = sys.argv[1:]
DY, YSET = 0, None
if '--dy' in argv:
    i = argv.index('--dy'); DY = int(argv[i + 1]); del argv[i:i + 2]
if '--yset' in argv:
    i = argv.index('--yset'); YSET = int(argv[i + 1]); del argv[i:i + 2]
sys.argv = [sys.argv[0]] + argv
import bsd_run as BR
Base = BR.BSBatchPolicy
STATS = {'hog': 0, 'moved': 0}

class Shifted(Base):
    def decide_batch(self, reqs):
        out = super().decide_batch(reqs)
        for o in out:
            if o and o.get('play') and o.get('card') == 'hog-rider' and o.get('y') is not None:
                STATS['hog'] += 1
                if YSET is not None:
                    if o['y'] == YSET + 1:
                        o['y'] = YSET; STATS['moved'] += 1
                elif DY and o['y'] == 17:       # bridge row only (pre_v3 greedy puts 92 % of hogs there)
                    o['y'] = o['y'] + DY; STATS['moved'] += 1
        return out

def factory(*a, **kw):
    if 'seed0' in kw:            # the learner (bsd_run builds it first, with seed0); the opponent has no seed0
        return Shifted(*a, **kw)
    return Base(*a, **kw)
BR.BSBatchPolicy = factory
BR.main()
print('DG_SHIFT', STATS, flush=True)
