import json, gzip, re
O = 'out/replay1/'
v1 = open(O + 'report_v1.txt').read().split('\n')
S = json.load(gzip.open(O + 'states.json.gz')); fr = S['frames']
R = json.load(open(O + 'replay_result.json'))
def tw(f):
    return {(u[2], u[4]): u[6] for u in f['entities'] if u[3] == 'tower'}
head = '\n'.join(v1[:8]).replace('rp_replay.py', 'rp_replay2.py (v2: building-tile fix)')
L = [head, '',
'VERSION 2 (this file). v1 files are kept with a _v1 suffix. Only change: the deploy tile of even-footprint buildings.',
'',
'PLAY COORDINATES',
'Expected centre in the seat-0 frame (user at the bottom, y up) = (x, 32000 - y) of the recorded RoyaleAPI x, y, for both sides.',
'Troops, spells and odd-footprint buildings: tile centre. Team (seat 0) tile (x//1000, 31 - y//1000), opponent (seat 1) tile',
'(17 - x//1000, y//1000), as in v1.',
'crforge rule (read from the code): a play at seat tile (c, r) is dropped at the tile centre of that seat frame',
'(env/.../Schema.java:767-789 gameX/gameY/toSeatX/toSeatY: seat 0 game x = 18000 - seat x, seat 1 game y = 32000 - seat y),',
'then core/.../battle/deploy/PlacementSearch.java:57-63 snap(): a building of even footprint snaps each GAME coordinate DOWN to',
'the 1000 line (v/1000*1000), everything else to the tile centre (+500). Footprint (line 49-55) = tileSizeOverride or',
'(collisionRadius+499)/500+1. In crforge 16.635.8 only Tesla (and Tesla_EV1) has an even footprint (2)⁏ all 15 other',
'building cards are 3. Result in the seat-0 frame: seat 0 tile (c, r) -> corner ((c+1)*1000, r*1000)⁏ seat 1 tile (c, r) ->',
'((18-c)*1000, (31-r)*1000). So a recorded corner (X, Y) in seat-0 units needs seat 0 tile (X-1, Y), seat 1 tile (18-X, 31-Y).',
'v1 used (17-X, 32-Y-1) -> landed at (X+1, Y-1): one tile off diagonally, as the report session found.',
'Every whole-coordinate play in the battle is a Tesla (5 plays)⁏ no spell or troop was recorded on whole coordinates.',
'Building centres now, expected vs crforge (seat-0 frame):']
for b in R.get('building_positions', []):
    L.append('  side %d %-7s %7.2f s expected %s  crforge %s  %s' % (b[0], b[1], b[2], b[3], b[4], b[5]))
from collections import Counter
c = Counter((p['side'], p['outcome']) for p in R['plays'])
L += ['', 'PLAYS: team %s, opponent %s (all 80 positioned plays on time, none late, dropped or not reached).' % (
    {k[1]: v for k, v in c.items() if k[0] == 0}, {k[1]: v for k, v in c.items() if k[0] == 1}),
    'Refusals: %d.' % len(R.get('refusals', [])), '',
    'TOWER HP (crforge v2 vs the real recording)  sec: opp-left crforge / real | user-left crforge / real']
real = {74: (3052, 2408), 80: (2301, 2408), 90: (1650, 2408), 120: (540, 2408), 150: (540, 2290), 180: (540, 2220), 214: (29, 2102)}
for sec, (ro, ru) in real.items():
    f = min(fr, key=lambda f: abs(f['tick'] - sec * 20)); t = tw(f)
    L.append('  %3d s: %5s / %4d | %5s / %4d' % (sec, t.get((1, 3500), 'dead'), ro, t.get((0, 3500), 'dead'), ru))
L += ['End: opponent left tower destroyed at tick 4364 = 218.2 s (overtime)⁏ crforge result at tick %d = %.2f s, team wins %s.' % (
    R['end_tick'], R['end_tick'] / 20, R['crowns']), 'Real: team 1-0 in overtime at about 216 s.',
    'Hog at 68.35 s: pulled by the 71.45 s Tesla (it turns to (6215, 20711) and hits the Tesla from 74 s), as in the real game.', '']
i = [k for k, l in enumerate(v1) if l.startswith('STATE FILES')][0]
L += v1[i:]
L.append('v2 states.json.gz: %d frames, tick 0..%d.' % (len(fr), fr[-1]['tick']))
open(O + 'report.txt', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L[20:60]))
