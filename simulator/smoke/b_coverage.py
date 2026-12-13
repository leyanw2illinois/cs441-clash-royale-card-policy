"""5b: per-card coverage. Seat 0 plays card X whenever its slot is open (random open tile), else waits;
seat 1 waits. Records plays accepted, refusals, not_modelled, faults. Optional --evo: X in the evolution slot."""
import sys, os, json, time; sys.path.insert(0, os.path.dirname(__file__))
from common import *
import numpy as np
from crforge_env import VectorBattle

CARDS = {
 'hog-rider':'HogRider','musketeer':'Musketeer','cannon':'Cannon','ice-golem':'IceGolemite','ice-spirit':'IceSpirits',
 'skeletons':'Skeletons','fireball':'Fireball','the-log':'Log','giant':'Giant','balloon':'Balloon','night-witch':'DarkWitch',
 'dark-prince':'DarkPrince','firecracker':'Firecracker','electro-wizard':'ElectroWizard','bats':'Bats','arrows':'Arrows',
 'zappies':'MiniSparkys','zap':'Zap','minions':'Minions','mega-knight':'MegaKnight','mortar':'Mortar','goblin-gang':'GoblinGang',
 'dart-goblin':'BlowdartGoblin','magic-archer':'EliteArcher','miner':'Miner','valkyrie':'Valkyrie','knight':'Knight',
 'archers':'Archer','baby-dragon':'BabyDragon','lumberjack':'RageBarbarian','golem':'Golem','royal-giant':'RoyalGiant',
 'pekka':'Pekka','goblin-barrel':'GoblinBarrel','princess':'Princess','tornado':'Tornado','witch':'Witch','wizard':'Wizard',
 'prince':'Prince','skeleton-army':'SkeletonArmy','inferno-tower':'InfernoTower','tesla':'Tesla','x-bow':'Xbow',
 'royal-hogs':'RoyalHogs','electro-giant':'ElectroGiant','lava-hound':'LavaHound','graveyard':'Graveyard','poison':'Poison',
 'rocket':'Rocket','lightning':'Lightning','earthquake':'Earthquake','barbarian-barrel':'BarbLog','goblins':'Goblins',
 'spear-goblins':'SpearGoblins','minion-horde':'MinionHorde','mini-pekka':'MiniPekka','bandit':'Assassin','ram-rider':'RamRider',
 'battle-ram':'BattleRam','elite-barbarians':'AngryBarbarians','royal-recruits':'RoyalRecruits'}
FILL = ['Knight', 'Archer', 'Musketeer', 'Skeletons', 'IceSpirits', 'Fireball', 'Log', 'Cannon', 'Giant']
SLOT = 576

def run_card(v, s, name, evo, seed, want=None, max_dec=900):
    want = want or (5 if evo else 3)
    deck = [name] + [c for c in FILL if c != name][:7]
    slots = [s.slot_evolution if evo else 0] + [0] * 7
    out = dict(card=name, evo=evo, accepted=0, refused=[], not_modelled=0, illegal=0, fault=None,
               slot_open_seen=False, in_hand_seen=False, max_own_entities=0, end=None)
    try:
        v.reset([seed], deck, HOG26, slots0=slots if evo else None)
    except Exception as e:
        out['end'] = 'reset_refused: ' + str(e)[:200]; return out
    cid = v.card_id(name)
    rng = np.random.default_rng(seed)
    after = None
    for d in range(max_dec):
        o = v.observations[0, 0]; m = v.masks[0, 0]
        hand = np.asarray(s.field(o, 'hand_card')).ravel()
        a0 = 0
        slots_x = [k for k in range(len(hand)) if hand[k] == cid]
        if slots_x: out['in_hand_seen'] = True
        for k in slots_x:
            seg = m[1 + k * SLOT: 1 + (k + 1) * SLOT]
            if seg.any():
                out['slot_open_seen'] = True
                if out['accepted'] < want:
                    out.setdefault('forms', []).append(int(np.asarray(s.field(o, 'hand_form')).ravel()[k]))
                    a0 = 1 + k * SLOT + int(rng.choice(np.flatnonzero(seg)))
                break
        if not slots_x and out['accepted'] < want:
            # cycle: play the cheapest open other card so X comes back to the hand
            cost = np.asarray(s.field(o, 'hand_cost')).ravel()
            for k in np.argsort(cost):
                seg = m[1 + k * SLOT: 1 + (k + 1) * SLOT]
                if seg.any():
                    a0 = -(1 + int(k) * SLOT + int(rng.choice(np.flatnonzero(seg)))); break
        cyc = a0 < 0; a0 = abs(a0)
        v.actions[0] = (a0, 0)
        v.step()
        si = v.seat_info(0, 0)
        if a0 and not cyc:
            if si['last_refusal'] == 'NONE': out['accepted'] += 1; after = d
            else: out['refused'].append(si['last_refusal'])
        elif a0 and si['last_refusal'] != 'NONE': out.setdefault('cycle_refused', []).append(si['last_refusal'])
        cols = s.columns(v.observations[0, 0])
        n = int(s.field(v.observations[0, 0], 'entity_count'))
        own = int(((cols['side'][:n] == 0)).sum()) if n else 0
        out['max_own_entities'] = max(out['max_own_entities'], own)
        if si['fault'] != 'none':
            out['fault'] = (si['fault'], si['fault_message'][:300]); out['end'] = 'fault'; break
        if v.dones[0]: out['end'] = 'done'; break
        if out['accepted'] >= want and after is not None and d - after > 40: out['end'] = 'enough'; break
    i = v.info(0); out['not_modelled'] = i['not_modelled']; out['illegal'] = i['illegal_0']
    if out['end'] is None: out['end'] = 'max_dec'
    return out

if __name__ == '__main__':
    evo = '--evo' in sys.argv
    v = VectorBattle(1, 1, install=INSTALL, tables=TABLES)
    v.set_autoreset(False)
    s = v.schema
    res = []
    for key, name in CARDS.items():
        t = time.time()
        r = run_card(v, s, name, evo, seed=7)
        r['key'] = key; r['wall'] = round(time.time() - t, 2)
        res.append(r)
        print(json.dumps(r), flush=True)
    v.close()
    json.dump(res, open(os.path.join(SIM, 'smoke', 'b_coverage_evo.json' if evo else 'b_coverage.json'), 'w'), indent=1)
