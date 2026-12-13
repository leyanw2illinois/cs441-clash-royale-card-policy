"""dg_: summarise dg_abtest outputs: tap minus wait, per hero, at each age (mean and 95 % normal CI over forks)."""
import json, sys
import numpy as np
KEYS = ('el0', 'enemy_units_hp', 'enemy_units', 'own_towers', 'enemy_towers', 'hero_hp', 'own_units_hp')
for fn in sys.argv[1:]:
    J = json.load(open(fn))
    F = [f for f in J['forks'] if len(f['tap']) == len(J['ages']) and len(f['wait']) == len(J['ages'])]
    print('==', J['name'], J['hero'], J['mode'], 'forks', len(F), 'of', len(J['forks']), 'phases', J['phases'])
    if not F: continue
    print('  fork - play s: %.2f  ready - play s: %.2f  refused(illegal_total) %s  abl_run_refusal %s' % (
        np.mean([f['t_fork'] - f['t_play'] for f in F]), np.mean([f['t_ready'] - f['t_play'] for f in F]),
        sorted(set(f.get('refused') for f in F)), sorted(set(f.get('abl_run_refusal') for f in F))))
    print('  el0 at fork %.2f' % np.mean([f['tap'][0]['el0'] for f in F]))
    for ai, age in enumerate(J['ages']):
        if age not in (1.5, 3.0, 5.0, 10.0, 20.0): continue
        parts = []
        for k in KEYS:
            d = np.array([f['tap'][ai][k] - f['wait'][ai][k] for f in F], float)
            se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
            parts.append('%s %+.1f+-%.1f' % (k, d.mean(), 1.96 * se))
        print('  age %4.1f ' % age + ' | '.join(parts))
