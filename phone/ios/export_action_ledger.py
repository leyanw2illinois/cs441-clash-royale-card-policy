"""Export actual WDA action evidence without relabeling attempts as successes."""
import argparse
import json
from pathlib import Path


def export(run):
    actions = []
    for path in sorted(run.glob('action_*/result.json')):
        d = json.loads(path.read_text())
        raw = d.get('action')
        actions.append({
            'action_id': path.parent.name,
            'source_capture_utc': d.get('model_source_frame', {}).get('captured_at'),
            'game_elapsed_seconds': d.get('game_time'),
            'confirmation_game_elapsed_seconds': d.get('confirmed_game_time'),
            'recognized_card': d.get('recognized_card'),
            'model_action_slot_x_y_delay': raw,
            'arena_grid_xy': [raw[1], raw[2]] if raw and len(raw) == 4 else None,
            'placement_wda_points_xy': d.get('arena_points'),
            'card_tap_wda_points_xy': d.get('card_points'),
            'taps_sent': d.get('taps_sent', 0),
            'card_consumed_confirmed': d.get('card_consumed_confirmed', False),
            'placement_confirmed': d.get('placement_confirmed', False),
            'source_frame_to_place_ms': d.get('source_frame_to_place_ms'),
            'evidence_file': str(path.resolve()),
        })
    output = {
        'schema': 'katacr.actual_action_ledger/v1',
        'timing_note': 'UTC is source screen capture, not exact deployment time. Game time is recognized elapsed seconds; measured source-to-place latency is separate.',
        'coordinate_note': 'Grid x=0..17,y=0..31; WDA coordinates are screen points, not pixels. Placement confirmation uses observed hand rotation, not exact unit landing localization.',
        'actions': actions,
        'attempts': len(actions),
        'confirmed': sum(bool(a['placement_confirmed']) for a in actions),
    }
    (run / 'actions.json').write_text(json.dumps(output, indent=2))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    result = export(args.run)
    print(json.dumps({k: result[k] for k in ('attempts', 'confirmed')}))
