import json
from pathlib import Path
import tempfile
import unittest
from ios.export_action_ledger import export


class ActionLedgerTests(unittest.TestCase):
    def test_uses_author_xy_order_not_yx_feature_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            action = run/'action_001'
            action.mkdir()
            (action/'result.json').write_text(json.dumps({'action':[4,16,17,0], 'placement_confirmed':True}))
            row = export(run)['actions'][0]
            self.assertEqual(row['arena_grid_xy'], [16,17])
            self.assertEqual(row['model_action_slot_x_y_delay'], [4,16,17,0])
