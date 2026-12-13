import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ios'))
import friendly_battle_live as friendly

class FriendlyTests(unittest.TestCase):
  def test_exact_opponent_and_confidence(self):
    self.assertTrue(friendly.identity_matches([{'text':'ZRqquq','confidence':.9}]))
    for text,conf in [('Trainer Zrqquq',.99),('Zrqquqx',.99),('BBD',1),('Zrqquq',.69),('Zrqquq',float('nan'))]:
      self.assertFalse(friendly.identity_matches([{'text':text,'confidence':conf}]))

  def test_friendly_challenge_must_be_real_fresh_bound_and_specific(self):
    with tempfile.TemporaryDirectory() as directory:
      proof=Path(directory)/'proof';proof.write_text('reviewed friendly challenge')
      value={'schema':'katacr.friendly_challenge/v1','opponent':'Zrqquq','mode':'1v1',
        'operation':'friendly_challenge_sent','sent_monotonic':time.monotonic(),
        'evidence_sha256':{str(proof):friendly.live._sha256_file(proof)}}
      friendly.check_challenge(value)
      for field,new in [('schema','katacr.training_camp_modal_tap/v1'),('opponent','other'),('mode','ranked'),
                        ('evidence_sha256',{}),('sent_monotonic',time.monotonic()-121)]:
        with self.subTest(field=field):
          with self.assertRaises(ValueError):friendly.check_challenge(dict(value,**{field:new}))
      proof.write_text('changed')
      with self.assertRaises(ValueError):friendly.check_challenge(value)

  def test_no_navigation_or_challenge_sending_api(self):
    import ast
    tree=ast.parse(Path(friendly.__file__).read_text())
    attrs={n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute) and isinstance(n.ctx,ast.Load)}
    self.assertFalse(attrs & {'tap_points','tap','drag','launch','activate','reach_modal','enter_match'})

if __name__=='__main__':unittest.main()
