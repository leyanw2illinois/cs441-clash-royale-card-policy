import unittest
from ios.export_partial_card_labels import expand_panel


class PartialCardLabelsTests(unittest.TestCase):
  def test_unknown_not_filled_from_later_hand(self):
    panel={'first_five_frames':{'hand':['cannon',None,'the-log','fireball'],
      'next':'musketeer','elixir':[7,7,7,7,7]},
      'last_frame':{'hand':['cannon','musketeer','the-log','fireball'],'next':None,'elixir':3}}
    rows=expand_panel(panel)
    self.assertEqual(len(rows),6)
    self.assertTrue(all(r[0][1]is None for r in rows[:5]))
    self.assertIsNone(rows[-1][1])


if __name__=='__main__':unittest.main()
