import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ios"))
from training_camp_shadow import HOG_26_DECK,solve_known_deck_assignment
from verified_deck_cycle import VerifiedDeckCycle


class HandArtSupportTests(unittest.TestCase):
  def fixture(self,wrong_fee):
    deck=list(HOG_26_DECK)
    probabilities=np.full((5,len(deck)),1e-12)
    for i,c in enumerate(("hog-rider","the-log","cannon","musketeer","fireball")):
      probabilities[i,deck.index(c)]=.99
    probabilities[0,deck.index("cannon")]=.001
    probabilities[2,deck.index("hog-rider")]=1e-9
    fees=np.zeros((4,5))
    for i,cost in enumerate((2,4 if wrong_fee else 3,4,4)):fees[i,cost]=.99
    return probabilities,fees

  def test_fee_cannot_force_card_with_vanishing_art_support_when_opted_in(self):
    cards,fees=self.fixture(True)
    old=solve_known_deck_assignment(cards,fees)
    self.assertTrue(old["accepted"])
    self.assertEqual(old["cards"][2],"hog-rider")
    guarded=solve_known_deck_assignment(cards,fees,min_hand_art_support=.01)
    self.assertFalse(guarded["accepted"])
    self.assertIsNone(guarded["cards"])
    self.assertEqual(guarded["reason"],"assigned_hand_art_support_below_threshold")

  def test_consistent_art_and_fees_preserve_exact_assignment(self):
    cards,fees=self.fixture(False)
    old=solve_known_deck_assignment(cards,fees)
    guarded=solve_known_deck_assignment(cards,fees,min_hand_art_support=.01)
    self.assertTrue(guarded["accepted"])
    self.assertEqual(guarded["cards"],old["cards"])
    self.assertEqual(guarded["score"],old["score"])

  def test_invalid_floor_rejected(self):
    cards,fees=self.fixture(False)
    for floor in (-1,1.1,float("nan"),float("inf")):
      with self.assertRaises(ValueError):solve_known_deck_assignment(cards,fees,min_hand_art_support=floor)

  def test_art_rejection_cannot_recover_next_or_invalidate_verified_cycle(self):
    cards,fees=self.fixture(False)
    seed=solve_known_deck_assignment(cards,fees)
    seed['raw_empty_probability']=[0.]*5
    cycle=VerifiedDeckCycle()
    cycle.reset('guard-test')
    self.assertTrue(cycle.observe_strict(seed,episode_id='guard-test',frame_id=1)['accepted'])
    before=cycle.snapshot()
    cards,fees=self.fixture(True)
    rejected=solve_known_deck_assignment(cards,fees,min_hand_art_support=.01)
    rejected['raw_empty_probability']=[0.]*5
    restored,proof=cycle.recover_next(rejected,episode_id='guard-test',frame_id=2)
    self.assertIsNone(restored)
    self.assertFalse(proof['accepted'])
    self.assertEqual(cycle.snapshot(),before)


if __name__=="__main__":unittest.main()
