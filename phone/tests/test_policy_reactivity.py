import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ios"))
import analyze_policy_reactivity as A  # noqa: E402


class ThreatTests(unittest.TestCase):
  def test_only_enemy_troops_on_our_side_count(self):
    units = [("hog-rider", 1, 14.5, 18.0),      # enemy troop across the river
             ("hog-rider", 1, 14.5, 10.0),      # still on its side
             ("musketeer", 0, 3.5, 22.0),       # ours
             ("queen-tower", 1, 3.5, 25.0),     # tower, never a threat
             ("fireball", 1, 4.0, 20.0)]        # spell effect
    self.assertEqual(A.threats(units), [14.5])
    self.assertEqual(A.lane(8.9), "L")
    self.assertEqual(A.lane(9.0), "R")


class AggTests(unittest.TestCase):
  def test_rates_and_lane_shares(self):
    agg = A.Agg()
    agg.tick([], 30.0, ("hog-rider", 14, 17))
    agg.tick([14.5], 30.0, ("musketeer", 15, 22), p_play=0.5, pick="musketeer")
    agg.tick([14.5], 30.0, ("skeletons", 3, 22), p_play=0.1, pick="skeletons")
    out = agg.summary()
    self.assertEqual(out["calm"]["plays_per_min"], 2.0)
    self.assertEqual(out["threat"]["plays_per_min"], 2.0)
    self.assertEqual(out["threat"]["plays_in_threatened_lane"], 0.5)
    self.assertEqual(out["threat"]["defensive_play_in_threatened_lane_own_half"], 0.5)
    self.assertEqual(out["threat"]["mean_p_play_within_8"], 0.3)
    self.assertEqual(out["threat"]["policy_musketeer_pick_share"], 0.5)


class OnsetTests(unittest.TestCase):
  def test_response_after_lane_entry(self):
    timeline = [(t * 0.5, []) for t in range(10)]                    # calm 0..4.5 s
    timeline += [(5.0, [14.0]), (5.5, [14.2]), (6.0, [14.4])]        # right lane entered at 5.0
    timeline += [(6.5 + t * 0.5, []) for t in range(8)]              # calm again
    timeline += [(11.0, [3.0])]                                      # left lane entered at 11.0
    plays = [(6.5, "musketeer", 15.0, 22.0),                         # answered after 1.5 s
             (12.0, "hog-rider", 14.0, 17.0)]                        # wrong lane for the left entry
    out = A.onset_responses(timeline, plays)
    self.assertEqual(out["onsets"], 2)
    self.assertEqual(out["answered_within_2s"], 0.5)
    self.assertEqual(out["median_response_s_if_answered_within_8s"], 1.5)

  def test_same_lane_reentry_within_quiet_window_is_not_a_new_onset(self):
    timeline = [(0.0, [14.0]), (1.0, []), (2.0, [14.0]), (6.0, [14.0])]
    self.assertEqual(A.onset_responses(timeline, [])["onsets"], 1)


if __name__ == "__main__":
  unittest.main()
