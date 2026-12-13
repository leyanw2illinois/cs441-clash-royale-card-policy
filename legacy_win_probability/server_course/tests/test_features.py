import unittest

from src.features import make_samples, normalize_card, perspective_features, reconcile_team_probabilities


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.battle = {
            "battle_tag": "ABC",
            "source_file": "fixture.json",
            "winner": "team",
            "team_deck": ["hog-rider", "archers-ev1"],
            "opponent_deck": ["valkyrie-hero", "cannon"],
            "events": [
                {"side": "team", "card": "hog-rider", "t_sec": 10, "x": 17000, "row": 5},
                {"side": "opponent", "card": "valkyrie", "t_sec": 20, "x": 1000, "row": 28},
                {"side": "team", "card": "archers", "t_sec": 75, "x": 9000, "row": 2},
            ],
        }

    def test_normalize_card(self):
        self.assertEqual(normalize_card("archers-ev1"), "archers")
        self.assertEqual(normalize_card("valkyrie-hero"), "valkyrie")

    def test_cutoff_prevents_future_event_leakage(self):
        features = perspective_features(self.battle, "team", cutoff_sec=60)
        self.assertEqual(features["own_event_count"], 1)
        self.assertNotIn("own_played::archers", features)

    def test_paired_views_and_reconciliation(self):
        samples = make_samples([self.battle], cutoff_sec=60)
        self.assertEqual([sample["label"] for sample in samples], [1, 0])
        rows = reconcile_team_probabilities(samples, [0.8, 0.3])
        self.assertAlmostEqual(rows[0]["team_win_probability"], 0.75)
        self.assertEqual(rows[0]["team_won"], 1)


if __name__ == "__main__":
    unittest.main()

