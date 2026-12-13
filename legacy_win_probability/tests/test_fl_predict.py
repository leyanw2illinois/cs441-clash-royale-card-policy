import unittest
from pathlib import Path

from src.features import load_battles

try:
    from src.fl.predict import predict_curve, _load

    _load()
    FL_ERROR = None
except Exception as error:  # LightGBM missing or its OpenMP runtime not found
    FL_ERROR = f"{type(error).__name__}: {error}"


ROOT = Path(__file__).resolve().parents[1]
GRID = [float(t) for t in range(0, 241, 15)]


def swap_sides(battle):
    swap = {"team": "opponent", "opponent": "team"}
    return dict(
        battle,
        team_deck=battle.get("opponent_deck"),
        opponent_deck=battle.get("team_deck"),
        events=[dict(event, side=swap.get(event.get("side"), event.get("side"))) for event in battle.get("events", [])],
    )


@unittest.skipIf(FL_ERROR, f"FirstLight model not loadable: {FL_ERROR}")
class PredictCurveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        battles = load_battles(ROOT)
        # one or two battles from every bundled file keeps the test fast
        by_file = {}
        for battle in battles:
            by_file.setdefault(battle["source_file"], []).append(battle)
        cls.battles = [battle for rows in by_file.values() for battle in rows[:2]]

    def test_shape_and_grid(self):
        for battle in self.battles:
            curve = predict_curve(battle)
            self.assertEqual([t for t, _ in curve], GRID)

    def test_probabilities_in_unit_interval(self):
        for battle in self.battles:
            for _, p in predict_curve(battle):
                self.assertGreaterEqual(p, 0.0)
                self.assertLessEqual(p, 1.0)

    def test_deterministic(self):
        battle = self.battles[0]
        self.assertEqual(predict_curve(battle), predict_curve(battle))

    def test_input_not_modified(self):
        battle = self.battles[0]
        before = repr(battle)
        predict_curve(battle)
        self.assertEqual(repr(battle), before)

    def test_swapped_perspectives_sum_to_one(self):
        # Reconciliation makes the model symmetric up to the 180-degree board rotation,
        # which mirrors left/right lanes; on the bundled battles the gap is below 0.04.
        for battle in self.battles:
            team = predict_curve(battle)
            opponent = predict_curve(swap_sides(battle))
            for (_, p), (_, q) in zip(team, opponent):
                self.assertAlmostEqual(p + q, 1.0, delta=0.05)

    def test_custom_grid_and_empty_battle(self):
        curve = predict_curve({"team_deck": [], "opponent_deck": [], "events": []}, grid=[0, 60])
        self.assertEqual([t for t, _ in curve], [0.0, 60.0])
        # with no information at all both perspectives are identical, so p = 0.5
        for _, p in curve:
            self.assertAlmostEqual(p, 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
