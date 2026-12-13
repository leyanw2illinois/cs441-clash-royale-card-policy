import unittest
import numpy as np
from ios.author_baseline import author_execution_action


class AuthorBaselineTests(unittest.TestCase):
    def setUp(self):
        self.cards = [0, 1, 2, 3, 4]
        self.names = {'0': 'empty', '1': 'hog', '2': 'empty', '3': 'cannon', '4': 'ice'}
        self.costs = {'hog': 4, 'cannon': 3, 'ice': 1}

    def run_rule(self, action, elixir):
        return author_execution_action(action, self.cards, elixir, self.names, self.costs).tolist()

    def test_all_delays_zero_at_ten_not_nine(self):
        for delay in range(21):
            self.assertEqual(self.run_rule([1, 17, 31, delay], 10), [1, 17, 31, 0])
            self.assertEqual(self.run_rule([1, 17, 31, delay], 9), [1, 17, 31, delay])

    def test_empty_and_insufficient_elixir(self):
        self.assertEqual(self.run_rule([2, 3, 18, 2], 10), [0, 3, 18, 0])
        self.assertEqual(self.run_rule([1, 3, 18, 2], 3), [0, 3, 18, 2])

    def test_input_not_mutated_or_enemy_half_clamped(self):
        raw = np.array([1, 17, 0, 1])
        result = author_execution_action(raw, self.cards, 10, self.names, self.costs)
        self.assertEqual(raw.tolist(), [1, 17, 0, 1])
        self.assertEqual(result.tolist(), [1, 17, 0, 0])
