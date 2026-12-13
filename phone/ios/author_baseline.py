"""Strict offline author evaluator rules; no device imports or live gates."""
import numpy as np


def author_execution_action(raw_action, cards, last_elixir, idx2card, card2elixir):
    """eval.py: empty/cost checks, then unconditional full-elixir delay=0.

    Does not implement env.step or claim that rejected live actions were sent.
    """
    action = np.asarray(raw_action, dtype=np.int32).copy()
    card = idx2card[str(cards[action[0]])]
    if action[0] and card == 'empty':
        action[0] = 0
    if action[0] and card2elixir[card] > last_elixir:
        action[0] = 0
    if last_elixir == 10:
        action[-1] = 0
    return action
