"""Opt-in hand-reader variants, re-scored offline from stored classifier outputs.

``art_veto`` is the same rule as ``solve_known_deck_assignment(...,
art_contradiction_veto=HAND_ART_CONTRADICTION_VETO)`` (live ``--hand-art-veto``):
an accepted read is refused when, in a playable slot, the art classifier gives
>= the threshold to a different deck card than the cost-forced assignment.
It can only turn accepts into rejections; it never repairs or guesses a card.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

DECK = ("cannon", "musketeer", "ice-golem", "the-log", "hog-rider", "skeletons", "ice-spirit", "fireball")
VARIANTS = ("art_veto",)


def art_contradiction(frame: Dict, deck: Sequence[str] = DECK) -> float:
  cards = frame.get("cards") or frame.get("best_cards")
  worst = 0.0
  for i in range(1, 5):
    for j, card in enumerate(deck):
      if card != cards[i]:
        worst = max(worst, float(frame["deck_probs"][i][j]))
  return worst


def apply_variant(name: str, frames: List[Dict], *, deck: Sequence[str] = DECK, threshold: float = None) -> List[Dict]:
  if name != "art_veto":
    raise ValueError(f"unknown hand variant {name!r}; choose from {VARIANTS}")
  if threshold is None:
    import training_camp_shadow as shadow
    threshold = shadow.HAND_ART_CONTRADICTION_VETO
  out = []
  for f in frames:
    g = dict(f)
    if f.get("accepted") and art_contradiction(f, deck) >= threshold:
      g.update(accepted=False, cards=None, reason="art_contradicts_cost_assignment")
    out.append(g)
  return out
