"""Nearest-example matcher for the small "Next" card thumbnail (opt-in).

The 2024 card-art classifier has no evolved-Skeletons art; on the phone that
Next thumbnail (grey skull) is read as Musketeer about as often as Skeletons,
so the five-card margin never passes and the bot cannot play (overnight
2026-11-09).  This matcher compares the Next crop with labelled examples cut
from our own recordings (``build_next_thumbnail_set.py``) by normalised
cross-correlation, and is only ever asked to choose among the cards the
verified deck cycle allows (``VerifiedDeckCycle.deduce_next``).

No model, no network.  Exemplars: ``ios/next_thumbnail_exemplars_v1.npz``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

IOS = Path(__file__).resolve().parent
DEFAULT_EXEMPLARS = IOS / "next_thumbnail_exemplars_v1.npz"
FEATURE_SIZE = (20, 24)  # width, height after resize
TOP_K = 3


def feature(crop_rgb) -> "np.ndarray":
  """Zero-mean, unit-norm RGB vector of the resized crop."""
  import cv2
  import numpy as np
  image = np.asarray(crop_rgb)
  if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 4:
    raise ValueError(f"Next crop must be an RGB image, got shape {image.shape}")
  small = cv2.resize(image, FEATURE_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
  small -= small.mean()
  norm = float(np.linalg.norm(small))
  if not np.isfinite(norm) or norm < 1e-6:
    raise ValueError("Next crop has no contrast")
  return small / norm


class NextThumbnailMatcher:
  def __init__(self, features, labels: Sequence[str]):
    import numpy as np
    self.features = np.asarray(features, dtype=np.float32)
    self.labels = np.asarray(list(labels))
    if self.features.ndim != 2 or len(self.features) != len(self.labels) or not len(self.labels):
      raise ValueError("exemplar features and labels do not match")
    self.cards = tuple(sorted(set(self.labels.tolist())))
    self.min_gap = None

  @classmethod
  def load(cls, path: Path = DEFAULT_EXEMPLARS) -> "NextThumbnailMatcher":
    import numpy as np
    data = np.load(path, allow_pickle=False)
    matcher = cls(data["features"], [str(x) for x in data["labels"]])
    # gap chosen by evaluate_next_thumbnail.py (leave-one-game-out)
    matcher.min_gap = float(data["min_gap"]) if "min_gap" in data.files else None
    return matcher

  def similarities(self, crop_rgb) -> Dict[str, float]:
    """Per card: mean of the top-k correlations with that card's exemplars."""
    import numpy as np
    sims = self.features @ feature(crop_rgb)
    out = {}
    for card in self.cards:
      values = np.sort(sims[self.labels == card])[::-1][:TOP_K]
      out[card] = float(values.mean())
    return out


def choose(similarities: Optional[Dict[str, float]], candidates: Sequence[str]):
  """(best card, gap to the runner-up over ALL cards) if the overall best is a
  candidate; (None, None) otherwise or if unusable."""
  if not isinstance(similarities, dict) or len(candidates) < 2 or len(similarities) < 2:
    return None, None
  scored = []
  for card, value in similarities.items():
    if not isinstance(value, float) or value != value:
      return None, None
    scored.append((value, card))
  scored.sort(reverse=True)
  if scored[0][1] not in candidates:
    return None, None
  return scored[0][1], scored[0][0] - scored[1][0]
