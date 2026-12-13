"""Auditable execution rules, separate from the unchanged learned policy."""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any


def author_full_elixir_release(candidate: dict, elixir: Any, *, enabled: bool = False,
                               live_delay_bound: int = 2, minimum_elixir: int = 10) -> tuple[dict, dict]:
  """Replicate eval.py's full-elixir rule without altering card or location.

  This only changes a delay that would otherwise be rejected. It never
  schedules a stale action, chooses another card, invents opponent events,
  bypasses scene/hand/elixir/placement/freshness gates, or modifies weights.
  Caller must apply every normal gate to the resulting current-frame action.
  """
  if type(minimum_elixir) is not int or minimum_elixir not in (9, 10):
    raise ValueError("release threshold must be 9 or 10")
  result = copy.deepcopy(candidate)
  proof = {"rule": "author_eval_full_elixir_release/v1", "enabled": enabled is True,
           "applied": False, "predicted_delay": candidate.get("delay"),
           "effective_delay": candidate.get("delay"), "recognized_elixir": elixir,
           "minimum_elixir": minimum_elixir,
           "variant": "author_full" if minimum_elixir == 10 else "user_opt_in_force9"}
  delay = candidate.get("delay")
  numeric_elixir = (float(elixir) if isinstance(elixir, (int, float))
                    and not isinstance(elixir, bool) else float("nan"))
  if (enabled is True and math.isfinite(numeric_elixir)
      and numeric_elixir == int(numeric_elixir) and minimum_elixir <= numeric_elixir <= 10
      and isinstance(delay, int) and not isinstance(delay, bool)
      and isinstance(live_delay_bound, int) and not isinstance(live_delay_bound, bool)
      and 0 <= live_delay_bound < delay <= 20):
    result["delay"] = 0
    proof.update(applied=True, effective_delay=0)
    result["execution_rule"] = copy.deepcopy(proof)
    confidence = result.get("confidence")
    if isinstance(confidence, dict) and "delay" in confidence:
      # Confidence belongs to the original model argmax, not forced delay=0.
      proof["predicted_delay_confidence"] = confidence.pop("delay")
      result["execution_rule"] = copy.deepcopy(proof)
  return result, proof


POSITION_DECODES = ("argmax", "window1_legal", "card_prior_legal")
# Top-ladder Hog 2.6 placements (430 RoyaleAPI battles, exact positions, both lanes);
# built by ios/server_training/make_live_prior.py.
DEFAULT_PLACEMENT_PRIOR = Path(__file__).with_name("placement_prior_royale_hog26_v1.json")
DEFAULT_PLACEMENT_PRIOR_BETA = 2.0


def load_placement_prior(path: str | Path | None = None) -> dict:
  """Card name -> (32, 18) placement probabilities (rows y, columns x, KataCR cells) for card_prior_legal."""
  import json
  import numpy as np
  data = json.loads(Path(path if path is not None else DEFAULT_PLACEMENT_PRIOR).read_text())
  cards = data.get("cards") if isinstance(data, dict) else None
  if not isinstance(cards, dict) or not cards:
    raise ValueError("placement prior has no cards")
  prior = {}
  for card, table in cards.items():
    q = np.asarray(table, dtype=np.float64)
    if q.shape != (32, 18) or not np.isfinite(q).all() or (q <= 0).any():
      raise ValueError(f"placement prior for {card!r} must be a positive finite 32x18 table")
    prior[str(card)] = q / q.sum()
  return prior


def _prior_card_name(card: Any) -> str | None:
  if not isinstance(card, str):
    return None
  for suffix in ("-evolution", "-ev1", "-ev2", "-hero"):
    if card.endswith(suffix):
      return card[: -len(suffix)]
  return card


def policy_position_decode(candidate: dict, mode: str = "argmax", *, own_half_only: bool = True,
                           min_own_y: int = 17, card: str | None = None, placement_prior: dict | None = None,
                           prior_beta: float = DEFAULT_PLACEMENT_PRIOR_BETA) -> tuple[dict, dict]:
  """Re-decode the placement cell from the policy's own x / y probabilities.

  ``argmax`` keeps the upstream cell (no change).  ``window1_legal`` picks, per
  axis, the cell whose 3-cell window (c-1, c, c+1) holds the most probability:
  the policy's x and y heads are independent, so this is the Bayes choice for
  landing within one tile of where a player would place the card.  When the
  card may only go on our half (``own_half_only``), only rows
  ``y >= min_own_y`` are eligible centres (window sums still use every row, so
  probability the model puts in the river supports the nearest legal row) and
  the cell is never one the own-half gate rejects.  Never changes the card,
  delay or any gate; weights are untouched.
  Offline at live cadence (stride 3; 2026-11-08, see
  ios/server_training/NIGHT_RESEARCH_20261108.md), card right + within one
  tile + not rejected: user games the model never saw 6.6% -> 9.3%;
  held-out top-player games 8.1% -> 8.4% (defence 8.4% -> 9.5%).

  ``card_prior_legal`` makes the cell depend on the card being played (the
  heads are card-blind): argmax over legal cells of
  p_y(y) * p_x(x) * prior(y, x | card) ** prior_beta, the prior being where
  top-ladder Hog 2.6 players put that card (``load_placement_prior``).  A card
  missing from the prior, or no probability on any legal cell, falls back to
  ``window1_legal``.  Offline (2026-11-09, held-out top-player games, stride 3,
  ios/server_training/poe_cv_study.py), right card + within one tile + legal:
  ft2a_e2 8.4% argmax / 10.2% window1_legal / 12.1% card_prior_legal;
  ft5_final 8.0% / 8.4% / 10.7%; gain over window1_legal +1.1 to +2.0 points
  under episode-level cross-validation of the prior/beta choice.
  """
  if mode not in POSITION_DECODES:
    raise ValueError(f"unknown position decode: {mode!r}")
  result = copy.deepcopy(candidate)
  proof = {"rule": "policy_position_decode/v1", "mode": mode, "own_half_only": own_half_only is True,
           "argmax_x": candidate.get("x"), "argmax_y": candidate.get("y"),
           "x": candidate.get("x"), "y": candidate.get("y"), "changed": False}
  if mode == "argmax":
    return result, proof
  import numpy as np
  stats = candidate.get("spatial_statistics")
  if not isinstance(stats, dict):
    raise ValueError("candidate has no spatial_statistics")
  px = np.asarray(stats.get("x_probabilities"), dtype=np.float64)
  py = np.asarray(stats.get("y_probabilities"), dtype=np.float64)
  if px.shape != (18,) or py.shape != (32,) or not (np.isfinite(px).all() and np.isfinite(py).all()):
    raise ValueError("candidate x / y probabilities are malformed")
  if own_half_only is True and (type(min_own_y) is not int or not 0 < min_own_y < 32):
    raise ValueError("min_own_y must be an int in (0, 32)")
  if mode == "card_prior_legal":
    if not isinstance(placement_prior, dict) or not placement_prior:
      raise ValueError("card_prior_legal needs a placement prior (load_placement_prior)")
    if (not isinstance(prior_beta, (int, float)) or isinstance(prior_beta, bool)
        or not math.isfinite(prior_beta) or not 0 < prior_beta <= 5):
      raise ValueError("prior_beta must be in (0, 5]")
    name = _prior_card_name(card)
    proof.update(card=name, prior_beta=float(prior_beta))
    table = placement_prior.get(name) if name is not None else None
    if table is None:
      proof["fallback"] = "window1_legal: card not in the placement prior"
    else:
      joint = np.outer(py, px) * np.asarray(table, dtype=np.float64) ** float(prior_beta)
      if own_half_only is True:
        joint[:min_own_y] = -np.inf
      if float(joint.max()) > 0:
        y, x = (int(v) for v in np.unravel_index(int(np.argmax(joint)), joint.shape))
        result.update(x=x, y=y, safe_own_half=y >= 16)
        proof.update(x=x, y=y, changed=(x, y) != (candidate.get("x"), candidate.get("y")))
        result["position_decode"] = copy.deepcopy(proof)
        return result, proof
      proof["fallback"] = "window1_legal: no probability on any legal cell"
  window = np.ones(3)
  # Windows use every cell's probability (mass just across the river still
  # supports the nearest legal cell); only the chosen centre must be legal.
  # Ties (a near-one-hot head makes c-1, c, c+1 tie) go to the higher own probability.
  wx = np.convolve(px, window, "same") + 1e-6 * px
  wy = np.convolve(py, window, "same") + 1e-6 * py
  if own_half_only is True:
    wy[:min_own_y] = -np.inf
  x, y = int(np.argmax(wx)), int(np.argmax(wy))
  result.update(x=x, y=y, safe_own_half=y >= 16)
  proof.update(x=x, y=y, changed=(x, y) != (candidate.get("x"), candidate.get("y")))
  result["position_decode"] = copy.deepcopy(proof)
  return result, proof
