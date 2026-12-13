"""Data loading and leakage-safe feature extraction.

Each battle is represented twice during training: once from each player's
perspective. Model selection groups those paired rows by battle_tag so the two
views can never be split across train and validation folds.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


DEFAULT_JSON_FILES = (
    "grand_C8PCCURPJ_part01.json",
    "ranked_top_part01.json",
    "ranked_top_part02.json",
    "royaleapi_replays_C8PCCURPJ.json",
    "royaleapi_replays_UR9QUY0YQ_hog_wins.json",
)
FINAL_TEST_FILE = "ranked_top_part02.json"


def normalize_card(card: str | None) -> str:
    """Collapse evolution/hero suffixes to reduce sparsity."""
    value = (card or "unknown").strip().lower()
    for suffix in ("-ev1", "-hero"):
        if value.endswith(suffix):
            value = value[: -len(suffix)]
    return value or "unknown"


def winner_side(battle: dict[str, Any]) -> str | None:
    winner = battle.get("winner")
    if winner in {"team", "opponent"}:
        return winner
    team = battle.get("team_crowns")
    opponent = battle.get("opponent_crowns")
    if team is None or opponent is None or team == opponent:
        return None
    return "team" if team > opponent else "opponent"


def load_battles(
    data_dir: str | Path,
    filenames: Iterable[str] = DEFAULT_JSON_FILES,
) -> list[dict[str, Any]]:
    """Load, label, and deduplicate battle JSON files."""
    root = Path(data_dir)
    seen: set[str] = set()
    battles: list[dict[str, Any]] = []
    for filename in filenames:
        path = root / filename
        if not path.exists():
            continue
        with path.open(encoding="utf-8-sig") as handle:
            payload = json.load(handle)
        if not isinstance(payload, list):
            raise ValueError(f"{filename} must contain a JSON array")
        for raw in payload:
            tag = str(raw.get("battle_tag", "")).strip()
            winner = winner_side(raw)
            if not tag or winner is None or tag in seen:
                continue
            row = dict(raw)
            row["battle_tag"] = tag
            row["winner"] = winner
            row["source_file"] = filename
            row["events"] = list(raw.get("events") or [])
            battles.append(row)
            seen.add(tag)
    return battles


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _oriented_coordinates(event: dict[str, Any], side: str) -> tuple[float, float]:
    """Orient both players from their own bottom-left corner."""
    x = _finite(event.get("x"), 9000.0) / 18000.0
    row = _finite(event.get("row"), 16.5)
    if side == "opponent":
        x = 1.0 - x
        row = 33.0 - row
    return x, (row - 1.0) / 31.0


def _event_summary(
    features: dict[str, float],
    events: list[dict[str, Any]],
    side: str,
    prefix: str,
    cutoff_sec: float,
) -> None:
    selected = [
        event
        for event in events
        if event.get("side") == side and _finite(event.get("t_sec"), 1e9) <= cutoff_sec
    ]
    features[f"{prefix}_event_count"] = float(len(selected))
    features[f"{prefix}_unique_cards"] = float(
        len({normalize_card(event.get("card")) for event in selected})
    )
    features[f"{prefix}_ability_count"] = float(
        sum(bool(event.get("is_ability")) for event in selected)
    )
    if not selected:
        features[f"{prefix}_first_play_sec"] = cutoff_sec
        features[f"{prefix}_mean_gap_sec"] = cutoff_sec
        return

    times = sorted(_finite(event.get("t_sec")) for event in selected)
    features[f"{prefix}_first_play_sec"] = times[0]
    features[f"{prefix}_last_play_sec"] = times[-1]
    features[f"{prefix}_mean_play_sec"] = sum(times) / len(times)
    gaps = [later - earlier for earlier, later in zip(times, times[1:])]
    features[f"{prefix}_mean_gap_sec"] = sum(gaps) / len(gaps) if gaps else cutoff_sec

    coords = [_oriented_coordinates(event, side) for event in selected]
    features[f"{prefix}_mean_x"] = sum(x for x, _ in coords) / len(coords)
    features[f"{prefix}_mean_depth"] = sum(y for _, y in coords) / len(coords)
    features[f"{prefix}_left_lane"] = float(sum(x < 0.42 for x, _ in coords))
    features[f"{prefix}_center_lane"] = float(sum(0.42 <= x <= 0.58 for x, _ in coords))
    features[f"{prefix}_right_lane"] = float(sum(x > 0.58 for x, _ in coords))
    features[f"{prefix}_aggressive_plays"] = float(sum(y > 0.48 for _, y in coords))

    counts = Counter(normalize_card(event.get("card")) for event in selected)
    for card, count in counts.items():
        features[f"{prefix}_played::{card}"] = float(count)
    features[f"{prefix}_first_card::{normalize_card(selected[0].get('card'))}"] = 1.0


def perspective_features(
    battle: dict[str, Any],
    perspective: str,
    cutoff_sec: float = 60.0,
) -> dict[str, float]:
    """Build deck, tempo, card-use, and spatial features for one side."""
    if perspective not in {"team", "opponent"}:
        raise ValueError("perspective must be 'team' or 'opponent'")
    other = "opponent" if perspective == "team" else "team"
    own_deck = [normalize_card(card) for card in battle.get(f"{perspective}_deck", [])]
    opp_deck = [normalize_card(card) for card in battle.get(f"{other}_deck", [])]

    features: dict[str, float] = {
        "deck_overlap": float(len(set(own_deck) & set(opp_deck))),
        "own_deck_size": float(len(own_deck)),
        "opp_deck_size": float(len(opp_deck)),
    }
    for card in own_deck:
        features[f"own_deck::{card}"] = 1.0
    for card in opp_deck:
        features[f"opp_deck::{card}"] = 1.0

    events = list(battle.get("events") or [])
    _event_summary(features, events, perspective, "own", cutoff_sec)
    _event_summary(features, events, other, "opp", cutoff_sec)
    features["event_count_diff"] = features["own_event_count"] - features["opp_event_count"]
    features["first_play_diff"] = features["own_first_play_sec"] - features["opp_first_play_sec"]
    features["aggression_diff"] = (
        features.get("own_aggressive_plays", 0.0)
        - features.get("opp_aggressive_plays", 0.0)
    )
    return features


def make_samples(
    battles: Iterable[dict[str, Any]], cutoff_sec: float = 60.0
) -> list[dict[str, Any]]:
    """Return paired perspective rows with group IDs for leakage-safe CV."""
    samples: list[dict[str, Any]] = []
    for battle in battles:
        winner = winner_side(battle)
        if winner is None:
            continue
        for perspective in ("team", "opponent"):
            samples.append(
                {
                    "battle_tag": battle["battle_tag"],
                    "source_file": battle.get("source_file", "uploaded"),
                    "perspective": perspective,
                    "features": perspective_features(battle, perspective, cutoff_sec),
                    "label": int(winner == perspective),
                }
            )
    return samples


def reconcile_team_probabilities(
    samples: list[dict[str, Any]], probabilities: Iterable[float]
) -> list[dict[str, Any]]:
    """Combine paired perspective predictions into one probability per battle."""
    grouped: dict[str, dict[str, Any]] = {}
    for sample, probability in zip(samples, probabilities):
        tag = sample["battle_tag"]
        row = grouped.setdefault(
            tag,
            {"battle_tag": tag, "source_file": sample["source_file"]},
        )
        row[f"p_{sample['perspective']}"] = float(probability)
        if sample["perspective"] == "team":
            row["team_won"] = int(sample["label"])

    output: list[dict[str, Any]] = []
    for row in grouped.values():
        if "p_team" not in row or "p_opponent" not in row:
            continue
        row["team_win_probability"] = 0.5 * (
            row["p_team"] + 1.0 - row["p_opponent"]
        )
        output.append(row)
    return sorted(output, key=lambda item: item["battle_tag"])

