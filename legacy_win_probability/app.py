"""Streamlit proof-of-concept for the CS 441 final project."""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from src.features import load_battles, make_samples, normalize_card, reconcile_team_probabilities


ROOT = Path(__file__).parent
ARTIFACT_PATH = ROOT / "artifacts" / "model.joblib"
FL_MODEL = "FirstLight model (252K public replays)"
BASELINE_MODEL = "Baseline (129 battles)"
# Deployed FirstLight model on 789 self-collected Hog 2.6 battles (T3); see artifacts/fl/RESULTS_A.md.
FL_T3_AUC = {0: 0.653, 60: 0.699, 120: 0.724, 180: 0.791, 240: 0.820}
FL_T1_AUC_60 = 0.722


@st.cache_resource
def load_artifact() -> dict:
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError("Run `python train.py` before starting the app.")
    return joblib.load(ARTIFACT_PATH)


@st.cache_resource
def load_fl_predictor():
    """Return predict_curve, or the import error text if LightGBM is unavailable."""
    try:
        from src.fl.predict import predict_curve, _load

        _load()
        return predict_curve, None
    except Exception as error:  # e.g. missing libomp on macOS
        return None, f"{type(error).__name__}: {error}"


@st.cache_data
def bundled_battles() -> list[dict]:
    return load_battles(ROOT)


def uploaded_battles(uploaded_file) -> list[dict]:
    payload = json.load(uploaded_file)
    rows = payload if isinstance(payload, list) else [payload]
    valid = []
    for index, row in enumerate(rows):
        row = dict(row)
        row.setdefault("battle_tag", f"uploaded-{index + 1}")
        row.setdefault("source_file", "uploaded")
        if row.get("winner") not in {"team", "opponent"}:
            team = row.get("team_crowns", 0)
            opponent = row.get("opponent_crowns", 0)
            row["winner"] = "team" if team >= opponent else "opponent"
        valid.append(row)
    return valid


def predict_battle(artifact: dict, battle: dict) -> float:
    samples = make_samples([battle], artifact["cutoff_sec"])
    probabilities = artifact["model"].predict_proba(
        [sample["features"] for sample in samples]
    )[:, 1]
    rows = reconcile_team_probabilities(samples, probabilities)
    return rows[0]["team_win_probability"]


def event_frame(battle: dict, cutoff: float) -> pd.DataFrame:
    rows = []
    for event in battle.get("events", []):
        time = float(event.get("t_sec", 1e9))
        if time > cutoff:
            continue
        rows.append(
            {
                "time (s)": time,
                "side": event.get("side", "unknown"),
                "card": normalize_card(event.get("card")),
                "lane": event.get("col", "?"),
                "row": event.get("row"),
            }
        )
    return pd.DataFrame(rows).sort_values("time (s)") if rows else pd.DataFrame()


st.set_page_config(page_title="Clash Royale Early Win Probability", page_icon="🏰", layout="wide")
st.title("🏰 Clash Royale Early Win Probability")
st.caption("CS 441 proof-of-concept · predicts the winner from decks and the events seen so far")

try:
    artifact = load_artifact()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

predict_curve, fl_error = load_fl_predictor()
model_options = [FL_MODEL, BASELINE_MODEL] if predict_curve else [BASELINE_MODEL]
model_name = st.sidebar.radio("Model", model_options)
if fl_error:
    st.sidebar.warning(f"FirstLight model unavailable, using the baseline. ({fl_error})")

uploaded = st.sidebar.file_uploader("Optional: upload replay JSON", type=["json"])
try:
    battles = uploaded_battles(uploaded) if uploaded else bundled_battles()
except (ValueError, TypeError, json.JSONDecodeError) as error:
    st.error(f"Could not read replay JSON: {error}")
    st.stop()

labels = {
    f"{battle['battle_tag']} · {battle.get('team_name', 'team')} vs {battle.get('opponent_name', 'opponent')}": index
    for index, battle in enumerate(battles)
}
choice = st.sidebar.selectbox("Battle", labels)
battle = battles[labels[choice]]
cutoff = artifact["cutoff_sec"]
baseline_probability = predict_battle(artifact, battle)
curve = pd.DataFrame(predict_curve(battle), columns=["time (s)", "team win probability"]) if predict_curve else None
if model_name == FL_MODEL:
    probability = float(curve.loc[curve["time (s)"] == cutoff, "team win probability"].iloc[0])
    test_auc = FL_T1_AUC_60
else:
    probability = baseline_probability
    test_auc = artifact["metrics"]["roc_auc"]

left, middle, right = st.columns(3)
left.metric(f"Team win probability at {cutoff:.0f} s", f"{probability:.1%}")
middle.metric("Opponent win probability", f"{1 - probability:.1%}")
right.metric("Frozen-test ROC AUC (44 battles)", f"{test_auc:.3f}")
st.progress(probability, text=f"{model_name} leans toward {'team' if probability >= 0.5 else 'opponent'}")

if curve is not None:
    st.subheader("Team win probability over time (FirstLight model)")
    line = alt.Chart(curve).mark_line(point=True).encode(
        x=alt.X("time (s)", scale=alt.Scale(domain=[0, 240])),
        y=alt.Y("team win probability", scale=alt.Scale(domain=[0, 1])),
        tooltip=["time (s)", alt.Tooltip("team win probability", format=".1%")],
    )
    point = alt.Chart(
        pd.DataFrame({"time (s)": [cutoff], "team win probability": [baseline_probability], "model": [BASELINE_MODEL]})
    ).mark_point(shape="diamond", size=140, color="orange", filled=True).encode(
        x="time (s)", y="team win probability", tooltip=["model", alt.Tooltip("team win probability", format=".1%")]
    )
    half = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y")
    st.altair_chart(line + point + half, width="stretch")
    st.caption(
        "Line: FirstLight model using only events up to each time. Orange diamond: baseline at 60 s. "
        "Accuracy on 789 self-collected Hog 2.6 battles (ROC AUC, 0.5 = chance): "
        + ", ".join(f"{auc:.2f} at {t} s" for t, auc in FL_T3_AUC.items())
        + ". Versus the baseline at 60 s: +0.15 AUC on those battles (95% CI 0.11 to 0.20), "
        "but +0.09 (95% CI -0.08 to 0.25, not significant) on the 44-battle frozen test."
    )

deck_left, deck_right = st.columns(2)
with deck_left:
    st.subheader(battle.get("team_name", "Team"))
    st.write(", ".join(normalize_card(card) for card in battle.get("team_deck", [])) or "Deck unavailable")
with deck_right:
    st.subheader(battle.get("opponent_name", "Opponent"))
    st.write(", ".join(normalize_card(card) for card in battle.get("opponent_deck", [])) or "Deck unavailable")

events = event_frame(battle, artifact["cutoff_sec"])
st.subheader(f"Observed events in the first {artifact['cutoff_sec']:.0f} seconds")
if events.empty:
    st.info("No early events were found in this replay.")
else:
    st.scatter_chart(events, x="time (s)", y="row", color="side")
    st.dataframe(events, width="stretch", hide_index=True)

with st.expander("Evaluation protocol"):
    st.write(
        "FirstLight model: time-conditioned LightGBM trained only on the third-party FirstLight replay "
        "corpus (Hugging Face `VanguardX101/IL_Replay`); all reported accuracy is on self-collected battles. "
        "Details: `artifacts/fl/RESULTS_A.md`."
    )
    st.write(
        "The model is selected only on development battles with grouped cross-validation. "
        f"The frozen final test is `{artifact['final_test_file']}`. Paired player perspectives "
        "remain in the same fold, and predictions are reconciled to one probability per battle."
    )
    st.json(artifact["all_metrics"])

st.caption("Educational analysis only; this prototype does not control or automate gameplay.")
