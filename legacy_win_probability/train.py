"""Train, select, and evaluate early-win prediction models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline

from src.features import FINAL_TEST_FILE, load_battles, make_samples, reconcile_team_probabilities


RANDOM_SEED = 441


def model_metrics(rows: list[dict]) -> dict[str, float]:
    y_true = np.asarray([row["team_won"] for row in rows])
    y_prob = np.asarray([row["team_win_probability"] for row in rows])
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def paired_bootstrap(
    baseline: list[dict], proposed: list[dict], iterations: int = 5000
) -> dict[str, float | bool]:
    """Battle-level paired bootstrap for the Brier-score improvement."""
    base = {row["battle_tag"]: row for row in baseline}
    prop = {row["battle_tag"]: row for row in proposed}
    tags = sorted(base.keys() & prop.keys())
    y = np.asarray([base[tag]["team_won"] for tag in tags])
    p_base = np.asarray([base[tag]["team_win_probability"] for tag in tags])
    p_prop = np.asarray([prop[tag]["team_win_probability"] for tag in tags])
    rng = np.random.default_rng(RANDOM_SEED)
    improvements = []
    for _ in range(iterations):
        idx = rng.integers(0, len(tags), len(tags))
        base_loss = np.mean((p_base[idx] - y[idx]) ** 2)
        prop_loss = np.mean((p_prop[idx] - y[idx]) ** 2)
        improvements.append(base_loss - prop_loss)
    low, high = np.quantile(improvements, [0.025, 0.975])
    return {
        "metric": "baseline_brier_minus_proposed_brier",
        "mean_improvement": float(np.mean(improvements)),
        "ci_95_low": float(low),
        "ci_95_high": float(high),
        "significant_at_0.05": bool(low > 0 or high < 0),
        "bootstrap_iterations": iterations,
    }


def build_models() -> dict[str, tuple[Pipeline, dict[str, list]]]:
    return {
        "majority_baseline": (
            Pipeline(
                [
                    ("vectorizer", DictVectorizer()),
                    ("classifier", DummyClassifier(strategy="prior")),
                ]
            ),
            {},
        ),
        "logistic_regression": (
            Pipeline(
                [
                    ("vectorizer", DictVectorizer()),
                    (
                        "classifier",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=3000,
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            ),
            {"classifier__C": [0.05, 0.2, 1.0, 5.0]},
        ),
        "random_forest": (
            Pipeline(
                [
                    ("vectorizer", DictVectorizer(sparse=False)),
                    (
                        "classifier",
                        RandomForestClassifier(
                            class_weight="balanced_subsample",
                            n_estimators=300,
                            n_jobs=1,
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            ),
            {
                "classifier__max_depth": [4, 8, None],
                "classifier__min_samples_leaf": [2, 5, 10],
                "classifier__max_features": ["sqrt", 0.5],
            },
        ),
    }


def save_plot(metrics: dict[str, dict[str, float]], path: Path) -> None:
    names = list(metrics)
    x = np.arange(len(names))
    width = 0.24
    fig, ax = plt.subplots(figsize=(9, 5))
    for offset, metric in enumerate(("accuracy", "balanced_accuracy", "roc_auc")):
        values = [metrics[name][metric] for name in names]
        ax.bar(x + (offset - 1) * width, values, width, label=metric.replace("_", " "))
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score on frozen final-test battles")
    ax.set_xticks(x, [name.replace("_", "\n") for name in names])
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "artifacts")
    parser.add_argument("--cutoff-sec", type=float, default=60.0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    battles = load_battles(args.data_dir)
    development = [battle for battle in battles if battle["source_file"] != FINAL_TEST_FILE]
    final_test = [battle for battle in battles if battle["source_file"] == FINAL_TEST_FILE]
    if not development or not final_test:
        raise RuntimeError("Both development and frozen final-test data are required")

    dev_samples = make_samples(development, args.cutoff_sec)
    test_samples = make_samples(final_test, args.cutoff_sec)
    x_dev = [sample["features"] for sample in dev_samples]
    y_dev = np.asarray([sample["label"] for sample in dev_samples])
    groups = np.asarray([sample["battle_tag"] for sample in dev_samples])
    x_test = [sample["features"] for sample in test_samples]

    cv = GroupKFold(n_splits=5)
    fitted: dict[str, Pipeline] = {}
    predictions: dict[str, list[dict]] = {}
    metrics: dict[str, dict[str, float]] = {}
    validation: dict[str, dict] = {}

    for name, (pipeline, grid) in build_models().items():
        if grid:
            search = GridSearchCV(
                pipeline,
                grid,
                scoring="neg_log_loss",
                cv=cv,
                # Keep model-selection sequential for reproducibility and for
                # restricted/cloud runtimes; the forest itself uses threads.
                n_jobs=1,
                refit=True,
            )
            search.fit(x_dev, y_dev, groups=groups)
            model = search.best_estimator_
            validation[name] = {
                "best_parameters": search.best_params_,
                "best_group_cv_neg_log_loss": float(search.best_score_),
            }
        else:
            model = pipeline.fit(x_dev, y_dev)
            validation[name] = {"best_parameters": {}, "best_group_cv_neg_log_loss": None}
        fitted[name] = model
        probability = model.predict_proba(x_test)[:, 1]
        battle_rows = reconcile_team_probabilities(test_samples, probability)
        predictions[name] = battle_rows
        metrics[name] = model_metrics(battle_rows)

    bootstrap = paired_bootstrap(
        predictions["logistic_regression"], predictions["random_forest"]
    )
    report = {
        "data": {
            "all_battles": len(battles),
            "development_battles": len(development),
            "final_test_battles": len(final_test),
            "final_test_file": FINAL_TEST_FILE,
            "cutoff_seconds": args.cutoff_sec,
            "paired_perspective_augmentation": True,
        },
        "validation": validation,
        "final_test_metrics": metrics,
        "paired_bootstrap": bootstrap,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    prediction_frames = []
    for name, rows in predictions.items():
        frame = pd.DataFrame(rows)
        frame.insert(0, "model", name)
        prediction_frames.append(frame)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        args.output_dir / "test_predictions.csv", index=False
    )
    save_plot(metrics, args.output_dir / "model_comparison.png")

    proposed = fitted["random_forest"]
    vectorizer = proposed.named_steps["vectorizer"]
    classifier = proposed.named_steps["classifier"]
    importance = pd.DataFrame(
        {
            "feature": vectorizer.get_feature_names_out(),
            "importance": classifier.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    importance.to_csv(args.output_dir / "feature_importance.csv", index=False)
    top = importance.head(15).sort_values("importance")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top["feature"], top["importance"], color="#f2b632")
    ax.set_xlabel("Random-forest feature importance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.output_dir / "feature_importance.png", dpi=180)
    plt.close(fig)

    artifact = {
        "model": proposed,
        "cutoff_sec": args.cutoff_sec,
        "metrics": metrics["random_forest"],
        "all_metrics": metrics,
        "final_test_file": FINAL_TEST_FILE,
    }
    joblib.dump(artifact, args.output_dir / "model.joblib")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
