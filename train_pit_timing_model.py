from __future__ import annotations

import json
import math
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import PROCESSED_DIR


MODEL_DIR = PROCESSED_DIR / "models"
MODEL_PATH = MODEL_DIR / "pit_timing_model.joblib"
METRICS_PATH = MODEL_DIR / "pit_timing_metrics.json"
FEATURE_SPEC_PATH = MODEL_DIR / "pit_timing_feature_spec.json"

INPUT_FEATURES = [
    "year",
    "round",
    "LapNumber",
    "TyreLife",
    "Stint",
    "Compound",
    "TrackStatus",
    "Position",
    "lap_time_rolling3",
    "lap_time_delta",
    "Driver",
    "Team",
    "event_name",
]
OUTPUT_FEATURE = "target_pit_next_3_laps"

NUMERIC_FEATURES = [
    "year",
    "round",
    "LapNumber",
    "TyreLife",
    "Stint",
    "TrackStatus",
    "Position",
    "lap_time_rolling3",
    "lap_time_delta",
]
CATEGORICAL_FEATURES = ["Compound", "Driver", "Team", "event_name"]


def _load_split_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_path = PROCESSED_DIR / "train_2023_2024.csv"
    test_path = PROCESSED_DIR / "test_2025.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Missing split data files. Run split_data.py before Week 7 training."
        )
    return pd.read_csv(train_path), pd.read_csv(test_path)


def _build_target_if_missing(df: pd.DataFrame) -> pd.DataFrame:
    if OUTPUT_FEATURE in df.columns and df[OUTPUT_FEATURE].nunique(dropna=True) > 1:
        return df

    out = df.copy()
    if "laps_to_next_pit" in out.columns:
        out[OUTPUT_FEATURE] = (
            out["laps_to_next_pit"].between(1, 3, inclusive="both").fillna(False).astype(int)
        )
        return out

    out = out.sort_values(["year", "round", "Driver", "LapNumber"]).reset_index(drop=True)
    pit_marker = out["LapNumber"].where(out.get("pit_stop_after_lap", 0) == 1)
    out["next_pit_marker_lap"] = pit_marker.groupby(
        [out["year"], out["round"], out["Driver"]]
    ).transform("bfill")
    laps_to_next_pit = out["next_pit_marker_lap"] - out["LapNumber"] + 1
    out[OUTPUT_FEATURE] = laps_to_next_pit.between(1, 3, inclusive="both").fillna(False).astype(int)
    return out.drop(columns=["next_pit_marker_lap"], errors="ignore")


def _build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    model = RandomForestClassifier(
        n_estimators=120,
        max_depth=12,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def _positive_probability(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    probabilities = pipe.predict_proba(X)
    classes = pipe.named_steps["model"].classes_.tolist()
    return probabilities[:, classes.index(1)] if 1 in classes else np.zeros(len(X))


def _metrics(y_true: pd.Series, pred_labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    has_two_classes = len(np.unique(y_true)) > 1
    return {
        "accuracy": float(accuracy_score(y_true, pred_labels)),
        "precision": float(precision_score(y_true, pred_labels, zero_division=0)),
        "recall": float(recall_score(y_true, pred_labels, zero_division=0)),
        "f1": float(f1_score(y_true, pred_labels, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)) if has_two_classes else float("nan"),
    }


def _grouped_metrics(
    test_df: pd.DataFrame,
    y_true: pd.Series,
    pred_labels: np.ndarray,
    probabilities: np.ndarray,
    group_col: str,
) -> list[dict[str, Any]]:
    scored = test_df[[group_col]].copy()
    scored["actual"] = y_true.to_numpy()
    scored["predicted"] = pred_labels
    scored["probability"] = probabilities
    rows: list[dict[str, Any]] = []
    for group_value, group in scored.groupby(group_col, dropna=False):
        if len(group) < 20 or group["actual"].nunique() < 2:
            continue
        row = _metrics(group["actual"], group["predicted"].to_numpy(), group["probability"].to_numpy())
        row.update({"group": None if pd.isna(group_value) else group_value, "rows": int(len(group))})
        rows.append(row)
    return sorted(rows, key=lambda item: item["f1"])


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return None if math.isnan(value) or math.isinf(value) else value
    return value


def run_pit_timing_training() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_df, test_df = _load_split_data()
    train_df = _build_target_if_missing(train_df).dropna(subset=[OUTPUT_FEATURE]).copy()
    test_df = _build_target_if_missing(test_df).dropna(subset=[OUTPUT_FEATURE]).copy()

    missing_inputs = [c for c in INPUT_FEATURES if c not in train_df.columns]
    if missing_inputs:
        raise ValueError(f"Missing input features in training data: {missing_inputs}")

    X_train = train_df[INPUT_FEATURES]
    y_train = train_df[OUTPUT_FEATURE].astype(int)
    X_test = test_df[INPUT_FEATURES]
    y_test = test_df[OUTPUT_FEATURE].astype(int)

    unique_train_classes = sorted(y_train.unique().tolist())
    if len(unique_train_classes) < 2:
        raise ValueError(
            "Pit timing training requires both classes (0 and 1) in train data. "
            f"Found classes={unique_train_classes}, counts={y_train.value_counts().to_dict()}."
        )

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_labels = baseline.predict(X_test)
    baseline_probs = np.full(len(X_test), float(y_train.mean()))
    baseline_metrics = _metrics(y_test, baseline_labels, baseline_probs)

    pipe = _build_pipeline()
    pipe.fit(X_train, y_train)
    pred_labels = pipe.predict(X_test)
    pred_probs = _positive_probability(pipe, X_test)

    results: dict[str, Any] = _metrics(y_test, pred_labels, pred_probs)
    results.update(
        {
            "model": "random_forest_classifier_basic",
            "baseline_most_frequent": baseline_metrics,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "positive_rate_train": float(y_train.mean()),
            "positive_rate_test": float(y_test.mean()),
            "train_classes": unique_train_classes,
            "evaluation_by_race": _grouped_metrics(
                test_df, y_test, pred_labels, pred_probs, "event_name"
            ),
            "evaluation_by_driver": _grouped_metrics(
                test_df, y_test, pred_labels, pred_probs, "Driver"
            ),
            "evaluation_by_circuit_round": _grouped_metrics(
                test_df, y_test, pred_labels, pred_probs, "round"
            ),
        }
    )

    joblib.dump(pipe, MODEL_PATH)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(_json_safe(results), f, indent=2)

    feature_spec = {
        "task": "Pit Timing Binary Classification",
        "input_features": INPUT_FEATURES,
        "output_feature": OUTPUT_FEATURE,
        "output_definition": "1 if the driver has an observed pit stop within the next 3 laps, else 0",
        "train_years": [2023, 2024],
        "test_years": [2025],
        "model": "RandomForestClassifier starter model",
        "baseline": "DummyClassifier most_frequent",
    }
    with FEATURE_SPEC_PATH.open("w", encoding="utf-8") as f:
        json.dump(feature_spec, f, indent=2)

    print("Week 7 pit timing model training complete.")
    print(f"Metrics: {_json_safe(results)}")
    print(f"Model saved: {MODEL_PATH}")


if __name__ == "__main__":
    run_pit_timing_training()
