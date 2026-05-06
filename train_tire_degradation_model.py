from __future__ import annotations

import json
import math
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import PROCESSED_DIR


MODEL_DIR = PROCESSED_DIR / "models"
MODEL_PATH = MODEL_DIR / "tire_degradation_model.joblib"
METRICS_PATH = MODEL_DIR / "tire_degradation_metrics.json"
FEATURE_SPEC_PATH = MODEL_DIR / "tire_degradation_feature_spec.json"

INPUT_FEATURES = [
    "year",
    "round",
    "LapNumber",
    "TyreLife",
    "Stint",
    "Compound",
    "TrackStatus",
    "Position",
    "Sector1TimeSec",
    "Sector2TimeSec",
    "Sector3TimeSec",
    "lap_time_rolling3",
    "lap_time_delta",
    "Driver",
    "Team",
    "event_name",
]
OUTPUT_FEATURE = "target_tire_deg_next_lap_delta"

NUMERIC_FEATURES = [
    "year",
    "round",
    "LapNumber",
    "TyreLife",
    "Stint",
    "TrackStatus",
    "Position",
    "Sector1TimeSec",
    "Sector2TimeSec",
    "Sector3TimeSec",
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
    if OUTPUT_FEATURE in df.columns and df[OUTPUT_FEATURE].notna().any():
        return df

    out = df.copy()
    out = out.sort_values(["year", "round", "Driver", "Stint", "LapNumber"]).reset_index(
        drop=True
    )
    out["next_lap_time_sec"] = out.groupby(["year", "round", "Driver", "Stint"])[
        "LapTimeSec"
    ].shift(-1)
    out[OUTPUT_FEATURE] = out["next_lap_time_sec"] - out["LapTimeSec"]
    return out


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
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=14,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def _metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _grouped_metrics(
    test_df: pd.DataFrame, y_true: pd.Series, y_pred: np.ndarray, group_col: str
) -> list[dict[str, Any]]:
    scored = test_df[[group_col]].copy()
    scored["actual"] = y_true.to_numpy()
    scored["predicted"] = y_pred
    rows: list[dict[str, Any]] = []
    for group_value, group in scored.groupby(group_col, dropna=False):
        if len(group) < 20:
            continue
        row = _metrics(group["actual"], group["predicted"].to_numpy())
        row.update({"group": None if pd.isna(group_value) else group_value, "rows": int(len(group))})
        rows.append(row)
    return sorted(rows, key=lambda item: item["rmse"], reverse=True)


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


def run_tire_degradation_training() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_df, test_df = _load_split_data()
    train_df = _build_target_if_missing(train_df).dropna(subset=[OUTPUT_FEATURE]).copy()
    test_df = _build_target_if_missing(test_df).dropna(subset=[OUTPUT_FEATURE]).copy()

    missing_inputs = [c for c in INPUT_FEATURES if c not in train_df.columns]
    if missing_inputs:
        raise ValueError(f"Missing input features in training data: {missing_inputs}")

    X_train = train_df[INPUT_FEATURES]
    y_train = train_df[OUTPUT_FEATURE]
    X_test = test_df[INPUT_FEATURES]
    y_test = test_df[OUTPUT_FEATURE]

    baseline = DummyRegressor(strategy="median")
    baseline.fit(X_train, y_train)
    baseline_metrics = _metrics(y_test, baseline.predict(X_test))

    pipe = _build_pipeline()
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    results: dict[str, Any] = _metrics(y_test, preds)
    results.update(
        {
            "model": "random_forest_regressor_basic",
            "baseline_median": baseline_metrics,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "evaluation_by_race": _grouped_metrics(test_df, y_test, preds, "event_name"),
            "evaluation_by_driver": _grouped_metrics(test_df, y_test, preds, "Driver"),
            "evaluation_by_circuit_round": _grouped_metrics(test_df, y_test, preds, "round"),
        }
    )

    joblib.dump(pipe, MODEL_PATH)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(_json_safe(results), f, indent=2)

    feature_spec = {
        "task": "Tire Degradation Regression",
        "input_features": INPUT_FEATURES,
        "output_feature": OUTPUT_FEATURE,
        "output_definition": "next_lap_time_sec - current_lap_time_sec within the same stint",
        "train_years": [2023, 2024],
        "test_years": [2025],
        "model": "RandomForestRegressor starter model",
        "baseline": "DummyRegressor median",
    }
    with FEATURE_SPEC_PATH.open("w", encoding="utf-8") as f:
        json.dump(feature_spec, f, indent=2)

    print("Week 7 tire degradation model training complete.")
    print(f"Metrics: {_json_safe(results)}")
    print(f"Model saved: {MODEL_PATH}")


if __name__ == "__main__":
    run_tire_degradation_training()
