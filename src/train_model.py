"""Reproducible CLI model-training pipeline for CycleSense.

Reproduces the exact chronological training, evaluation, 5-fold expanding-window
TimeSeriesSplit cross-validation, held-out permutation importance, and artifact
serialization workflow from `notebooks/05_model_training.ipynb` using strictly
project-relative paths.

Usage:
    python -m src.train_model
    python -m src.train_model --output-dir path/to/custom_models_dir
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.prediction import (
    BikeFeatureEngineer,
    LEAKAGE_OR_EXCLUDED_COLUMNS,
    REQUIRED_INPUT_FEATURES,
    load_model,
    predict_demand,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "bikes_hourly_clean.csv"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

SPLIT_DATE = pd.Timestamp("2012-09-01 00:00:00")
RANDOM_STATE = 42
N_CV_SPLITS = 5
N_PERM_REPEATS = 10

CORE_MODELS: tuple[str, ...] = (
    "Baseline (hr x workingday)",
    "Linear Regression",
    "Random Forest (OHE)",
    "Gradient Boosting (OHE)",
)


def compute_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and R² regression metrics."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


class HourlyWorkingdayBaseline:
    """Historical mean predictor grouped by (hr, workingday) with safe fallbacks."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "HourlyWorkingdayBaseline":
        frame = X[["hr", "workingday"]].copy()
        frame["y"] = np.asarray(y, dtype=float)
        self.group_means_ = frame.groupby(["hr", "workingday"])["y"].mean().to_dict()
        self.hr_means_ = frame.groupby("hr")["y"].mean().to_dict()
        self.global_mean_ = float(frame["y"].mean())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = [
            self.group_means_.get((h, w), self.hr_means_.get(h, self.global_mean_))
            for h, w in zip(X["hr"], X["workingday"])
        ]
        return np.asarray(preds, dtype=float)


def build_preprocessor(
    include_atemp: bool = True,
    scale_numeric: bool = False,
    one_hot_all_time: bool = False,
    drop_first: bool = False,
) -> ColumnTransformer:
    """Build ColumnTransformer fitted strictly on training data."""
    cat_cols = (
        ["season", "weathersit", "weekday", "mnth", "hr"]
        if one_hot_all_time
        else ["season", "weathersit", "weekday"]
    )
    num_cols = [
        "yr",
        "holiday",
        "workingday",
        "temp",
        "hum",
        "windspeed",
        "hr_sin",
        "hr_cos",
        "mnth_sin",
        "mnth_cos",
        "weekday_sin",
        "weekday_cos",
        "is_weekend",
        "is_commute_window",
    ]
    if not one_hot_all_time:
        num_cols = ["mnth", "hr"] + num_cols
    if include_atemp:
        num_cols.append("atemp")

    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    cat_transformer = OneHotEncoder(
        handle_unknown="ignore",
        drop="first" if drop_first else None,
        sparse_output=False,
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            ("cat", cat_transformer, cat_cols),
        ],
        remainder="drop",
    )


def build_candidate_models() -> dict[str, Any]:
    """Return all candidate models matching `notebooks/05_model_training.ipynb` exactly."""
    return {
        "Baseline (hr x workingday)": HourlyWorkingdayBaseline(),
        "Linear Regression": Pipeline(
            [
                ("features", BikeFeatureEngineer(include_atemp=True)),
                (
                    "prep",
                    build_preprocessor(
                        include_atemp=True,
                        scale_numeric=True,
                        one_hot_all_time=True,
                        drop_first=True,
                    ),
                ),
                ("model", LinearRegression()),
            ]
        ),
        "Random Forest (OHE)": Pipeline(
            [
                ("features", BikeFeatureEngineer(include_atemp=True)),
                (
                    "prep",
                    build_preprocessor(
                        include_atemp=True,
                        scale_numeric=False,
                        one_hot_all_time=False,
                    ),
                ),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        min_samples_leaf=2,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Random Forest (Integer Cat)": Pipeline(
            [
                ("features", BikeFeatureEngineer(include_atemp=True)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        min_samples_leaf=2,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Random Forest (OHE, No atemp)": Pipeline(
            [
                ("features", BikeFeatureEngineer(include_atemp=False)),
                (
                    "prep",
                    build_preprocessor(
                        include_atemp=False,
                        scale_numeric=False,
                        one_hot_all_time=False,
                    ),
                ),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        min_samples_leaf=2,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting (OHE)": Pipeline(
            [
                ("features", BikeFeatureEngineer(include_atemp=True)),
                (
                    "prep",
                    build_preprocessor(
                        include_atemp=True,
                        scale_numeric=False,
                        one_hot_all_time=False,
                    ),
                ),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=250,
                        learning_rate=0.08,
                        max_depth=5,
                        min_samples_leaf=5,
                        subsample=0.85,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Gradient Boosting (Integer Cat)": Pipeline(
            [
                ("features", BikeFeatureEngineer(include_atemp=True)),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=250,
                        learning_rate=0.08,
                        max_depth=5,
                        min_samples_leaf=5,
                        subsample=0.85,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Gradient Boosting (OHE, No atemp)": Pipeline(
            [
                ("features", BikeFeatureEngineer(include_atemp=False)),
                (
                    "prep",
                    build_preprocessor(
                        include_atemp=False,
                        scale_numeric=False,
                        one_hot_all_time=False,
                    ),
                ),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=250,
                        learning_rate=0.08,
                        max_depth=5,
                        min_samples_leaf=5,
                        subsample=0.85,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def load_and_split_hourly_data(
    data_path: Path = DEFAULT_DATA_PATH,
    split_date: pd.Timestamp = SPLIT_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load cleaned hourly data, enforce chronological sort, and split with zero leakage."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Cleaned hourly dataset not found at {data_path}. "
            "Run `python -m src.preprocessing` first."
        )

    hourly = (
        pd.read_csv(data_path, parse_dates=["dteday", "timestamp"])
        .sort_values("timestamp", ascending=True)
        .reset_index(drop=True)
    )

    train_df = hourly[hourly["timestamp"] < split_date].copy()
    test_df = hourly[hourly["timestamp"] >= split_date].copy()

    X_train = train_df.loc[:, list(REQUIRED_INPUT_FEATURES)].copy()
    y_train = train_df["cnt"].astype(float).copy()
    X_test = test_df.loc[:, list(REQUIRED_INPUT_FEATURES)].copy()
    y_test = test_df["cnt"].astype(float).copy()

    assert train_df["timestamp"].max() < test_df["timestamp"].min(), "Chronological split violated!"
    assert not set(LEAKAGE_OR_EXCLUDED_COLUMNS).intersection(X_train.columns), "Leakage column in X_train!"

    return train_df, test_df, X_train, y_train, X_test, y_test


def build_feature_metadata(model_name: str) -> dict[str, Any]:
    """Construct the canonical feature_metadata.json payload."""
    return {
        "model_file": "models/bike_model.joblib",
        "model_name": model_name,
        "sklearn_version": sklearn.__version__,
        "target_variable": "cnt",
        "target_description": "Total hourly bike rentals (casual + registered)",
        "historical_training_scope": (
            "Capital Bikeshare Washington D.C. (2011-01-01 to 2012-08-31); "
            "not calibrated for 2026 demand."
        ),
        "required_input_features": list(REQUIRED_INPUT_FEATURES),
        "excluded_leakage_and_id_columns": list(LEAKAGE_OR_EXCLUDED_COLUMNS),
        "engineered_features": [
            "hr_sin",
            "hr_cos",
            "mnth_sin",
            "mnth_cos",
            "weekday_sin",
            "weekday_cos",
            "is_weekend",
            "is_commute_window",
        ],
        "one_hot_encoded_categoricals": ["season", "weathersit", "weekday"],
        "input_schema": {
            "season": {
                "type": "int",
                "allowed_range": [1, 4],
                "mapping": {"1": "Winter", "2": "Spring", "3": "Summer", "4": "Fall"},
            },
            "yr": {"type": "int", "allowed_range": [0, 1], "mapping": {"0": 2011, "1": 2012}},
            "mnth": {"type": "int", "allowed_range": [1, 12]},
            "hr": {"type": "int", "allowed_range": [0, 23]},
            "holiday": {"type": "int", "allowed_range": [0, 1]},
            "weekday": {"type": "int", "allowed_range": [0, 6], "mapping": {"0": "Sunday", "6": "Saturday"}},
            "workingday": {"type": "int", "allowed_range": [0, 1]},
            "weathersit": {"type": "int", "allowed_range": [1, 4]},
            "temp": {
                "type": "float",
                "allowed_range": [0.0, 1.0],
                "note": "Normalized ambient temperature: (temp_c + 8) / 47",
            },
            "atemp": {
                "type": "float",
                "allowed_range": [0.0, 1.0],
                "note": "Normalized feels-like temperature: (atemp_c + 16) / 66",
            },
            "hum": {
                "type": "float",
                "allowed_range": [0.0, 1.0],
                "note": "Normalized humidity: humidity_percent / 100",
            },
            "windspeed": {
                "type": "float",
                "allowed_range": [0.0, 1.0],
                "note": "Normalized windspeed: windspeed_original / 67",
            },
        },
    }


def run_training_pipeline(
    data_path: Path = DEFAULT_DATA_PATH,
    output_dir: Path = DEFAULT_MODELS_DIR,
) -> dict[str, Any]:
    """Execute full chronological training, CV, permutation importance, and model saving."""
    train_df, test_df, X_train, y_train, X_test, y_test = load_and_split_hourly_data(data_path)

    print("=== CYCLESENSE MODEL TRAINING PIPELINE ===")
    print(f"Scikit-learn version: {sklearn.__version__}")
    print(
        f"Training split: {train_df['timestamp'].min()} -> {train_df['timestamp'].max()} "
        f"| n = {len(train_df):,}"
    )
    print(
        f"Testing split:  {test_df['timestamp'].min()} -> {test_df['timestamp'].max()} "
        f"| n = {len(test_df):,}"
    )

    fitted_models: dict[str, Any] = {}
    holdout_rows: list[dict[str, Any]] = []
    for name, estimator in build_candidate_models().items():
        estimator.fit(X_train, y_train)
        fitted_models[name] = estimator
        tr_pred = estimator.predict(X_train)
        te_pred = estimator.predict(X_test)
        tr_m = compute_metrics(y_train, tr_pred)
        te_m = compute_metrics(y_test, te_pred)
        holdout_rows.append(
            {
                "Model": name,
                "Train_MAE": tr_m["MAE"],
                "Train_RMSE": tr_m["RMSE"],
                "Train_R2": tr_m["R2"],
                "Test_MAE": te_m["MAE"],
                "Test_RMSE": te_m["RMSE"],
                "Test_R2": te_m["R2"],
                "Raw_Neg_Test_Preds": int((te_pred < 0).sum()),
            }
        )

    holdout_df = pd.DataFrame(holdout_rows).sort_values("Test_RMSE").reset_index(drop=True)
    print("\n=== CHRONOLOGICAL HOLDOUT COMPARISON (Sep–Dec 2012) ===")
    print(holdout_df.round(4).to_string(index=False))

    best_model_name = str(holdout_df.iloc[0]["Model"])
    best_pipeline = fitted_models[best_model_name]
    y_pred_clipped = np.clip(best_pipeline.predict(X_test), 0.0, None)
    best_metrics_clipped = compute_metrics(y_test, y_pred_clipped)

    # 5-fold expanding-window TimeSeriesSplit CV on training set
    tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS)
    fold_windows = []
    for fold_num, (tr_idx, val_idx) in enumerate(tscv.split(X_train), start=1):
        fold_windows.append(
            {
                "fold": fold_num,
                "train_n": int(len(tr_idx)),
                "train_start": str(train_df.iloc[tr_idx]["timestamp"].min()),
                "train_end": str(train_df.iloc[tr_idx]["timestamp"].max()),
                "val_n": int(len(val_idx)),
                "val_start": str(train_df.iloc[val_idx]["timestamp"].min()),
                "val_end": str(train_df.iloc[val_idx]["timestamp"].max()),
            }
        )

    cv_results: dict[str, Any] = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories")
        for name in CORE_MODELS:
            fold_maes, fold_rmses, fold_r2s = [], [], []
            for tr_idx, val_idx in tscv.split(X_train):
                est = build_candidate_models()[name]
                est.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
                val_pred = est.predict(X_train.iloc[val_idx])
                m = compute_metrics(y_train.iloc[val_idx], val_pred)
                fold_maes.append(m["MAE"])
                fold_rmses.append(m["RMSE"])
                fold_r2s.append(m["R2"])
            cv_results[name] = {
                "fold_mae": [round(x, 4) for x in fold_maes],
                "fold_rmse": [round(x, 4) for x in fold_rmses],
                "fold_r2": [round(x, 4) for x in fold_r2s],
                "mean_mae": float(np.mean(fold_maes)),
                "std_mae": float(np.std(fold_maes)),
                "mean_rmse": float(np.mean(fold_rmses)),
                "std_rmse": float(np.std(fold_rmses)),
                "mean_r2": float(np.mean(fold_r2s)),
                "std_r2": float(np.std(fold_r2s)),
            }

    print("\n=== 5-FOLD TIMESERIESSPLIT CV SUMMARY ===")
    for name in CORE_MODELS:
        res = cv_results[name]
        print(
            f"  {name:28s} | MAE={res['mean_mae']:.2f} +/- {res['std_mae']:.2f} "
            f"| RMSE={res['mean_rmse']:.2f} +/- {res['std_rmse']:.2f} "
            f"| R2={res['mean_r2']:.3f} +/- {res['std_r2']:.3f}"
        )

    # Held-out permutation importance (10 repeats)
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=N_PERM_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_df = (
        pd.DataFrame(
            {
                "feature": list(REQUIRED_INPUT_FEATURES),
                "rmse_increase_mean": perm.importances_mean,
                "rmse_increase_std": perm.importances_std,
            }
        )
        .sort_values("rmse_increase_mean", ascending=False)
        .reset_index(drop=True)
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "bike_model.joblib"
    metrics_path = output_dir / "model_metrics.json"
    metadata_path = output_dir / "feature_metadata.json"

    joblib.dump(best_pipeline, model_path)

    metrics_payload: dict[str, Any] = {
        "selected_model": best_model_name,
        "split_strategy": "chronological_holdout",
        "split_timestamp": str(SPLIT_DATE),
        "train_period": {
            "start": str(train_df["timestamp"].min()),
            "end": str(train_df["timestamp"].max()),
            "n_rows": int(len(train_df)),
        },
        "test_period": {
            "start": str(test_df["timestamp"].min()),
            "end": str(test_df["timestamp"].max()),
            "n_rows": int(len(test_df)),
        },
        "holdout_comparison": holdout_df.to_dict(orient="records"),
        "best_model_clipped_test_metrics": best_metrics_clipped,
        "time_series_cv": {
            "n_splits": N_CV_SPLITS,
            "folds": fold_windows,
            "model_results": cv_results,
        },
        "test_permutation_importance_rmse": perm_df.to_dict(orient="records"),
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    metadata_payload = build_feature_metadata(best_model_name)
    metadata_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    # Reload verification via src.prediction
    reloaded = load_model(model_path)
    smoke = predict_demand(X_test.head(5), model=reloaded)
    assert (smoke["predicted_cnt"] >= 0).all(), "Negative prediction detected on smoke test!"

    print(f"\nSelected Best Model: {best_model_name}")
    print(f"Saved model:    {model_path} ({model_path.stat().st_size:,} bytes)")
    print(f"Saved metrics:  {metrics_path}")
    print(f"Saved metadata: {metadata_path}")
    return metrics_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproducible CycleSense model training script.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to bikes_hourly_clean.csv (defaults to data/processed/bikes_hourly_clean.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory to save bike_model.joblib, model_metrics.json, and feature_metadata.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_training_pipeline(data_path=args.data_path, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
