"""Reusable feature engineering and inference module for CycleSense.

Provides:
- `BikeFeatureEngineer`: Stateless, leak-free Scikit-learn transformer used inside
  the serialized training pipeline (`models/bike_model.joblib`).
- Strict input validation (`validate_input_data`) that rejects missing required
  fields or out-of-range values rather than silently imputing arbitrary defaults.
- Model loading and prediction helpers (`load_model`, `predict_demand`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "bike_model.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "feature_metadata.json"

REQUIRED_INPUT_FEATURES: tuple[str, ...] = (
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
)

LEAKAGE_OR_EXCLUDED_COLUMNS: tuple[str, ...] = (
    "instant",
    "dteday",
    "timestamp",
    "casual",
    "registered",
    "cnt",
)

# Valid domain constraints for strict inference input validation
INTEGER_DOMAIN_RULES: dict[str, tuple[int, int]] = {
    "season": (1, 4),
    "yr": (0, 1),
    "mnth": (1, 12),
    "hr": (0, 23),
    "holiday": (0, 1),
    "weekday": (0, 6),
    "workingday": (0, 1),
    "weathersit": (1, 4),
}

FLOAT_RANGE_RULES: dict[str, tuple[float, float]] = {
    "temp": (0.0, 1.0),
    "atemp": (0.0, 1.0),
    "hum": (0.0, 1.0),
    "windspeed": (0.0, 1.0),
}


class BikeFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leak-free, row-wise feature engineering transformer for CycleSense.

    Transforms the 12 core predictors into cyclical temporal encodings and
    calendar interaction indicators while optionally keeping or dropping `atemp`.
    """

    def __init__(self, include_atemp: bool = True) -> None:
        self.include_atemp = include_atemp

    def fit(self, X: pd.DataFrame, y: Any = None) -> "BikeFeatureEngineer":
        """Stateless fit step verifying expected columns are present."""
        missing = [c for c in REQUIRED_INPUT_FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required input features for BikeFeatureEngineer: {missing}")
        self.feature_names_in_ = np.array(list(REQUIRED_INPUT_FEATURES))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create cyclical time and calendar features strictly row-by-row."""
        missing = [c for c in REQUIRED_INPUT_FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required input features for transformation: {missing}")

        df = X.loc[:, list(REQUIRED_INPUT_FEATURES)].copy()

        # Cyclical encodings preserving boundary adjacency (e.g., hr 23 <-> hr 0)
        df["hr_sin"] = np.sin(2.0 * np.pi * df["hr"] / 24.0)
        df["hr_cos"] = np.cos(2.0 * np.pi * df["hr"] / 24.0)
        df["mnth_sin"] = np.sin(2.0 * np.pi * df["mnth"] / 12.0)
        df["mnth_cos"] = np.cos(2.0 * np.pi * df["mnth"] / 12.0)
        df["weekday_sin"] = np.sin(2.0 * np.pi * df["weekday"] / 7.0)
        df["weekday_cos"] = np.cos(2.0 * np.pi * df["weekday"] / 7.0)

        # Deterministic calendar indicators (zero target leakage)
        df["is_weekend"] = df["weekday"].isin([0, 6]).astype(int)
        df["is_commute_window"] = (
            (df["workingday"] == 1) & (df["hr"].isin([7, 8, 9, 16, 17, 18, 19]))
        ).astype(int)

        if not self.include_atemp:
            df = df.drop(columns=["atemp"])

        return df


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> Any:
    """Load the serialized CycleSense preprocessing-and-model pipeline."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {path}. Run model training before inference."
        )
    return joblib.load(path)


def load_feature_metadata(metadata_path: Path = DEFAULT_METADATA_PATH) -> dict[str, Any]:
    """Load saved feature schema and model metadata JSON."""
    path = Path(metadata_path)
    if not path.exists():
        raise FileNotFoundError(f"Feature metadata not found at {path}.")
    return json.loads(path.read_text(encoding="utf-8"))


def _coerce_to_dataframe(input_data: pd.DataFrame | dict[str, Any] | list[dict[str, Any]]) -> pd.DataFrame:
    """Normalize dict, list-of-dicts, or DataFrame input into a DataFrame copy."""
    if isinstance(input_data, pd.DataFrame):
        return input_data.copy()
    if isinstance(input_data, dict):
        return pd.DataFrame([input_data])
    if isinstance(input_data, list):
        if len(input_data) == 0:
            raise ValueError("Input list cannot be empty.")
        if not all(isinstance(row, dict) for row in input_data):
            raise TypeError("All elements in an input list must be dictionaries.")
        return pd.DataFrame(input_data)
    raise TypeError(
        f"Unsupported input type: {type(input_data).__name__}. "
        "Expected pandas.DataFrame, dict, or list[dict]."
    )


def validate_input_data(
    input_data: pd.DataFrame | dict[str, Any] | list[dict[str, Any]],
) -> pd.DataFrame:
    """Strictly validate incoming prediction records without silently imputing missing values.

    Raises ValueError on missing required columns, null values, non-numeric values,
    or values outside documented UCI feature bounds.
    """
    df = _coerce_to_dataframe(input_data)
    if df.empty:
        raise ValueError("Input DataFrame contains 0 rows.")

    missing_cols = [col for col in REQUIRED_INPUT_FEATURES if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required input columns: {missing_cols}")

    validated = df.loc[:, list(REQUIRED_INPUT_FEATURES)].copy()

    # Check for missing/null values before numeric conversion
    null_counts = validated.isna().sum()
    cols_with_nulls = {col: int(cnt) for col, cnt in null_counts.items() if cnt > 0}
    if cols_with_nulls:
        raise ValueError(
            f"Missing (NaN/None) values detected in required columns: {cols_with_nulls}. "
            "Missing fields are not silently filled."
        )

    # Validate numeric convertibility and domain ranges
    for col, (lo, hi) in INTEGER_DOMAIN_RULES.items():
        numeric_series = pd.to_numeric(validated[col], errors="coerce")
        if numeric_series.isna().any():
            raise ValueError(f"Column '{col}' contains non-numeric values.")
        if not np.all(np.isclose(numeric_series, np.round(numeric_series))):
            raise ValueError(f"Column '{col}' must contain integer values.")
        int_series = numeric_series.round().astype(int)
        if ((int_series < lo) | (int_series > hi)).any():
            bad_vals = sorted(int_series[(int_series < lo) | (int_series > hi)].unique().tolist())
            raise ValueError(f"Column '{col}' values {bad_vals} outside allowed range [{lo}, {hi}].")
        validated[col] = int_series

    for col, (lo, hi) in FLOAT_RANGE_RULES.items():
        numeric_series = pd.to_numeric(validated[col], errors="coerce")
        if numeric_series.isna().any():
            raise ValueError(f"Column '{col}' contains non-numeric values.")
        if ((numeric_series < lo) | (numeric_series > hi)).any():
            bad_min = float(numeric_series.min())
            bad_max = float(numeric_series.max())
            raise ValueError(
                f"Column '{col}' values [{bad_min:.4f}, {bad_max:.4f}] outside allowed normalized range [{lo}, {hi}]."
            )
        validated[col] = numeric_series.astype(float)

    return validated


def predict_demand(
    input_data: pd.DataFrame | dict[str, Any] | list[dict[str, Any]],
    model: Any | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    clip_non_negative: bool = True,
) -> pd.DataFrame:
    """Validate inputs and return hourly bike rental predictions in a clean DataFrame."""
    validated_df = validate_input_data(input_data)
    fitted_pipeline = model if model is not None else load_model(model_path)

    raw_preds = np.asarray(fitted_pipeline.predict(validated_df), dtype=float)
    final_preds = np.clip(raw_preds, 0.0, None) if clip_non_negative else raw_preds

    result = validated_df.copy()
    result["predicted_cnt"] = np.round(final_preds, 2)
    result["predicted_cnt_rounded"] = np.rint(final_preds).astype(int)
    return result


def main() -> None:
    """Run a quick inference smoke test using sample hourly scenarios."""
    samples = [
        {
            "season": 3, "yr": 1, "mnth": 9, "hr": 8, "holiday": 0,
            "weekday": 3, "workingday": 1, "weathersit": 1,
            "temp": 0.62, "atemp": 0.60, "hum": 0.55, "windspeed": 0.16,
        },
        {
            "season": 3, "yr": 1, "mnth": 9, "hr": 17, "holiday": 0,
            "weekday": 3, "workingday": 1, "weathersit": 1,
            "temp": 0.72, "atemp": 0.67, "hum": 0.45, "windspeed": 0.19,
        },
        {
            "season": 1, "yr": 1, "mnth": 1, "hr": 4, "holiday": 0,
            "weekday": 2, "workingday": 1, "weathersit": 3,
            "temp": 0.18, "atemp": 0.19, "hum": 0.88, "windspeed": 0.25,
        },
    ]
    preds = predict_demand(samples)
    print("=== CYCLESENSE SAMPLE PREDICTIONS ===")
    print(preds[["season", "yr", "mnth", "hr", "workingday", "weathersit", "temp", "predicted_cnt", "predicted_cnt_rounded"]].to_string(index=False))


if __name__ == "__main__":
    main()
