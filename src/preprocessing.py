"""Data cleaning and preprocessing module for CycleSense.

Transforms the raw UCI Bike Sharing datasets (`hour.csv` and `day.csv`) into
analysis- and modeling-ready cleaned datasets while strictly preserving all
original records, original columns, and raw files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Expected raw schemas
EXPECTED_HOURLY_COLUMNS: tuple[str, ...] = (
    "instant",
    "dteday",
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
    "casual",
    "registered",
    "cnt",
)

EXPECTED_DAILY_COLUMNS: tuple[str, ...] = (
    "instant",
    "dteday",
    "season",
    "yr",
    "mnth",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "casual",
    "registered",
    "cnt",
)

# Categorical decoding mappings
SEASON_MAP: dict[int, str] = {
    1: "Winter",
    2: "Spring",
    3: "Summer",
    4: "Fall",
}

YEAR_MAP: dict[int, int] = {
    0: 2011,
    1: 2012,
}

WEEKDAY_MAP: dict[int, str] = {
    0: "Sunday",
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday",
}

WEATHER_MAP: dict[int, str] = {
    1: "Clear / Few Clouds",
    2: "Mist / Cloudy",
    3: "Light Rain / Snow",
    4: "Heavy Rain / Ice Pellets / Snow and Fog",
}

# Documented UCI weather denormalization constants
TEMP_SCALE: float = 47.0
TEMP_OFFSET: float = -8.0
ATEMP_SCALE: float = 66.0
ATEMP_OFFSET: float = -16.0
HUMIDITY_SCALE: float = 100.0
WINDSPEED_SCALE: float = 67.0


def load_raw_dataset(filepath: Path, expected_columns: tuple[str, ...]) -> pd.DataFrame:
    """Load a raw CSV dataset and validate that all expected columns exist."""
    if not filepath.exists():
        raise FileNotFoundError(f"Raw dataset not found: {filepath}")

    df = pd.read_csv(filepath)
    missing_cols = [col for col in expected_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"{filepath.name} is missing expected columns: {missing_cols}")

    return df


def load_hourly_data(raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Load the raw hourly bike-sharing dataset (`hour.csv`)."""
    return load_raw_dataset(raw_dir / "hour.csv", EXPECTED_HOURLY_COLUMNS)


def load_daily_data(raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Load the raw daily bike-sharing dataset (`day.csv`)."""
    return load_raw_dataset(raw_dir / "day.csv", EXPECTED_DAILY_COLUMNS)


def parse_dates_and_timestamps(df: pd.DataFrame, is_hourly: bool) -> pd.DataFrame:
    """Parse `dteday` as datetime, add hourly `timestamp`, and sort chronologically."""
    cleaned = df.copy()
    cleaned["dteday"] = pd.to_datetime(cleaned["dteday"], format="%Y-%m-%d", errors="raise")

    if is_hourly:
        cleaned["timestamp"] = cleaned["dteday"] + pd.to_timedelta(cleaned["hr"], unit="h")
        cleaned = cleaned.sort_values("timestamp", ascending=True).reset_index(drop=True)
    else:
        cleaned = cleaned.sort_values("dteday", ascending=True).reset_index(drop=True)

    return cleaned


def check_duplicate_timestamps(df: pd.DataFrame, time_col: str = "timestamp") -> int:
    """Return the count of duplicate timestamps in the specified datetime column."""
    if time_col not in df.columns:
        raise KeyError(f"Column '{time_col}' not found in DataFrame.")
    return int(df[time_col].duplicated().sum())


def check_missing_and_duplicates(df: pd.DataFrame) -> dict[str, int]:
    """Check total missing values and duplicate rows (full and excluding `instant`)."""
    non_index_cols = [col for col in df.columns if col != "instant"]
    return {
        "total_missing_values": int(df.isna().sum().sum()),
        "duplicate_rows_full": int(df.duplicated().sum()),
        "duplicate_rows_excl_instant": int(df.duplicated(subset=non_index_cols).sum()),
    }


def validate_rental_totals(df: pd.DataFrame) -> int:
    """Return the number of rows where `cnt != casual + registered`."""
    return int((df["cnt"] != df["casual"] + df["registered"]).sum())


def validate_calendar_and_codes(df: pd.DataFrame, is_hourly: bool) -> dict[str, int]:
    """Validate calendar consistency and categorical code domains."""
    dt = df["dteday"]
    expected_yr = dt.dt.year - 2011
    expected_mnth = dt.dt.month
    # Convert Pandas dayofweek (Mon=0..Sun=6) to UCI weekday (Sun=0..Sat=6)
    expected_weekday = (dt.dt.dayofweek + 1) % 7
    expected_workingday = ((df["weekday"].between(1, 5)) & (df["holiday"] == 0)).astype(int)

    results: dict[str, int] = {
        "yr_mismatches": int((df["yr"] != expected_yr).sum()),
        "mnth_mismatches": int((df["mnth"] != expected_mnth).sum()),
        "weekday_mismatches": int((df["weekday"] != expected_weekday).sum()),
        "workingday_mismatches": int((df["workingday"] != expected_workingday).sum()),
        "invalid_season_codes": int((~df["season"].isin(SEASON_MAP)).sum()),
        "invalid_yr_codes": int((~df["yr"].isin(YEAR_MAP)).sum()),
        "invalid_holiday_codes": int((~df["holiday"].isin([0, 1])).sum()),
        "invalid_workingday_codes": int((~df["workingday"].isin([0, 1])).sum()),
        "invalid_weathersit_codes": int((~df["weathersit"].isin(WEATHER_MAP)).sum()),
    }

    if is_hourly:
        results["invalid_hr_codes"] = int((~df["hr"].between(0, 23)).sum())

    return results


def detect_missing_hourly_intervals(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Identify missing hourly timestamps without inserting synthetic rows."""
    if "timestamp" not in df.columns:
        raise KeyError("Expected 'timestamp' column for missing interval detection.")
    full_range = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="h")
    return full_range.difference(pd.DatetimeIndex(df["timestamp"]))


def decode_categorical_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Add human-readable decoded categorical columns while keeping numeric codes."""
    decoded = df.copy()
    decoded["season_label"] = decoded["season"].map(SEASON_MAP)
    decoded["year_label"] = decoded["yr"].map(YEAR_MAP)
    decoded["weekday_name"] = decoded["weekday"].map(WEEKDAY_MAP)
    decoded["weather_label"] = decoded["weathersit"].map(WEATHER_MAP)

    for col in ("season_label", "year_label", "weekday_name", "weather_label"):
        if decoded[col].isna().any():
            raise ValueError(f"Unmapped categorical values detected in '{col}'.")

    return decoded


def add_converted_weather_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add readable weather columns from normalized UCI measurements.

    Preserves all original normalized columns (`temp`, `atemp`, `hum`, `windspeed`).
    """
    converted = df.copy()
    converted["temperature_c"] = converted["temp"] * TEMP_SCALE + TEMP_OFFSET
    converted["feels_like_c"] = converted["atemp"] * ATEMP_SCALE + ATEMP_OFFSET
    converted["humidity_percent"] = converted["hum"] * HUMIDITY_SCALE
    converted["windspeed_original_units"] = converted["windspeed"] * WINDSPEED_SCALE
    return converted


def add_data_quality_flags(df: pd.DataFrame, is_hourly: bool) -> pd.DataFrame:
    """Add non-destructive boolean data-quality flags for documented anomalies."""
    flagged = df.copy()
    flagged["flag_zero_humidity"] = flagged["hum"] == 0.0
    flagged["flag_zero_windspeed"] = flagged["windspeed"] == 0.0
    flagged["flag_rare_weather"] = flagged["weathersit"] == 4

    if is_hourly:
        time_diffs = flagged["timestamp"].diff()
        flagged["flag_preceded_by_gap"] = (time_diffs > pd.Timedelta(hours=1)).fillna(False)

    return flagged


def preprocess_hourly_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the full preprocessing workflow for the hourly dataset."""
    df = parse_dates_and_timestamps(raw_df, is_hourly=True)
    missing_and_dups = check_missing_and_duplicates(df)
    dup_timestamps = check_duplicate_timestamps(df, time_col="timestamp")
    rental_mismatches = validate_rental_totals(df)
    calendar_checks = validate_calendar_and_codes(df, is_hourly=True)
    missing_intervals = detect_missing_hourly_intervals(df)

    if rental_mismatches != 0:
        raise ValueError(f"Hourly dataset has {rental_mismatches} cnt != casual + registered mismatches.")
    if dup_timestamps != 0:
        raise ValueError(f"Hourly dataset has {dup_timestamps} duplicate timestamps.")
    if any(v != 0 for v in calendar_checks.values()):
        raise ValueError(f"Hourly calendar/code validation failed: {calendar_checks}")

    df = decode_categorical_variables(df)
    df = add_converted_weather_columns(df)
    df = add_data_quality_flags(df, is_hourly=True)

    summary: dict[str, Any] = {
        "raw_shape": raw_df.shape,
        "clean_shape": df.shape,
        **missing_and_dups,
        "duplicate_timestamps": dup_timestamps,
        "rental_total_mismatches": rental_mismatches,
        "calendar_checks": calendar_checks,
        "missing_hourly_intervals": int(len(missing_intervals)),
        "dates_with_missing_hours": int(missing_intervals.normalize().nunique()),
        "flag_zero_humidity_count": int(df["flag_zero_humidity"].sum()),
        "flag_zero_windspeed_count": int(df["flag_zero_windspeed"].sum()),
        "flag_rare_weather_count": int(df["flag_rare_weather"].sum()),
        "flag_preceded_by_gap_count": int(df["flag_preceded_by_gap"].sum()),
    }
    return df, summary


def preprocess_daily_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the full preprocessing workflow for the daily dataset."""
    df = parse_dates_and_timestamps(raw_df, is_hourly=False)
    missing_and_dups = check_missing_and_duplicates(df)
    dup_dates = check_duplicate_timestamps(df, time_col="dteday")
    rental_mismatches = validate_rental_totals(df)
    calendar_checks = validate_calendar_and_codes(df, is_hourly=False)

    if rental_mismatches != 0:
        raise ValueError(f"Daily dataset has {rental_mismatches} cnt != casual + registered mismatches.")
    if dup_dates != 0:
        raise ValueError(f"Daily dataset has {dup_dates} duplicate dates.")
    if any(v != 0 for v in calendar_checks.values()):
        raise ValueError(f"Daily calendar/code validation failed: {calendar_checks}")

    df = decode_categorical_variables(df)
    df = add_converted_weather_columns(df)
    df = add_data_quality_flags(df, is_hourly=False)

    full_days = pd.date_range(df["dteday"].min(), df["dteday"].max(), freq="D")
    missing_days = full_days.difference(pd.DatetimeIndex(df["dteday"]))

    summary: dict[str, Any] = {
        "raw_shape": raw_df.shape,
        "clean_shape": df.shape,
        **missing_and_dups,
        "duplicate_dates": dup_dates,
        "rental_total_mismatches": rental_mismatches,
        "calendar_checks": calendar_checks,
        "missing_days": int(len(missing_days)),
        "flag_zero_humidity_count": int(df["flag_zero_humidity"].sum()),
        "flag_zero_windspeed_count": int(df["flag_zero_windspeed"].sum()),
        "flag_rare_weather_count": int(df["flag_rare_weather"].sum()),
    }
    return df, summary


def save_processed_dataset(df: pd.DataFrame, output_path: Path) -> None:
    """Persist a processed DataFrame to CSV with ISO date formatting."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def run_preprocessing_pipeline(
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
) -> dict[str, dict[str, Any]]:
    """Execute end-to-end preprocessing for both hourly and daily datasets."""
    raw_hourly = load_hourly_data(raw_dir)
    raw_daily = load_daily_data(raw_dir)

    clean_hourly, hourly_summary = preprocess_hourly_data(raw_hourly)
    clean_daily, daily_summary = preprocess_daily_data(raw_daily)

    hourly_out = processed_dir / "bikes_hourly_clean.csv"
    daily_out = processed_dir / "bikes_daily_clean.csv"

    save_processed_dataset(clean_hourly, hourly_out)
    save_processed_dataset(clean_daily, daily_out)

    hourly_summary["output_path"] = str(hourly_out)
    daily_summary["output_path"] = str(daily_out)

    return {
        "hourly": hourly_summary,
        "daily": daily_summary,
    }


def main() -> None:
    """CLI entry point for running CycleSense preprocessing."""
    summaries = run_preprocessing_pipeline()
    for dataset_name, stats in summaries.items():
        print(f"=== {dataset_name.upper()} PREPROCESSING SUMMARY ===")
        print(f"  Raw shape:               {stats['raw_shape']}")
        print(f"  Clean shape:             {stats['clean_shape']}")
        print(f"  Total missing values:    {stats['total_missing_values']}")
        print(f"  Duplicate rows (full):   {stats['duplicate_rows_full']}")
        print(f"  cnt != casual+reg:       {stats['rental_total_mismatches']}")
        if dataset_name == "hourly":
            print(f"  Duplicate timestamps:    {stats['duplicate_timestamps']}")
            print(f"  Missing hourly slots:    {stats['missing_hourly_intervals']} (across {stats['dates_with_missing_hours']} dates; preserved, not imputed)")
            print(f"  Flag preceded by gap:    {stats['flag_preceded_by_gap_count']}")
        else:
            print(f"  Duplicate dates:         {stats['duplicate_dates']}")
            print(f"  Missing calendar days:   {stats['missing_days']}")
        print(f"  Flag zero humidity:      {stats['flag_zero_humidity_count']}")
        print(f"  Flag zero windspeed:     {stats['flag_zero_windspeed_count']}")
        print(f"  Flag rare weather (4):   {stats['flag_rare_weather_count']}")
        print(f"  Saved to:                {stats['output_path']}")


if __name__ == "__main__":
    main()
