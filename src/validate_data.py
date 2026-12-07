"""Validation test suite for CycleSense cleaned datasets.

Verifies row preservation, original column retention, target arithmetic,
timestamp uniqueness and chronological ordering, weather conversions,
categorical label mappings, anomaly flags, and missing interval reporting.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

# Allow running directly via `python src/validate_data.py` or `python -m src.validate_data`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    ATEMP_OFFSET,
    ATEMP_SCALE,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    EXPECTED_DAILY_COLUMNS,
    EXPECTED_HOURLY_COLUMNS,
    HUMIDITY_SCALE,
    SEASON_MAP,
    TEMP_OFFSET,
    TEMP_SCALE,
    WEATHER_MAP,
    WEEKDAY_MAP,
    WINDSPEED_SCALE,
    YEAR_MAP,
    detect_missing_hourly_intervals,
)

EXPECTED_HOURLY_ROWS = 17379
EXPECTED_DAILY_ROWS = 731
EXPECTED_MISSING_HOURLY_INTERVALS = 165


def load_validation_frames(
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
) -> dict[str, pd.DataFrame]:
    """Load both raw and cleaned datasets for comparative validation."""
    raw_hourly = pd.read_csv(raw_dir / "hour.csv")
    raw_daily = pd.read_csv(raw_dir / "day.csv")
    clean_hourly = pd.read_csv(
        processed_dir / "bikes_hourly_clean.csv",
        parse_dates=["dteday", "timestamp"],
    )
    clean_daily = pd.read_csv(
        processed_dir / "bikes_daily_clean.csv",
        parse_dates=["dteday"],
    )
    return {
        "raw_hourly": raw_hourly,
        "raw_daily": raw_daily,
        "clean_hourly": clean_hourly,
        "clean_daily": clean_daily,
    }


def check_row_counts_preserved(frames: dict[str, pd.DataFrame]) -> str:
    """Verify expected row counts match both constants and raw CSVs."""
    rh, ch = frames["raw_hourly"], frames["clean_hourly"]
    rd, cd = frames["raw_daily"], frames["clean_daily"]

    assert len(rh) == EXPECTED_HOURLY_ROWS, f"Raw hourly rows={len(rh)}, expected {EXPECTED_HOURLY_ROWS}"
    assert len(ch) == len(rh), f"Clean hourly rows={len(ch)} != raw rows={len(rh)}"
    assert len(rd) == EXPECTED_DAILY_ROWS, f"Raw daily rows={len(rd)}, expected {EXPECTED_DAILY_ROWS}"
    assert len(cd) == len(rd), f"Clean daily rows={len(cd)} != raw rows={len(rd)}"
    return f"Hourly={len(ch):,} rows, Daily={len(cd):,} rows (100% preserved)"


def check_original_columns_retained(frames: dict[str, pd.DataFrame]) -> str:
    """Verify all original columns are retained with unmodified values."""
    for kind, expected_cols in (
        ("hourly", EXPECTED_HOURLY_COLUMNS),
        ("daily", EXPECTED_DAILY_COLUMNS),
    ):
        raw_df = frames[f"raw_{kind}"].copy()
        clean_df = frames[f"clean_{kind}"].copy()

        # Verify raw files themselves remain unmodified
        assert tuple(raw_df.columns) == expected_cols, f"Raw {kind} columns altered: {list(raw_df.columns)}"

        missing = [col for col in expected_cols if col not in clean_df.columns]
        assert not missing, f"Clean {kind} missing original columns: {missing}"

        # Align raw ordering chronologically to compare original values column by column
        raw_df["dteday"] = pd.to_datetime(raw_df["dteday"], format="%Y-%m-%d")
        if kind == "hourly":
            raw_df["_sort_ts"] = raw_df["dteday"] + pd.to_timedelta(raw_df["hr"], unit="h")
            raw_df = raw_df.sort_values("_sort_ts").drop(columns=["_sort_ts"]).reset_index(drop=True)
        else:
            raw_df = raw_df.sort_values("dteday").reset_index(drop=True)

        for col in expected_cols:
            if pd.api.types.is_float_dtype(raw_df[col]):
                assert np.allclose(raw_df[col], clean_df[col], rtol=1e-9, atol=1e-9), (
                    f"Original float column '{col}' changed in clean {kind}."
                )
            else:
                assert (raw_df[col] == clean_df[col]).all(), (
                    f"Original column '{col}' changed in clean {kind}."
                )

    return (
        f"All {len(EXPECTED_HOURLY_COLUMNS)} hourly and {len(EXPECTED_DAILY_COLUMNS)} daily "
        f"original columns retained with exact values"
    )


def check_no_records_removed_or_added(frames: dict[str, pd.DataFrame]) -> str:
    """Verify exact 1-to-1 key alignment between raw and cleaned files."""
    raw_h_keys = set(zip(frames["raw_hourly"]["dteday"], frames["raw_hourly"]["hr"]))
    clean_h_keys = set(
        zip(frames["clean_hourly"]["dteday"].dt.strftime("%Y-%m-%d"), frames["clean_hourly"]["hr"])
    )
    assert raw_h_keys == clean_h_keys, "Hourly (dteday, hr) key set mismatch between raw and clean."

    raw_d_keys = set(frames["raw_daily"]["dteday"])
    clean_d_keys = set(frames["clean_daily"]["dteday"].dt.strftime("%Y-%m-%d"))
    assert raw_d_keys == clean_d_keys, "Daily dteday key set mismatch between raw and clean."

    return "Exact 1-to-1 key match between raw and cleaned datasets (0 removed, 0 synthetic added)"


def check_rental_totals(frames: dict[str, pd.DataFrame]) -> str:
    """Verify cnt == casual + registered across all records."""
    for name in ("clean_hourly", "clean_daily"):
        df = frames[name]
        mismatches = int((df["cnt"] != df["casual"] + df["registered"]).sum())
        assert mismatches == 0, f"{name} has {mismatches} cnt != casual + registered mismatches."
    return "0 mismatches in both hourly (17,379) and daily (731) datasets"


def check_hourly_timestamps_unique_and_chronological(frames: dict[str, pd.DataFrame]) -> str:
    """Verify hourly timestamps are non-null, unique, and strictly increasing."""
    ch = frames["clean_hourly"]
    ts = ch["timestamp"]
    assert not ts.isna().any(), "Null timestamps found in clean_hourly."
    dup_count = int(ts.duplicated().sum())
    assert dup_count == 0, f"Found {dup_count} duplicate hourly timestamps."
    assert ts.is_monotonic_increasing, "Hourly timestamps are not chronologically ordered."

    expected_ts = ch["dteday"] + pd.to_timedelta(ch["hr"], unit="h")
    assert (ts == expected_ts).all(), "Hourly timestamp does not match dteday + hr."

    cd_dt = frames["clean_daily"]["dteday"]
    assert cd_dt.is_unique and cd_dt.is_monotonic_increasing, "Daily dteday not unique/chronological."

    return f"Unique and strictly chronological ({ts.min()} to {ts.max()})"


def check_weather_transformations(frames: dict[str, pd.DataFrame]) -> str:
    """Verify derived weather conversions match documented UCI formulas."""
    for name in ("clean_hourly", "clean_daily"):
        df = frames[name]
        assert np.allclose(df["temperature_c"], df["temp"] * TEMP_SCALE + TEMP_OFFSET, rtol=1e-9, atol=1e-9), (
            f"temperature_c formula mismatch in {name}"
        )
        assert np.allclose(df["feels_like_c"], df["atemp"] * ATEMP_SCALE + ATEMP_OFFSET, rtol=1e-9, atol=1e-9), (
            f"feels_like_c formula mismatch in {name}"
        )
        assert np.allclose(df["humidity_percent"], df["hum"] * HUMIDITY_SCALE, rtol=1e-9, atol=1e-9), (
            f"humidity_percent formula mismatch in {name}"
        )
        assert np.allclose(
            df["windspeed_original_units"],
            df["windspeed"] * WINDSPEED_SCALE,
            rtol=1e-9,
            atol=1e-9,
        ), f"windspeed_original_units formula mismatch in {name}"

    ch = frames["clean_hourly"]
    return (
        f"All 4 formulas verified (hourly ranges: "
        f"temp={ch['temperature_c'].min():.2f}..{ch['temperature_c'].max():.2f} C, "
        f"feels_like={ch['feels_like_c'].min():.2f}..{ch['feels_like_c'].max():.2f} C, "
        f"hum={ch['humidity_percent'].min():.1f}..{ch['humidity_percent'].max():.1f}%, "
        f"wind={ch['windspeed_original_units'].min():.2f}..{ch['windspeed_original_units'].max():.2f})"
    )


def check_categorical_mappings(frames: dict[str, pd.DataFrame]) -> str:
    """Verify decoded season, year, weekday, and weather columns."""
    for name in ("clean_hourly", "clean_daily"):
        df = frames[name]
        assert (df["season_label"] == df["season"].map(SEASON_MAP)).all(), f"season_label mismatch in {name}"
        assert (df["year_label"] == df["yr"].map(YEAR_MAP)).all(), f"year_label mismatch in {name}"
        assert (df["weekday_name"] == df["weekday"].map(WEEKDAY_MAP)).all(), f"weekday_name mismatch in {name}"
        assert (df["weather_label"] == df["weathersit"].map(WEATHER_MAP)).all(), f"weather_label mismatch in {name}"
        for col in ("season_label", "year_label", "weekday_name", "weather_label"):
            assert not df[col].isna().any(), f"Null values in {col} ({name})"

    return "season_label, year_label, weekday_name, and weather_label 100% accurate in both datasets"


def check_anomaly_preservation_and_flags(frames: dict[str, pd.DataFrame]) -> str:
    """Verify documented anomalies are preserved and accurately flagged."""
    ch, cd = frames["clean_hourly"], frames["clean_daily"]

    assert (ch["flag_zero_humidity"] == (ch["hum"] == 0.0)).all()
    assert (ch["flag_zero_windspeed"] == (ch["windspeed"] == 0.0)).all()
    assert (ch["flag_rare_weather"] == (ch["weathersit"] == 4)).all()
    expected_gap_flag = (ch["timestamp"].diff() > pd.Timedelta(hours=1)).fillna(False)
    assert (ch["flag_preceded_by_gap"] == expected_gap_flag).all()

    assert int(ch["flag_zero_humidity"].sum()) == 22, "Expected 22 zero-humidity hourly rows preserved"
    assert int(ch["flag_zero_windspeed"].sum()) == 2180, "Expected 2,180 zero-windspeed hourly rows preserved"
    assert int(ch["flag_rare_weather"].sum()) == 3, "Expected 3 rare weather (code 4) hourly rows preserved"

    assert (cd["flag_zero_humidity"] == (cd["hum"] == 0.0)).all()
    assert (cd["flag_zero_windspeed"] == (cd["windspeed"] == 0.0)).all()
    assert (cd["flag_rare_weather"] == (cd["weathersit"] == 4)).all()
    assert int(cd["flag_zero_humidity"].sum()) == 1, "Expected 1 zero-humidity daily row preserved"
    assert int(cd["flag_zero_windspeed"].sum()) == 0
    assert int(cd["flag_rare_weather"].sum()) == 0

    return (
        f"Anomalies preserved & flagged: zero_hum={int(ch['flag_zero_humidity'].sum())}h/"
        f"{int(cd['flag_zero_humidity'].sum())}d, zero_wind={int(ch['flag_zero_windspeed'].sum())}h, "
        f"rare_weather4={int(ch['flag_rare_weather'].sum())}h, "
        f"gap_boundaries={int(ch['flag_preceded_by_gap'].sum())}h"
    )


def check_missing_hourly_intervals_reported_not_filled(frames: dict[str, pd.DataFrame]) -> str:
    """Verify the 165 missing hourly intervals are detected and NOT silently filled."""
    ch = frames["clean_hourly"]
    missing_intervals = detect_missing_hourly_intervals(ch)
    n_missing = int(len(missing_intervals))
    n_dates = int(missing_intervals.normalize().nunique())
    assert n_missing == EXPECTED_MISSING_HOURLY_INTERVALS, (
        f"Expected {EXPECTED_MISSING_HOURLY_INTERVALS} missing hourly intervals, found {n_missing}."
    )
    assert int((ch["cnt"] == 0).sum()) == 0, "Found cnt==0 rows; missing hours may have been filled with zeros."
    return f"{n_missing} missing hourly intervals across {n_dates} dates explicitly preserved (not filled)"


def run_all_validations(
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
) -> list[tuple[str, bool, str]]:
    """Run all validation checks and return structured pass/fail results."""
    frames = load_validation_frames(raw_dir=raw_dir, processed_dir=processed_dir)
    checks: list[tuple[str, Callable[[dict[str, pd.DataFrame]], str]]] = [
        ("Row counts preserved", check_row_counts_preserved),
        ("Original columns retained unmodified", check_original_columns_retained),
        ("No records removed or synthesized", check_no_records_removed_or_added),
        ("Target identity (cnt = casual + registered)", check_rental_totals),
        ("Hourly timestamps unique & chronological", check_hourly_timestamps_unique_and_chronological),
        ("Weather transformations accuracy", check_weather_transformations),
        ("Categorical & calendar label mappings", check_categorical_mappings),
        ("Anomaly preservation & quality flags", check_anomaly_preservation_and_flags),
        ("Missing hourly intervals reported, not filled", check_missing_hourly_intervals_reported_not_filled),
    ]

    results: list[tuple[str, bool, str]] = []
    for name, fn in checks:
        try:
            detail = fn(frames)
            results.append((name, True, detail))
        except AssertionError as exc:
            results.append((name, False, str(exc)))
    return results


def main() -> None:
    """CLI entry point for validating cleaned CycleSense datasets."""
    results = run_all_validations()
    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)

    print("=== CYCLESENSE DATA VALIDATION REPORT ===")
    for name, ok, detail in results:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}: {detail}")

    print(f"\nSummary: {passed}/{total} checks passed.")
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
