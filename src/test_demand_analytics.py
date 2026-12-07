"""Focused regression test suite for CycleSense Demand Analytics daily aggregations.

Verifies all 7 required filter scenarios at both the aggregation helper level
(`src.dashboard_utils.prepare_demand_analytics_aggregation`) and the Streamlit UI level
(`streamlit.testing.v1.AppTest`):
1. All hours and all weather conditions selected.
2. Single year selected with all hours and weather conditions.
3. Subset of hours selected (even with all weather conditions enabled).
4. Only weekdays selected (all hours & weather).
5. Only one weather category selected.
6. Multiple filters combined producing incomplete days.
7. Empty filter selection.
"""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard_utils import (
    WEEKDAY_ORDER,
    chart_daily_trajectory,
    chart_monthly_demand,
    load_cleaned_datasets,
    prepare_demand_analytics_aggregation,
)


def run_unit_regression_tests() -> None:
    """Verify exact aggregation mode, totals, labels, and tooltips across all 7 scenarios."""
    hourly, daily = load_cleaned_datasets()
    print("=== UNIT REGRESSION TESTS: prepare_demand_analytics_aggregation ===")

    # Scenario 1: All hours (0-23) and all weather conditions
    agg1 = prepare_demand_analytics_aggregation(hourly, hourly)
    assert agg1["mode"] == "complete_day"
    assert agg1["incomplete_dates_count"] == 0
    assert agg1["year_span"] == "2011–2012"
    assert agg1["is_contiguous_dates"] is True
    assert agg1["daily_rolling_name"] == "14-Day Rolling Avg"
    assert int(agg1["daily_df"]["cnt"].sum()) == int(daily["cnt"].sum())
    fig1 = chart_daily_trajectory(agg1["daily_df"], y_col=agg1["daily_y_col"], title=agg1["daily_title"], rolling_name=agg1["daily_rolling_name"])
    assert "(2011–2012)" in fig1.layout.title.text
    print("  [PASS] Scenario 1 (All hours & weather): complete_day, contiguous 14-Day Rolling Avg, exact daily sum match.")

    # Scenario 2: Single year (2012) with all hours and all weather conditions
    h_2012 = hourly[hourly["year_label"] == 2012]
    agg2 = prepare_demand_analytics_aggregation(h_2012, hourly)
    assert agg2["mode"] == "complete_day"
    assert agg2["incomplete_dates_count"] == 0
    assert agg2["year_span"] == "2012"
    assert "(2012)" in agg2["daily_title"] and "2011" not in agg2["daily_title"]
    assert "(2012)" in agg2["monthly_title"] and "2011" not in agg2["monthly_title"]
    assert int(agg2["daily_df"]["cnt"].sum()) == int(daily.loc[daily["year_label"] == 2012, "cnt"].sum())
    print("  [PASS] Scenario 2 (Single year 2012, all hours & weather): complete_day, dynamic '(2012)' titles.")

    # Scenario 3: Subset of hours (07:00-19:00) with ALL weather conditions enabled
    h_sub_hrs = hourly[hourly["hr"].between(7, 19)]
    agg3 = prepare_demand_analytics_aggregation(h_sub_hrs, hourly)
    assert agg3["mode"] == "filtered_hour", "Hour subset MUST activate filtered_hour mode even with all weather selected!"
    assert agg3["incomplete_dates_count"] > 0
    assert agg3["daily_y_col"] == "mean_hourly_cnt"
    assert "Matching Hours Only" in agg3["daily_title"]
    assert "Mean Hourly Rentals" in agg3["daily_y_label"]
    assert agg3["monthly_unit_suffix"] == "rentals/hr"
    fig3 = chart_daily_trajectory(
        agg3["daily_df"],
        y_col=agg3["daily_y_col"],
        title=agg3["daily_title"],
        y_label=agg3["daily_y_label"],
        trace_name=agg3["daily_trace_name"],
        rolling_name=agg3["daily_rolling_name"],
        show_matched_hours=True,
    )
    assert "Matched Hours:" in fig3.data[0].hovertemplate
    print(
        f"  [PASS] Scenario 3 (Hours 07–19, all weather): filtered_hour activated "
        f"({agg3['incomplete_dates_count']}/{agg3['total_dates']} dates partial, {agg3['min_matched_hours']}–{agg3['max_matched_hours']} hrs/date)."
    )

    # Scenario 4: Only weekdays (Mon-Fri) with all hours & all weather
    weekdays_only = WEEKDAY_ORDER[:5]
    h_weekdays = hourly[hourly["weekday_name"].isin(weekdays_only)]
    agg4 = prepare_demand_analytics_aggregation(h_weekdays, hourly)
    assert agg4["mode"] == "complete_day", "All retained weekdays include 100% of their observed hours."
    assert agg4["incomplete_dates_count"] == 0
    assert agg4["is_contiguous_dates"] is False
    assert agg4["daily_rolling_name"] == "14-Date Rolling Avg (Matching Dates)"
    assert int(agg4["daily_df"]["cnt"].sum()) == int(daily.loc[daily["weekday_name"].isin(weekdays_only), "cnt"].sum())
    print("  [PASS] Scenario 4 (Weekdays Mon–Fri only): complete_day totals preserved, rolling avg accurately labeled '14-Date Rolling Avg (Matching Dates)'.")

    # Scenario 5: Single weather category ('Light Rain / Snow')
    h_rain = hourly[hourly["weather_label"] == "Light Rain / Snow"]
    agg5 = prepare_demand_analytics_aggregation(h_rain, hourly)
    assert agg5["mode"] == "filtered_hour"
    assert agg5["incomplete_dates_count"] > 0
    assert agg5["daily_y_col"] == "mean_hourly_cnt"
    assert "Matching Hours Only" in agg5["monthly_title"]
    fig5_m = chart_monthly_demand(
        agg5["monthly_source_df"],
        y_col=agg5["monthly_y_col"],
        title=agg5["monthly_title"],
        y_label=agg5["monthly_y_label"],
        unit_suffix=agg5["monthly_unit_suffix"],
    )
    assert "rentals/hr" in fig5_m.data[0].hovertemplate
    print(
        f"  [PASS] Scenario 5 (Single weather 'Light Rain / Snow'): filtered_hour activated "
        f"({agg5['incomplete_dates_count']}/{agg5['total_dates']} dates partial, {agg5['min_matched_hours']}–{agg5['max_matched_hours']} hrs/date)."
    )

    # Scenario 6: Multiple filters combined (2012 + Summer + Weekdays + Hours 08-18 + Clear/Mist)
    h_combo = hourly[
        (hourly["year_label"] == 2012)
        & (hourly["season_label"] == "Summer")
        & (hourly["weekday_name"].isin(weekdays_only))
        & (hourly["hr"].between(8, 18))
        & (hourly["weather_label"].isin(["Clear / Few Clouds", "Mist / Cloudy"]))
    ]
    agg6 = prepare_demand_analytics_aggregation(h_combo, hourly)
    assert agg6["mode"] == "filtered_hour"
    assert agg6["year_span"] == "2012"
    assert "(2012 — Matching Hours Only)" in agg6["daily_title"]
    assert agg6["incomplete_dates_count"] == agg6["total_dates"]
    print(
        f"  [PASS] Scenario 6 (Combined multi-filter 2012 Summer Weekdays 08–18 Clear/Mist): filtered_hour activated "
        f"({agg6['incomplete_dates_count']}/{agg6['total_dates']} dates partial, {agg6['min_matched_hours']}–{agg6['max_matched_hours']} hrs/date)."
    )

    # Scenario 7: Empty filtered DataFrame rejected cleanly
    empty_h = hourly.iloc[0:0]
    try:
        prepare_demand_analytics_aggregation(empty_h, hourly)
        raise AssertionError("Expected ValueError on empty filtered DataFrame")
    except ValueError as exc:
        print(f"  [PASS] Scenario 7 (Empty selection unit check): cleanly raised ValueError -> {exc}")


def run_ui_regression_tests() -> None:
    """Verify all 7 scenarios directly inside the Streamlit Demand Analytics page."""
    print("\n=== STREAMLIT UI REGRESSION TESTS: DEMAND ANALYTICS (7 SCENARIOS) ===")
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
    at.run()
    assert not at.exception, f"Initial load failed: {at.exception}"

    at.sidebar.radio[0].set_value("Demand Analytics").run()
    assert not at.exception

    # Scenario 1: Default (All hours 0-23, all weather)
    assert len(at.info) == 0, "Complete-day default must not show filtered-hour notice"
    print("  [PASS] UI Scenario 1 (Default all hours & weather): complete-day mode, 0 errors.")

    # Scenario 2: Single year (2012) + all hours & weather
    at.multiselect[0].set_value([2012]).run()
    assert not at.exception and len(at.info) == 0
    print("  [PASS] UI Scenario 2 (Year=2012 only): complete-day mode, 0 errors.")

    # Scenario 3: Subset of hours (7-19) with ALL weather conditions still enabled
    at.multiselect[0].set_value([2011, 2012])
    at.slider[0].set_value((7, 19)).run()
    assert not at.exception
    assert len(at.info) == 1 and "Filtered-Hour Aggregation Mode Active" in at.info[0].value
    print("  [PASS] UI Scenario 3 (Hours 07–19, all weather): Filtered-Hour Aggregation Mode activated.")

    # Scenario 4: Only weekdays (Mon-Fri) with full hour range (0-23) & all weather
    at.slider[0].set_value((0, 23))
    at.multiselect[3].set_value(WEEKDAY_ORDER[:5]).run()
    assert not at.exception and len(at.info) == 0
    print("  [PASS] UI Scenario 4 (Weekdays only, all hours & weather): complete-day mode verified.")

    # Scenario 5: Single weather category ('Light Rain / Snow')
    at.multiselect[3].set_value(WEEKDAY_ORDER)
    at.multiselect[5].set_value(["Light Rain / Snow"]).run()
    assert not at.exception
    assert len(at.info) == 1 and "Filtered-Hour Aggregation Mode Active" in at.info[0].value
    print("  [PASS] UI Scenario 5 (Single weather 'Light Rain / Snow'): Filtered-Hour Aggregation Mode activated.")

    # Scenario 6: Multiple filters combined (2012 + Summer + Mon-Fri + Hours 08-18 + Clear/Mist)
    at.multiselect[0].set_value([2012])
    at.multiselect[1].set_value(["Summer"])
    at.multiselect[3].set_value(WEEKDAY_ORDER[:5])
    at.multiselect[5].set_value(["Clear / Few Clouds", "Mist / Cloudy"])
    at.slider[0].set_value((8, 18)).run()
    assert not at.exception
    assert len(at.info) == 1 and "Filtered-Hour Aggregation Mode Active" in at.info[0].value
    print("  [PASS] UI Scenario 6 (Combined filters): Filtered-Hour Aggregation Mode activated.")

    # Scenario 7: Empty filter selection
    at.multiselect[0].set_value([]).run()
    assert not at.exception
    assert len(at.warning) >= 1
    print(f"  [PASS] UI Scenario 7 (Empty selection): graceful warning -> {at.warning[0].value}")


def main() -> None:
    run_unit_regression_tests()
    run_ui_regression_tests()
    print("\nALL 7 DEMAND ANALYTICS REGRESSION SCENARIOS PASSED (UNIT + UI)!")


if __name__ == "__main__":
    main()
