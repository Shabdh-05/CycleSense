"""Modular analytics, chart builders, and inference helpers for the CycleSense dashboard.

All visual components use Plotly with a clean, restrained Deep Teal / Steel Blue / Slate
SaaS analytics design language and strictly consume existing cleaned datasets
(`data/processed/`) and serialized model artifacts (`models/`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.preprocessing import (
    ATEMP_OFFSET,
    ATEMP_SCALE,
    HUMIDITY_SCALE,
    SEASON_MAP,
    TEMP_OFFSET,
    TEMP_SCALE,
    WEATHER_MAP,
    WINDSPEED_SCALE,
)
from src.prediction import (
    DEFAULT_METADATA_PATH,
    predict_demand,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
SPLIT_TIMESTAMP = pd.Timestamp("2012-09-01 00:00:00")

# Consistent CycleSense SaaS visual identity palette (WCAG AA compliant badge fills)
COLORS = {
    "primary": "#0F4C5C",       # Deep teal
    "secondary": "#2A6F97",     # Steel blue
    "accent": "#C26A0A",        # Deep amber (WCAG AA contrast with white text)
    "coral": "#B84A27",         # Warm rust-coral for non-working / casual (high contrast)
    "mint": "#248277",          # Secondary teal-green
    "slate": "#526277",         # Neutral slate
    "danger": "#B91C1C",        # Anomaly / alert red
    "bg": "#F8FAFC",            # Main background
    "surface": "#EEF3F6",       # Secondary surface
    "text": "#0F172A",          # Primary ink
    "grid": "#E2E8F0",          # Subtle gridlines
}

FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

SEASON_ORDER = ["Winter", "Spring", "Summer", "Fall"]
WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WEATHER_ORDER = [
    "Clear / Few Clouds",
    "Mist / Cloudy",
    "Light Rain / Snow",
    "Heavy Rain / Ice Pellets / Snow and Fog",
]
WEATHER_SHORT_LABELS = {
    1: "1: Clear / Few Clouds",
    2: "2: Mist / Cloudy",
    3: "3: Light Rain / Snow",
    4: "4: Heavy Rain / Snow & Fog*",
}
MONTH_NAMES = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}

# Valid calendar months observed for each UCI astronomical season
SEASON_VALID_MONTHS: dict[int, set[int]] = {
    1: {12, 1, 2, 3},   # Winter (Dec 21 – Mar 20)
    2: {3, 4, 5, 6},    # Spring (Mar 21 – Jun 20)
    3: {6, 7, 8, 9},    # Summer (Jun 21 – Sep 22)
    4: {9, 10, 11, 12}, # Fall   (Sep 23 – Dec 20)
}


def format_year_span(years: list[int]) -> str:
    """Format a sorted list of selected years into a concise chart title span."""
    unique_years = sorted({int(y) for y in years})
    if not unique_years:
        return "No Years Selected"
    if len(unique_years) == 1:
        return str(unique_years[0])
    return f"{unique_years[0]}–{unique_years[-1]}"


def check_prediction_input_warnings(
    season: int,
    mnth: int,
    weekday: int,
    workingday: int,
    holiday: int,
    weathersit: int,
    temperature_c: float | None,
    feels_like_c: float | None,
    humidity_percent: float | None,
) -> list[str]:
    """Return non-destructive consistency warnings for calendar and weather inputs.

    Never mutates or overrides user selections.
    """
    warnings_list: list[str] = []

    if weekday in (0, 6) and workingday == 1:
        warnings_list.append(
            "Calendar contradiction: Weekends (Saturday/Sunday) always have `workingday = 0` in the UCI dataset."
        )
    if holiday == 1 and workingday == 1:
        warnings_list.append(
            "Calendar contradiction: Official holidays always have `workingday = 0` in the UCI dataset."
        )
    if weekday in (1, 2, 3, 4, 5) and holiday == 0 and workingday == 0:
        warnings_list.append(
            "Calendar contradiction: Non-holiday weekdays (Monday–Friday) always have `workingday = 1` in the UCI dataset."
        )

    valid_months = SEASON_VALID_MONTHS.get(int(season), set())
    if int(mnth) not in valid_months:
        valid_names = ", ".join(MONTH_NAMES[m] for m in sorted(valid_months))
        warnings_list.append(
            f"Season–month mismatch: **{MONTH_NAMES[int(mnth)]}** does not fall inside **{SEASON_MAP[int(season)]}** "
            f"in the UCI dataset (valid months for {SEASON_MAP[int(season)]}: {valid_names})."
        )

    if int(weathersit) == 4:
        warnings_list.append(
            "Rare weather category: **Weather Category 4** had only **3 hourly observations** in the entire dataset "
            "(all in Winter); treat predictions under Category 4 with extra caution."
        )

    if humidity_percent is not None and int(weathersit) in (3, 4) and float(humidity_percent) < 30.0:
        warnings_list.append(
            f"Unusual weather combination: Precipitation (`weathersit = {weathersit}`) rarely coincides with very low humidity ({humidity_percent:.0f}%)."
        )

    if temperature_c is not None and feels_like_c is not None and abs(float(temperature_c) - float(feels_like_c)) > 15.0:
        warnings_list.append(
            f"Large thermal gap: Ambient temperature ({temperature_c:.1f} °C) and feels-like temperature ({feels_like_c:.1f} °C) "
            "differ by more than 15 °C; verify that both thermal values are intended."
        )

    if temperature_c is not None:
        if int(season) == 3 and float(temperature_c) < 5.0:
            warnings_list.append(
                f"Unusual seasonal temperature: {temperature_c:.1f} °C is far below historical Summer temperatures in Washington, D.C."
            )
        elif int(season) == 1 and float(temperature_c) > 30.0:
            warnings_list.append(
                f"Unusual seasonal temperature: {temperature_c:.1f} °C is far above historical Winter temperatures in Washington, D.C."
            )

    return warnings_list


def load_cleaned_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load read-only cleaned hourly and daily datasets."""
    hourly_path = PROCESSED_DIR / "bikes_hourly_clean.csv"
    daily_path = PROCESSED_DIR / "bikes_daily_clean.csv"

    if not hourly_path.exists() or not daily_path.exists():
        raise FileNotFoundError(
            "Cleaned datasets not found in `data/processed/`. "
            "Run `python -m src.preprocessing` before starting the dashboard."
        )

    hourly = pd.read_csv(hourly_path, parse_dates=["dteday", "timestamp"])
    daily = pd.read_csv(daily_path, parse_dates=["dteday"])
    return hourly, daily


def load_model_metrics(metrics_path: Path = METRICS_PATH) -> dict[str, Any]:
    """Load saved model evaluation metrics JSON."""
    if not metrics_path.exists():
        raise FileNotFoundError(f"Model metrics JSON not found at `{metrics_path}`.")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def load_metadata(metadata_path: Path = DEFAULT_METADATA_PATH) -> dict[str, Any]:
    """Load saved feature schema metadata JSON."""
    if not metadata_path.exists():
        raise FileNotFoundError(f"Feature metadata JSON not found at `{metadata_path}`.")
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def get_extreme_days_tables(daily_df: pd.DataFrame, top_n: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Programmatically compute the busiest and quietest historical calendar dates."""
    cols = [
        "dteday", "weekday_name", "season_label", "weather_label",
        "temperature_c", "casual", "registered", "cnt",
    ]
    rename_map = {
        "dteday": "Date",
        "weekday_name": "Weekday",
        "season_label": "Season",
        "weather_label": "Weather",
        "temperature_c": "Temp (°C)",
        "casual": "Casual",
        "registered": "Registered",
        "cnt": "Total Rentals",
    }

    busiest = daily_df.nlargest(top_n, "cnt")[cols].copy().rename(columns=rename_map)
    quietest = daily_df.nsmallest(top_n, "cnt")[cols].copy().rename(columns=rename_map)
    for tbl in (busiest, quietest):
        tbl["Date"] = tbl["Date"].dt.strftime("%Y-%m-%d")
        tbl["Temp (°C)"] = tbl["Temp (°C)"].round(1)
    return busiest.reset_index(drop=True), quietest.reset_index(drop=True)


def compute_training_demand_thresholds(hourly_df: pd.DataFrame) -> dict[str, float]:
    """Compute historical hourly demand quartile thresholds strictly from training data."""
    train_cnt = hourly_df.loc[hourly_df["timestamp"] < SPLIT_TIMESTAMP, "cnt"]
    return {
        "q25": float(train_cnt.quantile(0.25)),
        "q50": float(train_cnt.quantile(0.50)),
        "q75": float(train_cnt.quantile(0.75)),
        "q90": float(train_cnt.quantile(0.90)),
        "train_mean": float(train_cnt.mean()),
        "train_n": int(len(train_cnt)),
    }


def classify_demand_level(predicted_cnt: float, thresholds: dict[str, float]) -> tuple[str, str, str]:
    """Classify predicted hourly demand using historical training-set quartile cutoffs."""
    q25, q50, q75 = thresholds["q25"], thresholds["q50"], thresholds["q75"]
    if predicted_cnt < q25:
        return (
            "Low Demand",
            COLORS["slate"],
            "Below the 25th percentile of historical training hours. Typical of overnight or adverse-weather windows; suitable for low-disruption maintenance and fleet checks.",
        )
    if predicted_cnt < q50:
        return (
            "Moderate Demand",
            COLORS["secondary"],
            "Between the 25th and 50th percentiles of historical training hours. Steady off-peak usage; standard fleet availability is typically sufficient.",
        )
    if predicted_cnt < q75:
        return (
            "High Demand",
            COLORS["accent"],
            "Between the 50th and 75th percentiles of historical training hours. Elevated daytime or shoulder-peak volume; monitor system-wide availability closely.",
        )
    return (
        "Peak Demand",
        COLORS["coral"],
        "At or above the 75th percentile of historical training hours. Consistent with weekday rush hours or warm weekend afternoons; prioritize maximum active fleet readiness.",
    )


def convert_user_inputs_to_model_dict(
    season: int,
    yr: int,
    mnth: int,
    hr: int,
    weekday: int,
    workingday: int,
    holiday: int,
    weathersit: int,
    temperature_c: float | None,
    feels_like_c: float | None,
    humidity_percent: float | None,
    windspeed_original: float | None,
) -> dict[str, Any]:
    """Validate physical user inputs and convert to the exact 12 normalized model features."""
    required_numeric = {
        "Temperature (°C)": temperature_c,
        "Feels-Like Temperature (°C)": feels_like_c,
        "Humidity (%)": humidity_percent,
        "Windspeed (original units)": windspeed_original,
    }
    missing = [name for name, val in required_numeric.items() if val is None or (isinstance(val, float) and np.isnan(val))]
    if missing:
        raise ValueError(f"Missing required numeric input(s): {', '.join(missing)}.")

    temp_norm = (float(temperature_c) - TEMP_OFFSET) / TEMP_SCALE
    atemp_norm = (float(feels_like_c) - ATEMP_OFFSET) / ATEMP_SCALE
    hum_norm = float(humidity_percent) / HUMIDITY_SCALE
    wind_norm = float(windspeed_original) / WINDSPEED_SCALE

    if not (0.0 <= temp_norm <= 1.0):
        raise ValueError(
            f"Temperature ({temperature_c:.1f} °C) must fall within [-8.0 °C, 39.0 °C] "
            "to match the model's normalized training scale [0, 1]."
        )
    if not (0.0 <= atemp_norm <= 1.0):
        raise ValueError(
            f"Feels-like temperature ({feels_like_c:.1f} °C) must fall within [-16.0 °C, 50.0 °C] "
            "to match the model's normalized training scale [0, 1]."
        )
    if not (0.0 <= hum_norm <= 1.0):
        raise ValueError(f"Humidity ({humidity_percent:.1f}%) must be between 0% and 100%.")
    if not (0.0 <= wind_norm <= 1.0):
        raise ValueError(
            f"Windspeed ({windspeed_original:.1f}) must be between 0.0 and 67.0 original UCI units."
        )

    return {
        "season": int(season),
        "yr": int(yr),
        "mnth": int(mnth),
        "hr": int(hr),
        "holiday": int(holiday),
        "weekday": int(weekday),
        "workingday": int(workingday),
        "weathersit": int(weathersit),
        "temp": float(temp_norm),
        "atemp": float(atemp_norm),
        "hum": float(hum_norm),
        "windspeed": float(wind_norm),
    }


def run_what_if_analysis(
    base_features: dict[str, Any],
    base_temp_c: float,
    base_feels_c: float,
    model: Any,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate weather-condition and temperature-shift what-if comparisons using the saved model."""
    weather_rows = []
    weather_labels = []
    weather_full_labels = []
    for code in (1, 2, 3, 4):
        row = dict(base_features)
        row["weathersit"] = code
        weather_rows.append(row)
        weather_labels.append(WEATHER_SHORT_LABELS[code])
        weather_full_labels.append(f"{code}: {WEATHER_MAP[code]}")

    weather_preds = predict_demand(weather_rows, model=model)
    weather_out = pd.DataFrame({
        "Weather Scenario": weather_labels,
        "Weather Full": weather_full_labels,
        "weathersit": [1, 2, 3, 4],
        "Predicted Rentals": weather_preds["predicted_cnt"].values,
    })

    temp_deltas = [-6.0, -3.0, 0.0, 3.0, 6.0]
    temp_rows = []
    temp_meta = []
    for delta in temp_deltas:
        t_c = float(np.clip(base_temp_c + delta, -8.0, 39.0))
        a_c = float(np.clip(base_feels_c + delta, -16.0, 50.0))
        row = dict(base_features)
        row["temp"] = (t_c - TEMP_OFFSET) / TEMP_SCALE
        row["atemp"] = (a_c - ATEMP_OFFSET) / ATEMP_SCALE
        temp_rows.append(row)
        lbl = "Selected" if delta == 0.0 else f"{delta:+.0f}°C ({t_c:.0f}°C)"
        temp_meta.append((lbl, t_c))

    temp_preds = predict_demand(temp_rows, model=model)
    temp_out = pd.DataFrame({
        "Temperature Scenario": [m[0] for m in temp_meta],
        "Temperature (°C)": [m[1] for m in temp_meta],
        "Predicted Rentals": temp_preds["predicted_cnt"].values,
    })
    return weather_out, temp_out


def apply_standard_layout(
    fig: go.Figure,
    title: str,
    height: int = 395,
    hovermode: str = "x unified",
    legend_bottom: bool = True,
    bottom_margin: int = 84,
    legend_y: float = -0.22,
) -> go.Figure:
    """Apply consistent, clean SaaS Plotly typography, colors, and overlap-free spacing.

    Places horizontal legends below the plot area by default so legends never collide with
    chart titles or facet headers across 1440px, 1280px, and 820px viewports.
    """
    if legend_bottom:
        legend_cfg = dict(
            orientation="h",
            yanchor="top",
            y=legend_y,
            xanchor="center",
            x=0.5,
            title_text="",
            bgcolor="rgba(255,255,255,0.9)",
            font=dict(size=11.5),
        )
        top_margin = 48
        b_margin = bottom_margin
    else:
        legend_cfg = dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            title_text="",
            bgcolor="rgba(255,255,255,0.9)",
            font=dict(size=11.5),
        )
        top_margin = 76
        b_margin = 48

    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family=FONT_FAMILY, size=13.5, color=COLORS["text"]),
            x=0.0,
            xanchor="left",
            y=0.97,
            yanchor="top",
        ),
        font=dict(family=FONT_FAMILY, size=11.5, color=COLORS["text"]),
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=48, r=20, t=top_margin, b=b_margin),
        hovermode=hovermode,
        legend=legend_cfg,
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1", ticks="outside", tickcolor="#CBD5E1", automargin=True)
    fig.update_yaxes(gridcolor=COLORS["grid"], zerolinecolor="#CBD5E1", automargin=True)
    return fig


def prepare_demand_analytics_aggregation(
    filtered_h: pd.DataFrame,
    full_hourly: pd.DataFrame,
) -> dict[str, Any]:
    """Build complete-day or filtered-hour daily/monthly aggregations from filtered hourly data.

    Inspects actual per-date observed hour counts against `full_hourly`:
    - `complete_day`: every retained date includes 100% of its observed hours -> sums hourly `cnt`.
    - `filtered_hour`: at least one retained date lost >= 1 observed hour due to any filter
      (hour range, weather condition, or combined filters) -> uses mean hourly `cnt` across
      matching observations and records exact matched-hour counts per date.
    """
    if filtered_h.empty:
        raise ValueError("Cannot aggregate an empty filtered DataFrame.")

    full_counts = full_hourly.groupby("dteday")["hr"].count()
    filtered_counts = filtered_h.groupby("dteday")["hr"].count()
    aligned_full = full_counts.reindex(filtered_counts.index)

    incomplete_mask = filtered_counts < aligned_full
    incomplete_dates_count = int(incomplete_mask.sum())
    total_dates = int(len(filtered_counts))
    min_matched_hours = int(filtered_counts.min())
    max_matched_hours = int(filtered_counts.max())

    sorted_dates = pd.Series(filtered_counts.index).sort_values()
    is_contiguous_dates = (
        len(sorted_dates) <= 1
        or bool((sorted_dates.diff().dropna() == pd.Timedelta(days=1)).all())
    )

    year_span = format_year_span(sorted(filtered_h["year_label"].unique().tolist()))
    mode = "filtered_hour" if incomplete_dates_count > 0 else "complete_day"

    if mode == "complete_day":
        daily_df = (
            filtered_h.groupby(["dteday", "year_label", "mnth", "season_label"], as_index=False)
            .agg(
                cnt=("cnt", "sum"),
                registered=("registered", "sum"),
                casual=("casual", "sum"),
                matched_hours=("cnt", "count"),
            )
            .sort_values("dteday")
            .reset_index(drop=True)
        )
        rolling_label = "14-Day Rolling Avg" if is_contiguous_dates else "14-Date Rolling Avg (Matching Dates)"
        return {
            "mode": mode,
            "year_span": year_span,
            "is_contiguous_dates": is_contiguous_dates,
            "total_dates": total_dates,
            "incomplete_dates_count": 0,
            "min_matched_hours": min_matched_hours,
            "max_matched_hours": max_matched_hours,
            "daily_df": daily_df,
            "monthly_source_df": daily_df,
            "daily_y_col": "cnt",
            "daily_title": f"Daily Rental Demand ({year_span})",
            "daily_y_label": "Daily Rentals (cnt)",
            "daily_trace_name": "Daily Rentals",
            "daily_rolling_name": rolling_label,
            "monthly_y_col": "cnt",
            "monthly_title": f"Monthly Average Daily Demand ({year_span})",
            "monthly_y_label": "Mean Daily Rentals",
            "monthly_unit_suffix": "rentals/day",
        }

    daily_df = (
        filtered_h.groupby(["dteday", "year_label", "mnth", "season_label"], as_index=False)
        .agg(
            mean_hourly_cnt=("cnt", "mean"),
            matched_hours=("cnt", "count"),
        )
        .sort_values("dteday")
        .reset_index(drop=True)
    )
    return {
        "mode": mode,
        "year_span": year_span,
        "is_contiguous_dates": is_contiguous_dates,
        "total_dates": total_dates,
        "incomplete_dates_count": incomplete_dates_count,
        "min_matched_hours": min_matched_hours,
        "max_matched_hours": max_matched_hours,
        "daily_df": daily_df,
        "monthly_source_df": filtered_h,
        "daily_y_col": "mean_hourly_cnt",
        "daily_title": f"Filtered-Hour Mean Demand ({year_span} — Matching Hours Only)",
        "daily_y_label": "Mean Hourly Rentals (Matching Hours)",
        "daily_trace_name": "Mean Hourly (Matching)",
        "daily_rolling_name": "14-Date Rolling Avg (Matching)",
        "monthly_y_col": "cnt",
        "monthly_title": f"Monthly Mean Hourly ({year_span} — Matching Hours Only)",
        "monthly_y_label": "Mean Hourly Rentals (Matching Hours)",
        "monthly_unit_suffix": "rentals/hr",
    }


def chart_daily_trajectory(
    daily_df: pd.DataFrame,
    y_col: str = "cnt",
    title: str | None = None,
    y_label: str = "Daily Rentals (cnt)",
    trace_name: str = "Daily Rentals",
    rolling_name: str = "14-Day Rolling Avg",
    show_matched_hours: bool = False,
) -> go.Figure:
    """Interactive daily demand over time with rolling average and transparent tooltips."""
    df = daily_df.sort_values("dteday").copy()
    df["rolling_14d"] = df[y_col].rolling(14, min_periods=1, center=True).mean()
    year_span = format_year_span(df["year_label"].unique().tolist()) if "year_label" in df.columns else "2011–2012"
    chart_title = title or f"Daily Bike Rental Demand Over Time ({year_span})"
    val_fmt = ",.1f" if y_col != "cnt" else ",.0f"

    has_hours = show_matched_hours and "matched_hours" in df.columns
    customdata = df[["matched_hours"]].to_numpy() if has_hours else None
    primary_hover = (
        f"%{{x|%Y-%m-%d}}<br>{trace_name}: %{{y:{val_fmt}}}<br>Matched Hours: %{{customdata[0]}}<extra></extra>"
        if has_hours
        else f"%{{x|%Y-%m-%d}}<br>{trace_name}: %{{y:{val_fmt}}}<extra></extra>"
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["dteday"], y=df[y_col], mode="lines", name=trace_name,
            line=dict(color="#93C5D8", width=1.15),
            customdata=customdata,
            hovertemplate=primary_hover,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["dteday"], y=df["rolling_14d"], mode="lines", name=rolling_name,
            line=dict(color=COLORS["primary"], width=2.5),
            hovertemplate=f"%{{x|%Y-%m-%d}}<br>{rolling_name}: %{{y:{val_fmt}}}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text=y_label)
    return apply_standard_layout(fig, chart_title, height=395)


def chart_monthly_demand(
    daily_df: pd.DataFrame,
    y_col: str = "cnt",
    title: str | None = None,
    y_label: str = "Mean Daily Rentals",
    unit_suffix: str = "rentals/day",
) -> go.Figure:
    """Monthly average demand comparing years present in filtered data."""
    grouped = (
        daily_df.groupby(["year_label", "mnth"], as_index=False)[y_col]
        .mean()
        .sort_values(["mnth", "year_label"])
    )
    grouped["Month"] = grouped["mnth"].map(MONTH_NAMES)
    grouped["Year"] = grouped["year_label"].astype(str)
    year_span = format_year_span(grouped["year_label"].unique().tolist())
    chart_title = title or f"Monthly Average Daily Demand ({year_span})"
    val_fmt = ",.1f" if y_col != "cnt" else ",.0f"

    fig = px.bar(
        grouped, x="Month", y=y_col, color="Year", barmode="group",
        category_orders={"Month": [MONTH_NAMES[m] for m in range(1, 13)]},
        color_discrete_map={"2011": COLORS["slate"], "2012": COLORS["secondary"]},
        labels={y_col: y_label},
    )
    fig.update_traces(hovertemplate=f"%{{x}} (%{{fullData.name}}): %{{y:{val_fmt}}} {unit_suffix}<extra></extra>")
    return apply_standard_layout(fig, chart_title, height=395)


def chart_seasonal_demand(hourly_df: pd.DataFrame) -> go.Figure:
    """Mean hourly rentals split by customer segment across seasons."""
    present_seasons = [s for s in SEASON_ORDER if s in hourly_df["season_label"].unique()]
    grp = hourly_df.groupby("season_label")[["registered", "casual", "cnt"]].mean().reindex(present_seasons).reset_index()

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Registered", x=grp["season_label"], y=grp["registered"],
            marker_color=COLORS["primary"],
            hovertemplate="%{x} — Registered: %{y:.1f} rentals/hr<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Casual", x=grp["season_label"], y=grp["casual"],
            marker_color=COLORS["accent"],
            hovertemplate="%{x} — Casual: %{y:.1f} rentals/hr<extra></extra>",
        )
    )
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text="Season")
    fig.update_yaxes(title_text="Mean Hourly Rentals")
    return apply_standard_layout(fig, "Seasonal Demand by Customer Segment", height=395)


def chart_customer_donut(hourly_df: pd.DataFrame) -> go.Figure:
    """Donut chart of registered vs casual total rental contribution."""
    reg_tot = int(hourly_df["registered"].sum())
    cas_tot = int(hourly_df["casual"].sum())

    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Registered Riders", "Casual Riders"],
                values=[reg_tot, cas_tot],
                hole=0.56,
                marker=dict(colors=[COLORS["primary"], COLORS["accent"]]),
                textinfo="percent",
                textfont=dict(size=13, color="#FFFFFF"),
                hovertemplate="%{label}: %{value:,} rentals (%{percent})<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=dict(
            text="Total Rentals by Segment",
            font=dict(family=FONT_FAMILY, size=13.5, color=COLORS["text"]),
            x=0.0, y=0.97, yanchor="top",
        ),
        font=dict(family=FONT_FAMILY, size=11.5, color=COLORS["text"]),
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        height=395,
        margin=dict(l=20, r=20, t=48, b=54),
        legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.5),
    )
    return fig


def chart_monthly_segment_trends(daily_df: pd.DataFrame) -> go.Figure:
    """Chronological monthly mean daily demand trend split by Registered vs. Casual."""
    df = daily_df.copy()
    df["year_month"] = df["dteday"].dt.to_period("M").dt.to_timestamp()
    monthly = df.groupby("year_month", as_index=False)[["registered", "casual"]].mean()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly["year_month"], y=monthly["registered"], mode="lines+markers",
            name="Registered",
            line=dict(color=COLORS["primary"], width=2.5),
            marker=dict(symbol="circle", size=6),
            hovertemplate="%{x|%b %Y} — Registered: %{y:,.0f}/day<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["year_month"], y=monthly["casual"], mode="lines+markers",
            name="Casual",
            line=dict(color=COLORS["coral"], width=2.3, dash="dash"),
            marker=dict(symbol="diamond", size=6),
            hovertemplate="%{x|%b %Y} — Casual: %{y:,.0f}/day<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Month (2011–2012)")
    fig.update_yaxes(title_text="Mean Daily Rentals")
    return apply_standard_layout(fig, "Monthly Daily-Avg Trend by Segment", height=395)


def chart_workingday_hourly(hourly_df: pd.DataFrame) -> go.Figure:
    """Hourly demand profile comparing working days vs non-working days (color + dash + symbol)."""
    grp = hourly_df.groupby(["workingday", "hr"], as_index=False)["cnt"].mean()
    wd = grp[grp["workingday"] == 1]
    nwd = grp[grp["workingday"] == 0]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=wd["hr"], y=wd["cnt"], mode="lines+markers",
            name="Working Day",
            line=dict(color=COLORS["primary"], width=2.5),
            marker=dict(symbol="circle", size=6),
            hovertemplate="Hour %{x:02d}:00 — Working Day: %{y:.1f} rentals/hr<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=nwd["hr"], y=nwd["cnt"], mode="lines+markers",
            name="Non-Working Day",
            line=dict(color=COLORS["coral"], width=2.3, dash="dash"),
            marker=dict(symbol="diamond", size=6),
            hovertemplate="Hour %{x:02d}:00 — Non-Working Day: %{y:.1f} rentals/hr<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Hour of Day (0–23)", dtick=2)
    fig.update_yaxes(title_text="Mean Hourly Rentals")
    return apply_standard_layout(fig, "Hourly Demand: Working vs. Non-Working", height=395)


def chart_hour_weekday_heatmap(hourly_df: pd.DataFrame) -> go.Figure:
    """Interactive Hour × Weekday demand intensity heatmap."""
    present_days = [d for d in WEEKDAY_ORDER if d in hourly_df["weekday_name"].unique()]
    piv = hourly_df.pivot_table(index="weekday_name", columns="hr", values="cnt", aggfunc="mean").reindex(present_days)

    fig = go.Figure(
        data=go.Heatmap(
            z=piv.values,
            x=[f"{h:02d}:00" for h in piv.columns],
            y=piv.index,
            colorscale="YlGnBu",
            colorbar=dict(title="Avg/hr"),
            hovertemplate="Day: %{y}<br>Hour: %{x}<br>Mean Rentals: %{z:.1f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Hour of Day", automargin=True)
    fig.update_yaxes(title_text="Day of Week", autorange="reversed", automargin=True)
    fig.update_layout(
        title=dict(
            text="Hourly Demand Intensity Heatmap (Day of Week × Hour)",
            font=dict(family=FONT_FAMILY, size=13.5, color=COLORS["text"]),
            x=0.0, y=0.97, yanchor="top",
        ),
        font=dict(family=FONT_FAMILY, size=11.5, color=COLORS["text"]),
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        height=405,
        margin=dict(l=48, r=20, t=48, b=48),
    )
    return fig


def chart_weather_scatter_with_bins(
    hourly_df: pd.DataFrame,
    x_col: str,
    x_label: str,
    title: str,
    flag_col: str | None = None,
    flag_label: str | None = None,
    n_bins: int = 18,
) -> go.Figure:
    """Interactive scatter + binned mean curve with optional highlighted anomaly points."""
    sample_df = hourly_df if len(hourly_df) <= 3000 else hourly_df.sample(3000, random_state=42)
    fig = go.Figure()

    if flag_col and flag_col in hourly_df.columns:
        normal_s = sample_df[~sample_df[flag_col]]
        flagged_all = hourly_df[hourly_df[flag_col]]
        fig.add_trace(
            go.Scattergl(
                x=normal_s[x_col], y=normal_s["cnt"], mode="markers",
                name="Observed Sample",
                marker=dict(color=COLORS["secondary"], opacity=0.22, size=5),
                hovertemplate=f"{x_label}: %{{x:.1f}}<br>Rentals: %{{y:,}}<extra></extra>",
            )
        )
        if len(flagged_all) > 0:
            flg_show = flagged_all if len(flagged_all) <= 600 else flagged_all.sample(600, random_state=42)
            fig.add_trace(
                go.Scattergl(
                    x=flg_show[x_col], y=flg_show["cnt"], mode="markers",
                    name=f"{flag_label} (n={len(flagged_all):,})",
                    marker=dict(color=COLORS["danger"], opacity=0.78, size=7, symbol="x"),
                    hovertemplate=f"{flag_label}<br>{x_label}: %{{x:.1f}}<br>Rentals: %{{y:,}}<extra></extra>",
                )
            )
        bin_source = hourly_df[~hourly_df[flag_col]] if flag_col == "flag_zero_humidity" else hourly_df
    else:
        fig.add_trace(
            go.Scattergl(
                x=sample_df[x_col], y=sample_df["cnt"], mode="markers",
                name="Observed Sample",
                marker=dict(color=COLORS["secondary"], opacity=0.22, size=5),
                hovertemplate=f"{x_label}: %{{x:.1f}}<br>Rentals: %{{y:,}}<extra></extra>",
            )
        )
        bin_source = hourly_df

    bins = pd.cut(bin_source[x_col], bins=n_bins)
    binned = bin_source.groupby(bins, observed=False).agg(x_mid=(x_col, "mean"), y_mean=("cnt", "mean"), n=("cnt", "count"))
    binned = binned[binned["n"] >= 15]
    fig.add_trace(
        go.Scatter(
            x=binned["x_mid"], y=binned["y_mean"], mode="lines+markers",
            name="Binned Mean",
            line=dict(color=COLORS["primary"], width=2.8),
            marker=dict(size=6, color=COLORS["accent"], line=dict(width=1, color=COLORS["primary"])),
            hovertemplate=f"{x_label} Bin Mean: %{{x:.1f}}<br>Avg Rentals: %{{y:.1f}}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text=x_label)
    fig.update_yaxes(title_text="Hourly Rentals (cnt)")
    return apply_standard_layout(fig, title, height=405, hovermode="closest", bottom_margin=94)


def chart_weather_categories(hourly_df: pd.DataFrame) -> go.Figure:
    """Weather category average & median hourly demand with explicit sample counts."""
    grp = hourly_df.groupby(["weathersit", "weather_label"], as_index=False).agg(
        hours=("cnt", "count"),
        mean_cnt=("cnt", "mean"),
        median_cnt=("cnt", "median"),
    ).sort_values("weathersit")
    grp["Label"] = [
        f"{r.weathersit}: {r.weather_label.split('/')[0].strip()}<br>(n={r.hours:,})"
        for r in grp.itertuples()
    ]
    bar_cols = [COLORS["mint"], COLORS["secondary"], COLORS["accent"], COLORS["danger"]][: len(grp)]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=grp["Label"], y=grp["mean_cnt"], name="Mean Rentals/hr",
            marker_color=bar_cols,
            text=[f"{v:.1f}" for v in grp["mean_cnt"]], textposition="outside",
            hovertemplate="%{x}<br>Mean: %{y:.1f} rentals/hr<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=grp["Label"], y=grp["median_cnt"], mode="markers",
            name="Median Rentals/hr",
            marker=dict(color=COLORS["primary"], size=10, symbol="diamond"),
            hovertemplate="%{x}<br>Median: %{y:.0f} rentals/hr<extra></extra>",
        )
    )
    fig.update_yaxes(title_text="Hourly Rentals (cnt)", range=[0, grp["mean_cnt"].max() * 1.22])
    return apply_standard_layout(fig, "Mean & Median Demand by Weather Category", height=405, hovermode="closest", bottom_margin=94)


def chart_model_r2_comparison(core_df: pd.DataFrame, selected_name: str) -> go.Figure:
    """Holdout Test R² comparison across the four core modeling approaches."""
    short_map = {
        "Baseline (hr x workingday)": "Baseline<br>(hr × wd)",
        "Linear Regression": "Linear<br>Regression",
        "Random Forest (OHE)": "Random Forest<br>(OHE)",
        "Gradient Boosting (OHE)": "Gradient Boosting<br>(OHE)",
    }
    x_labels = [short_map.get(m, m) for m in core_df["Model"]]
    colors = [COLORS["primary"] if m == selected_name else COLORS["secondary"] for m in core_df["Model"]]
    fig = go.Figure(
        go.Bar(
            x=x_labels,
            y=core_df["Test_R2"],
            customdata=core_df[["Model"]].to_numpy(),
            marker_color=colors,
            text=[f"{v:.4f}" for v in core_df["Test_R2"]],
            textposition="outside",
            hovertemplate="%{customdata[0]}<br>Holdout Test R²: %{y:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(tickangle=0)
    fig.update_yaxes(title_text="Coefficient of Determination (R²)", range=[0, 1.08])
    return apply_standard_layout(fig, "Holdout Test R² (Higher is Better)", height=390, hovermode="closest", bottom_margin=86)


def chart_residual_histogram(residuals: pd.Series) -> go.Figure:
    """Interactive residual distribution histogram with non-overlapping zero and mean reference lines."""
    mean_res = float(residuals.mean())
    fig = go.Figure(
        go.Histogram(
            x=residuals,
            nbinsx=55,
            marker_color=COLORS["secondary"],
            opacity=0.84,
            name="Residuals",
            hovertemplate="Residual Bin: %{x:.1f}<br>Hours: %{y}<extra></extra>",
        )
    )
    fig.add_vline(
        x=0.0, line_dash="dash", line_color=COLORS["danger"], line_width=2,
        annotation_text="Zero (0)", annotation_position="top left",
        annotation_xshift=-6, annotation_font=dict(size=11, color=COLORS["danger"]),
    )
    fig.add_vline(
        x=mean_res, line_color=COLORS["accent"], line_width=2.2,
        annotation_text=f"Mean ({mean_res:+.1f})", annotation_position="top right",
        annotation_xshift=6, annotation_yshift=-16, annotation_font=dict(size=11, color=COLORS["accent"]),
    )
    fig.update_xaxes(title_text="Residual (Actual − Predicted, rentals/hr)")
    fig.update_yaxes(title_text="Frequency (Hours)")
    return apply_standard_layout(fig, "Holdout Residual Distribution (Sep–Dec 2012)", height=385, hovermode="closest", bottom_margin=64)


def chart_chronological_forecast_window(eval_df: pd.DataFrame) -> go.Figure:
    """10-day holdout chronological forecast overlay (Sep 10–19, 2012)."""
    win = eval_df[(eval_df["timestamp"] >= "2012-09-10") & (eval_df["timestamp"] < "2012-09-20")]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=win["timestamp"], y=win["cnt"], mode="lines", name="Actual Demand",
            line=dict(color=COLORS["primary"], width=2.1),
            hovertemplate="%{x|%Y-%m-%d %H:00}<br>Actual: %{y:.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=win["timestamp"], y=win["predicted_cnt"], mode="lines", name="Predicted (GBR)",
            line=dict(color=COLORS["coral"], width=1.9, dash="dash"),
            hovertemplate="%{x|%Y-%m-%d %H:00}<br>Predicted: %{y:.1f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Date (Sep 2012 Holdout)", tickformat="%b %d")
    fig.update_yaxes(title_text="Hourly Rentals (cnt)")
    return apply_standard_layout(fig, "10-Day Forecast Sample (Sep 10–19, 2012)", height=395, bottom_margin=92, legend_y=-0.26)


def chart_error_by_hour(eval_df: pd.DataFrame) -> go.Figure:
    """Mean Absolute Error (MAE) by hour of day split by working day vs non-working day."""
    err_df = eval_df.assign(abs_err=eval_df["residual"].abs())
    grp = err_df.groupby(["workingday", "hr"], as_index=False)["abs_err"].mean()
    wd = grp[grp["workingday"] == 1]
    nwd = grp[grp["workingday"] == 0]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=wd["hr"], y=wd["abs_err"], mode="lines+markers",
            name="Working Day",
            line=dict(color=COLORS["primary"], width=2.5),
            marker=dict(symbol="circle", size=6),
            hovertemplate="Hour %{x:02d}:00 — Working Day MAE: %{y:.1f} rentals/hr<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=nwd["hr"], y=nwd["abs_err"], mode="lines+markers",
            name="Non-Working Day",
            line=dict(color=COLORS["coral"], width=2.3, dash="dash"),
            marker=dict(symbol="diamond", size=6),
            hovertemplate="Hour %{x:02d}:00 — Non-Working Day MAE: %{y:.1f} rentals/hr<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Hour of Day (0–23)", dtick=2)
    fig.update_yaxes(title_text="Mean Absolute Error (rentals/hr)")
    return apply_standard_layout(fig, "Holdout MAE by Hour & Day Type", height=385)


def chart_error_by_weather(eval_df: pd.DataFrame) -> go.Figure:
    """Holdout Mean Absolute Error (MAE) by weather category with test sample counts."""
    err_df = eval_df.assign(abs_err=eval_df["residual"].abs())
    present_w = [w for w in WEATHER_ORDER if w in err_df["weather_label"].unique()]
    grp = err_df.groupby("weather_label", as_index=False).agg(mae=("abs_err", "mean"), n=("abs_err", "count"))
    grp["weather_label"] = pd.Categorical(grp["weather_label"], categories=present_w, ordered=True)
    grp = grp.sort_values("weather_label")
    grp["Label"] = [f"{r.weather_label}<br>(n={r.n:,} hrs)" for r in grp.itertuples()]

    fig = go.Figure(
        go.Bar(
            x=grp["Label"],
            y=grp["mae"],
            marker_color=[COLORS["mint"], COLORS["secondary"], COLORS["accent"]][: len(grp)],
            text=[f"{v:.1f}" for v in grp["mae"]],
            textposition="outside",
            hovertemplate="%{x}<br>Holdout MAE: %{y:.2f} rentals/hr<extra></extra>",
        )
    )
    fig.update_yaxes(title_text="Mean Absolute Error (rentals/hr)", range=[0, grp["mae"].max() * 1.22])
    return apply_standard_layout(fig, "Holdout MAE by Weather (Cat. 4: 0 Test Hrs)", height=385, hovermode="closest", bottom_margin=72)
