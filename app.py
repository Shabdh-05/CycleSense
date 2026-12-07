"""CycleSense — Bike-Sharing Demand Analysis & Forecasting System.

Interactive 8-page Streamlit analytics and forecasting application built on cleaned
UCI Bike Sharing datasets (`data/processed/`), statistical findings (`reports/`),
and the serialized Gradient Boosting pipeline (`models/bike_model.joblib`, `src/prediction.py`).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Ensure project root is importable when launched via `streamlit run app.py`
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard_utils import (
    COLORS,
    MONTH_NAMES,
    SEASON_ORDER,
    SPLIT_TIMESTAMP,
    WEATHER_ORDER,
    WEEKDAY_ORDER,
    apply_standard_layout,
    chart_chronological_forecast_window,
    chart_customer_donut,
    chart_daily_trajectory,
    chart_error_by_hour,
    chart_error_by_weather,
    chart_hour_weekday_heatmap,
    chart_model_r2_comparison,
    chart_monthly_demand,
    chart_monthly_segment_trends,
    chart_residual_histogram,
    chart_seasonal_demand,
    chart_weather_categories,
    chart_weather_scatter_with_bins,
    chart_workingday_hourly,
    check_prediction_input_warnings,
    classify_demand_level,
    compute_training_demand_thresholds,
    convert_user_inputs_to_model_dict,
    get_extreme_days_tables,
    load_cleaned_datasets,
    load_metadata,
    load_model_metrics,
    prepare_demand_analytics_aggregation,
    run_what_if_analysis,
)
from src.prediction import (
    DEFAULT_MODEL_PATH,
    REQUIRED_INPUT_FEATURES,
    load_model,
    predict_demand,
)
from src.preprocessing import SEASON_MAP, WEATHER_MAP, WEEKDAY_MAP, YEAR_MAP

st.set_page_config(
    page_title="CycleSense | Bike-Sharing Demand Analysis & Forecasting System",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean modern SaaS analytics stylesheet aligned with .streamlit/config.toml
st.markdown(
    f"""
    <style>
        html, body, [class*="css"] {{
            font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            color: {COLORS['text']};
        }}
        .main .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1340px;
        }}
        .page-header {{
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid {COLORS['primary']};
            border-radius: 10px;
            padding: 1.15rem 1.45rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }}
        .page-kicker {{
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: {COLORS['secondary']};
            margin-bottom: 0.25rem;
        }}
        .page-header h1 {{
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            color: {COLORS['text']};
            letter-spacing: -0.02em;
            line-height: 1.2;
        }}
        .page-header p {{
            margin: 0.35rem 0 0 0;
            font-size: 0.94rem;
            color: #475569;
            line-height: 1.45;
        }}
        div[data-testid="stMetric"] {{
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid {COLORS['primary']};
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            min-height: 112px;
        }}
        div[data-testid="stMetricLabel"] {{
            font-size: 0.82rem;
            font-weight: 600;
            color: #475569;
        }}
        div[data-testid="stMetricValue"] {{
            font-size: 1.52rem;
            font-weight: 700;
            color: {COLORS['text']};
        }}
        div[data-testid="stAlert"] {{
            overflow: visible !important;
            height: auto !important;
            max-height: none !important;
        }}
        div[data-testid="stAlert"] p,
        div[data-testid="stAlert"] div {{
            overflow-wrap: anywhere;
            word-break: break-word;
            line-height: 1.5;
        }}
        .section-heading {{
            margin-top: 0.65rem;
            margin-bottom: 0.2rem;
            font-size: 1.15rem;
            font-weight: 700;
            color: {COLORS['text']};
            letter-spacing: -0.01em;
        }}
        .section-sub {{
            margin-top: 0;
            margin-bottom: 0.85rem;
            font-size: 0.88rem;
            color: #475569;
            line-height: 1.45;
        }}
        .insight-box {{
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid {COLORS['primary']};
            border-radius: 8px;
            padding: 0.9rem 1.15rem;
            margin-top: 0.45rem;
            margin-bottom: 1.05rem;
            font-size: 0.92rem;
            color: #1E293B;
            line-height: 1.52;
        }}
        .scope-note {{
            background-color: {COLORS['surface']};
            border: 1px solid #CBD5E1;
            border-radius: 8px;
            padding: 0.78rem 1.05rem;
            margin-bottom: 1.05rem;
            font-size: 0.88rem;
            color: #334155;
            line-height: 1.5;
        }}
        .rec-card {{
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid {COLORS['primary']};
            border-radius: 10px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }}
        .rec-card h4 {{
            margin: 0 0 0.7rem 0;
            color: {COLORS['primary']};
            font-size: 1.04rem;
            font-weight: 700;
        }}
        .rec-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.75rem 1.3rem;
        }}
        .rec-item {{
            font-size: 0.9rem;
            color: #1E293B;
            line-height: 1.5;
        }}
        .rec-label {{
            display: block;
            font-size: 0.73rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {COLORS['secondary']};
            margin-bottom: 0.18rem;
        }}
        .pred-card {{
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-top: 4px solid {COLORS['primary']};
            border-radius: 12px;
            padding: 1.4rem 1.5rem;
            text-align: center;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        }}
        .pred-number {{
            font-size: 3.0rem;
            font-weight: 800;
            color: {COLORS['primary']};
            line-height: 1.1;
            margin: 0.3rem 0;
            letter-spacing: -0.02em;
        }}
        .tier-badge {{
            display: inline-block;
            padding: 0.3rem 0.95rem;
            border-radius: 999px;
            color: #FFFFFF;
            font-weight: 700;
            font-size: 0.86rem;
            margin-top: 0.45rem;
        }}
        .sidebar-brand {{
            padding: 0.25rem 0 0.85rem 0;
            border-bottom: 1px solid #CBD5E1;
            margin-bottom: 0.85rem;
        }}
        .sidebar-brand h2 {{
            margin: 0;
            color: {COLORS['primary']};
            font-size: 1.42rem;
            font-weight: 800;
            letter-spacing: -0.02em;
        }}
        .sidebar-brand p {{
            margin: 0.22rem 0 0 0;
            color: #475569;
            font-size: 0.79rem;
            font-weight: 500;
            line-height: 1.35;
        }}
        .sidebar-meta {{
            background-color: #FFFFFF;
            border: 1px solid #DCE5EC;
            border-radius: 8px;
            padding: 0.75rem 0.85rem;
            font-size: 0.8rem;
            color: #334155;
            line-height: 1.55;
        }}
        /* Responsive tablet & narrow-laptop refinements */
        @media (max-width: 960px) {{
            .rec-grid {{
                grid-template-columns: 1fr;
            }}
            /* Wrap 4-column KPI / input rows into clean 2x2 grids */
            [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(4)) {{
                flex-wrap: wrap !important;
                gap: 0.75rem !important;
            }}
            [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(4)) > [data-testid="stColumn"] {{
                flex: 1 1 46% !important;
                min-width: 46% !important;
                width: 46% !important;
            }}
            /* Wrap 3-column filter rows cleanly */
            [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(3)):not(:has(> [data-testid="stColumn"]:nth-child(4))) {{
                flex-wrap: wrap !important;
                gap: 0.75rem !important;
            }}
            [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(3)):not(:has(> [data-testid="stColumn"]:nth-child(4))) > [data-testid="stColumn"] {{
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }}
            /* Stack 2-column chart / content blocks full-width on tablet viewports */
            [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(2)):not(:has(> [data-testid="stColumn"]:nth-child(3))) {{
                flex-wrap: wrap !important;
                gap: 0.9rem !important;
            }}
            [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(2)):not(:has(> [data-testid="stColumn"]:nth-child(3))) > [data-testid="stColumn"] {{
                flex: 1 1 100% !important;
                min-width: 100% !important;
                width: 100% !important;
            }}
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached resource, data, and static-view loaders (zero DataFrame hashing overhead)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading cleaned bike-sharing datasets...")
def get_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_cleaned_datasets()


@st.cache_data(show_spinner=False)
def get_metrics() -> dict[str, Any]:
    return load_model_metrics()


@st.cache_data(show_spinner=False)
def get_feature_metadata() -> dict[str, Any]:
    return load_metadata()


@st.cache_resource(show_spinner="Loading trained CycleSense forecasting pipeline...")
def get_trained_model() -> Any:
    return load_model(DEFAULT_MODEL_PATH)


@st.cache_data(show_spinner=False)
def get_training_thresholds() -> dict[str, float]:
    hourly, _ = get_datasets()
    return compute_training_demand_thresholds(hourly)


@st.cache_data(show_spinner="Evaluating saved model on chronological holdout test slice...")
def get_holdout_predictions() -> pd.DataFrame:
    """Run read-only inference of the saved model once on the Sep–Dec 2012 holdout test set."""
    hourly, _ = get_datasets()
    test_df = (
        hourly[hourly["timestamp"] >= SPLIT_TIMESTAMP]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    model = get_trained_model()
    preds_df = predict_demand(test_df.loc[:, list(REQUIRED_INPUT_FEATURES)], model=model)
    out = test_df[["timestamp", "hr", "workingday", "weather_label", "weekday_name", "cnt"]].copy()
    out["predicted_cnt"] = preds_df["predicted_cnt"].values
    out["residual"] = out["cnt"] - out["predicted_cnt"]
    return out


@st.cache_data(show_spinner=False)
def get_executive_bundle() -> dict[str, Any]:
    """Precompute immutable Executive Overview summaries, tables, and figures once."""
    hourly, daily = get_datasets()
    total_rentals = int(hourly["cnt"].sum())
    avg_daily = float(daily["cnt"].mean())
    avg_hourly = float(hourly["cnt"].mean())
    reg_total = int(hourly["registered"].sum())
    cas_total = int(hourly["casual"].sum())
    reg_pct = float(reg_total / total_rentals * 100.0)
    cas_pct = float(cas_total / total_rentals * 100.0)

    y2011 = int(daily.loc[daily["year_label"] == 2011, "cnt"].sum())
    y2012 = int(daily.loc[daily["year_label"] == 2012, "cnt"].sum())
    yoy_pct = (y2012 / y2011 - 1.0) * 100.0

    hr_mean = hourly.groupby("hr")["cnt"].mean()
    peak_hr = int(hr_mean.idxmax())
    peak_hr_avg = float(hr_mean.max())

    season_daily = daily.groupby("season_label")["cnt"].mean()
    season_hourly = hourly.groupby("season_label")["cnt"].mean()
    best_season = str(season_daily.idxmax())
    best_season_daily = float(season_daily.max())
    winter_daily = float(season_daily["Winter"])

    hr_wd_means = hourly.groupby(["workingday", "hr"])["cnt"].mean()
    nw_peak_hr = int(hr_wd_means.loc[0].idxmax())
    busiest_df, quietest_df = get_extreme_days_tables(daily, top_n=5)

    return {
        "total_rentals": total_rentals,
        "avg_daily": avg_daily,
        "median_daily": float(daily["cnt"].median()),
        "avg_hourly": avg_hourly,
        "reg_pct": reg_pct,
        "cas_pct": cas_pct,
        "cas_total": cas_total,
        "y2011": y2011,
        "y2012": y2012,
        "yoy_pct": yoy_pct,
        "peak_hr": peak_hr,
        "peak_hr_avg": peak_hr_avg,
        "best_season": best_season,
        "best_season_daily": best_season_daily,
        "best_season_hourly": float(season_hourly[best_season]),
        "winter_daily": winter_daily,
        "summer_winter_ratio": best_season_daily / winter_daily,
        "wd_am_peak": float(hr_wd_means.loc[(1, 8)]),
        "wd_pm_peak": float(hr_wd_means.loc[(1, 17)]),
        "nw_peak_hr": nw_peak_hr,
        "nw_peak_val": float(hr_wd_means.loc[(0, nw_peak_hr)]),
        "busiest_df": busiest_df,
        "quietest_df": quietest_df,
        "fig_daily": chart_daily_trajectory(daily),
        "fig_hourly": chart_workingday_hourly(hourly),
        "fig_seasonal": chart_seasonal_demand(hourly),
    }


@st.cache_data(show_spinner=False)
def get_customer_bundle() -> dict[str, Any]:
    """Precompute immutable Customer Insights summaries and figures once."""
    hourly, daily = get_datasets()
    tot_reg = int(hourly["registered"].sum())
    tot_cas = int(hourly["casual"].sum())
    tot_all = tot_reg + tot_cas

    wd_daily = daily.groupby("workingday")[["registered", "casual"]].mean()
    cas_ratio = float(wd_daily.loc[0, "casual"] / wd_daily.loc[1, "casual"])
    reg_ratio = float(wd_daily.loc[1, "registered"] / wd_daily.loc[0, "registered"])
    reg_work_diff = float(wd_daily.loc[1, "registered"] - wd_daily.loc[0, "registered"])

    season_seg_hr = hourly.groupby("season_label")[["registered", "casual"]].mean()
    cas_sw_ratio = float(season_seg_hr.loc["Summer", "casual"] / season_seg_hr.loc["Winter", "casual"])
    reg_sw_ratio = float(season_seg_hr.loc["Summer", "registered"] / season_seg_hr.loc["Winter", "registered"])
    cas_nw_peak_hr = int(hourly.loc[hourly["workingday"] == 0].groupby("hr")["casual"].mean().idxmax())

    # Faceted hourly customer behavior with color + dash + marker encoding and clean bottom legend
    hr_seg = hourly.groupby(["workingday", "hr"], as_index=False)[["registered", "casual"]].mean()
    fig_seg_hr = make_subplots(
        rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06,
        subplot_titles=("Non-Working Day (Weekends & Holidays)", "Working Day (Mon–Fri)"),
    )
    for col_idx, wd_flag in enumerate((0, 1), start=1):
        sub = hr_seg[hr_seg["workingday"] == wd_flag]
        fig_seg_hr.add_trace(
            go.Scatter(
                x=sub["hr"], y=sub["registered"], mode="lines+markers",
                name="Registered", legendgroup="Registered", showlegend=(col_idx == 1),
                line=dict(color=COLORS["primary"], width=2.5),
                marker=dict(symbol="circle", size=5.5),
                hovertemplate="Hour %{x:02d}:00 — Registered: %{y:.1f} rentals/hr<extra></extra>",
            ),
            row=1, col=col_idx,
        )
        fig_seg_hr.add_trace(
            go.Scatter(
                x=sub["hr"], y=sub["casual"], mode="lines+markers",
                name="Casual", legendgroup="Casual", showlegend=(col_idx == 1),
                line=dict(color=COLORS["coral"], width=2.3, dash="dash"),
                marker=dict(symbol="diamond", size=5.5),
                hovertemplate="Hour %{x:02d}:00 — Casual: %{y:.1f} rentals/hr<extra></extra>",
            ),
            row=1, col=col_idx,
        )
    fig_seg_hr.update_xaxes(title_text="Hour of Day (0–23)", dtick=4)
    fig_seg_hr.update_yaxes(title_text="Mean Hourly Rentals", row=1, col=1)
    fig_seg_hr = apply_standard_layout(
        fig_seg_hr, "Hourly Behavior by Segment & Day Type", height=405, bottom_margin=84,
    )
    fig_seg_hr.update_layout(margin=dict(l=48, r=20, t=68, b=84))

    # Weekday comparison (compact horizontal 3-letter ticks so axis title & bottom legend never collide)
    wd_cust = daily.groupby("weekday_name")[["registered", "casual"]].mean().reindex(WEEKDAY_ORDER).reset_index()
    wd_short = [d[:3] for d in wd_cust["weekday_name"]]
    fig_wd = go.Figure()
    fig_wd.add_trace(
        go.Bar(
            name="Registered", x=wd_short, y=wd_cust["registered"],
            customdata=wd_cust[["weekday_name"]].to_numpy(),
            marker_color=COLORS["primary"],
            hovertemplate="%{customdata[0]} — Registered: %{y:,.0f}/day<extra></extra>",
        )
    )
    fig_wd.add_trace(
        go.Bar(
            name="Casual", x=wd_short, y=wd_cust["casual"],
            customdata=wd_cust[["weekday_name"]].to_numpy(),
            marker_color=COLORS["coral"],
            hovertemplate="%{customdata[0]} — Casual: %{y:,.0f}/day<extra></extra>",
        )
    )
    fig_wd.update_layout(barmode="group")
    fig_wd.update_xaxes(title_text="Day of Week", tickangle=0)
    fig_wd.update_yaxes(title_text="Mean Daily Rentals")
    fig_wd = apply_standard_layout(fig_wd, "Mean Daily Rentals by Day of Week", height=395)

    # Seasonal comparison
    s_cust = daily.groupby("season_label")[["registered", "casual"]].mean().reindex(SEASON_ORDER).reset_index()
    fig_sc = go.Figure()
    fig_sc.add_trace(
        go.Bar(
            name="Registered", x=s_cust["season_label"], y=s_cust["registered"],
            marker_color=COLORS["primary"],
            hovertemplate="%{x} — Registered: %{y:,.0f}/day<extra></extra>",
        )
    )
    fig_sc.add_trace(
        go.Bar(
            name="Casual", x=s_cust["season_label"], y=s_cust["casual"],
            marker_color=COLORS["coral"],
            hovertemplate="%{x} — Casual: %{y:,.0f}/day<extra></extra>",
        )
    )
    fig_sc.update_layout(barmode="group")
    fig_sc.update_xaxes(title_text="Season")
    fig_sc.update_yaxes(title_text="Mean Daily Rentals")
    fig_sc = apply_standard_layout(fig_sc, "Seasonal Daily Behavior by Segment", height=395)

    return {
        "tot_reg": tot_reg,
        "tot_cas": tot_cas,
        "tot_all": tot_all,
        "reg_ratio": reg_ratio,
        "cas_ratio": cas_ratio,
        "reg_work_diff": reg_work_diff,
        "cas_sw_ratio": cas_sw_ratio,
        "reg_sw_ratio": reg_sw_ratio,
        "cas_nw_peak_hr": cas_nw_peak_hr,
        "fig_donut": chart_customer_donut(hourly),
        "fig_monthly_seg": chart_monthly_segment_trends(daily),
        "fig_seg_hr": fig_seg_hr,
        "fig_wd": fig_wd,
        "fig_sc": fig_sc,
    }


@st.cache_data(show_spinner=False)
def get_weather_bundle() -> dict[str, Any]:
    """Precompute immutable Weather Impact correlations, summary table, and charts once."""
    hourly, daily = get_datasets()
    r_temp_h = float(hourly["temperature_c"].corr(hourly["cnt"]))
    r_temp_d = float(daily["temperature_c"].corr(daily["cnt"]))
    r_hum_h = float(hourly["humidity_percent"].corr(hourly["cnt"]))
    r_hum_clean = float(
        hourly.loc[~hourly["flag_zero_humidity"], "humidity_percent"].corr(
            hourly.loc[~hourly["flag_zero_humidity"], "cnt"]
        )
    )
    r_wind_h = float(hourly["windspeed_original_units"].corr(hourly["cnt"]))
    r_wind_d = float(daily["windspeed_original_units"].corr(daily["cnt"]))

    w_means = hourly.groupby("weathersit")["cnt"].mean()
    rain_drop_pct = (1.0 - float(w_means.loc[3]) / float(w_means.loc[1])) * 100.0

    wx_tbl = (
        hourly.groupby(["weathersit", "weather_label"], as_index=False)
        .agg(
            hours=("cnt", "count"),
            mean_cnt=("cnt", "mean"),
            median_cnt=("cnt", "median"),
            reg_sum=("registered", "sum"),
            cnt_sum=("cnt", "sum"),
        )
        .sort_values("weathersit")
    )
    wx_tbl["Share (%)"] = wx_tbl["hours"] / len(hourly) * 100.0
    wx_tbl["Registered Share (%)"] = wx_tbl["reg_sum"] / wx_tbl["cnt_sum"] * 100.0
    wx_display = wx_tbl[["weathersit", "weather_label", "hours", "Share (%)", "mean_cnt", "median_cnt", "Registered Share (%)"]].rename(
        columns={
            "weathersit": "Code",
            "weather_label": "Weather Condition",
            "hours": "Observed Hours",
            "mean_cnt": "Mean Rentals/hr",
            "median_cnt": "Median Rentals/hr",
        }
    )

    rain_slice = hourly[hourly["weathersit"] == 3]
    return {
        "r_temp_h": r_temp_h,
        "r_temp_d": r_temp_d,
        "r_hum_h": r_hum_h,
        "r_hum_clean": r_hum_clean,
        "r_wind_h": r_wind_h,
        "r_wind_d": r_wind_d,
        "rain_drop_pct": rain_drop_pct,
        "cold_mean": float(hourly.loc[hourly["temperature_c"] < 0.0, "cnt"].mean()),
        "hot_mean": float(hourly.loc[hourly["temperature_c"] > 30.0, "cnt"].mean()),
        "low_hum_mean": float(hourly.loc[(hourly["humidity_percent"] > 0.0) & (hourly["humidity_percent"] <= 40.0), "cnt"].mean()),
        "high_hum_mean": float(hourly.loc[hourly["humidity_percent"] > 80.0, "cnt"].mean()),
        "rain_hours": int(len(rain_slice)),
        "rain_reg_pct": float(rain_slice["registered"].sum() / rain_slice["cnt"].sum() * 100.0),
        "wx_display": wx_display,
        "fig_cat": chart_weather_categories(hourly),
        "fig_temp": chart_weather_scatter_with_bins(
            hourly, "temperature_c", "Ambient Temperature (°C)",
            f"Temperature (°C) vs. Hourly Rentals (r = {r_temp_h:+.3f})",
        ),
        "fig_hum": chart_weather_scatter_with_bins(
            hourly, "humidity_percent", "Relative Humidity (%)",
            f"Humidity (%) vs. Hourly Rentals (r = {r_hum_h:+.3f})",
            flag_col="flag_zero_humidity", flag_label="0% Hum Flag",
        ),
        "fig_wind": chart_weather_scatter_with_bins(
            hourly, "windspeed_original_units", "Windspeed (Original UCI Units)",
            f"Windspeed vs. Hourly Rentals (r = {r_wind_h:+.3f})",
            flag_col="flag_zero_windspeed", flag_label="Zero-Wind Flag",
        ),
    }


@st.cache_data(show_spinner="Building Model Performance diagnostic suite...")
def get_model_performance_bundle() -> dict[str, Any]:
    """Precompute immutable Model Performance tables and 10 diagnostic figures once."""
    metrics = get_metrics()
    eval_df = get_holdout_predictions()

    selected_name = metrics["selected_model"]
    holdout_df = pd.DataFrame(metrics["holdout_comparison"])
    core_order = ["Baseline (hr x workingday)", "Linear Regression", "Random Forest (OHE)", "Gradient Boosting (OHE)"]
    core_df = holdout_df[holdout_df["Model"].isin(core_order)].set_index("Model").reindex(core_order).reset_index()

    best_row = holdout_df[holdout_df["Model"] == selected_name].iloc[0].to_dict()
    base_row = holdout_df[holdout_df["Model"] == "Baseline (hr x workingday)"].iloc[0].to_dict()
    rf_row = holdout_df[holdout_df["Model"] == "Random Forest (OHE)"].iloc[0].to_dict()
    rmse_reduction = (1.0 - float(best_row["Test_RMSE"]) / float(base_row["Test_RMSE"])) * 100.0
    cv_models = metrics["time_series_cv"]["model_results"]
    cv_best = cv_models[selected_name]

    display_core = core_df[["Model", "Train_MAE", "Train_RMSE", "Train_R2", "Test_MAE", "Test_RMSE", "Test_R2"]].copy()
    display_core["5-Fold CV RMSE"] = [cv_models[m]["mean_rmse"] for m in display_core["Model"]]
    display_core["5-Fold CV R²"] = [cv_models[m]["mean_r2"] for m in display_core["Model"]]
    display_core.columns = [
        "Model", "Train MAE", "Train RMSE", "Train R²",
        "Test MAE", "Test RMSE", "Test R²", "5-Fold CV RMSE", "5-Fold CV R²",
    ]

    # MAE & RMSE comparison bar chart (clean two-line horizontal labels so legend never collides)
    short_model_map = {
        "Baseline (hr x workingday)": "Baseline<br>(hr × wd)",
        "Linear Regression": "Linear<br>Regression",
        "Random Forest (OHE)": "Random Forest<br>(OHE)",
        "Gradient Boosting (OHE)": "Gradient Boosting<br>(OHE)",
    }
    x_models = [short_model_map.get(m, m) for m in core_df["Model"]]
    fig_comp = go.Figure()
    fig_comp.add_trace(
        go.Bar(
            name="Test MAE", x=x_models, y=core_df["Test_MAE"],
            customdata=core_df[["Model"]].to_numpy(),
            marker_color=COLORS["secondary"],
            text=[f"{v:.1f}" for v in core_df["Test_MAE"]], textposition="outside",
            hovertemplate="%{customdata[0]}<br>Test MAE: %{y:.2f} rentals/hr<extra></extra>",
        )
    )
    fig_comp.add_trace(
        go.Bar(
            name="Test RMSE", x=x_models, y=core_df["Test_RMSE"],
            customdata=core_df[["Model"]].to_numpy(),
            marker_color=COLORS["primary"],
            text=[f"{v:.1f}" for v in core_df["Test_RMSE"]], textposition="outside",
            hovertemplate="%{customdata[0]}<br>Test RMSE: %{y:.2f} rentals/hr<extra></extra>",
        )
    )
    fig_comp.update_layout(barmode="group")
    fig_comp.update_xaxes(tickangle=0)
    fig_comp.update_yaxes(title_text="Error (rentals / hour)", range=[0, float(core_df["Test_RMSE"].max()) * 1.18])
    fig_comp = apply_standard_layout(fig_comp, "Holdout Error: MAE & RMSE (Lower is Better)", height=390, hovermode="closest", bottom_margin=92, legend_y=-0.26)

    # 5-fold TimeSeriesSplit CV trajectory (distinct line dashes & marker symbols + color)
    fig_cv = go.Figure()
    fold_labels = [f"Fold {i}" for i in range(1, 6)]
    cv_styles = {
        "Baseline (hr x workingday)": (COLORS["slate"], "dot", "square", 1.8),
        "Linear Regression": (COLORS["secondary"], "dashdot", "triangle-up", 1.9),
        "Random Forest (OHE)": (COLORS["mint"], "dash", "diamond", 2.0),
        "Gradient Boosting (OHE)": (COLORS["primary"], "solid", "circle", 2.8),
    }
    for m_name in core_order:
        col_hex, dash_style, sym, lw = cv_styles[m_name]
        fig_cv.add_trace(
            go.Scatter(
                x=fold_labels,
                y=cv_models[m_name]["fold_rmse"],
                mode="lines+markers",
                name=m_name,
                line=dict(color=col_hex, width=lw, dash=dash_style),
                marker=dict(symbol=sym, size=7),
                hovertemplate=f"{m_name} — %{{x}}: %{{y:.2f}} RMSE<extra></extra>",
            )
        )
    fig_cv.update_xaxes(title_text="Expanding-Window CV Fold")
    fig_cv.update_yaxes(title_text="Validation RMSE (rentals / hour)")
    fig_cv = apply_standard_layout(fig_cv, "5-Fold TimeSeriesSplit CV RMSE (Lower is Better)", height=375)

    # Actual vs Predicted & Residuals vs Predicted
    ts_str = eval_df["timestamp"].dt.strftime("%Y-%m-%d %H:00")
    custom_diag = np.column_stack([ts_str.values, eval_df["cnt"].values, eval_df["predicted_cnt"].values, eval_df["residual"].values])

    max_axis = float(max(eval_df["cnt"].max(), eval_df["predicted_cnt"].max())) + 30.0
    fig_avp = go.Figure()
    fig_avp.add_trace(
        go.Scattergl(
            x=eval_df["cnt"], y=eval_df["predicted_cnt"], mode="markers",
            name="Holdout Hours (n=2,888)",
            marker=dict(color=COLORS["secondary"], opacity=0.35, size=5),
            customdata=custom_diag,
            hovertemplate=(
                "Timestamp: %{customdata[0]}<br>"
                "Actual: %{customdata[1]:.0f} rentals/hr<br>"
                "Predicted: %{customdata[2]:.1f} rentals/hr<br>"
                "Residual (Act−Pred): %{customdata[3]:+.1f}<extra></extra>"
            ),
        )
    )
    fig_avp.add_trace(
        go.Scatter(
            x=[0, max_axis], y=[0, max_axis], mode="lines",
            name="Perfect Fit (y = x)", line=dict(color=COLORS["danger"], dash="dash", width=2),
            hoverinfo="skip",
        )
    )
    fig_avp.update_xaxes(title_text="Actual Hourly Rentals (cnt)", range=[0, max_axis])
    fig_avp.update_yaxes(title_text="Predicted Hourly Rentals", range=[0, max_axis])
    fig_avp = apply_standard_layout(fig_avp, "Actual vs. Predicted (Sep–Dec 2012)", height=395, hovermode="closest")

    fig_res = go.Figure()
    fig_res.add_trace(
        go.Scattergl(
            x=eval_df["predicted_cnt"], y=eval_df["residual"], mode="markers",
            name="Holdout Residuals",
            marker=dict(color=COLORS["primary"], opacity=0.32, size=5),
            customdata=custom_diag,
            hovertemplate=(
                "Timestamp: %{customdata[0]}<br>"
                "Actual: %{customdata[1]:.0f} rentals/hr<br>"
                "Predicted: %{customdata[2]:.1f} rentals/hr<br>"
                "Residual (Act−Pred): %{customdata[3]:+.1f}<extra></extra>"
            ),
        )
    )
    fig_res.add_hline(y=0.0, line_dash="dash", line_color=COLORS["danger"], line_width=2)
    fig_res.update_xaxes(title_text="Predicted Hourly Rentals")
    fig_res.update_yaxes(title_text="Residual (Actual − Predicted)")
    fig_res = apply_standard_layout(fig_res, "Residuals vs. Predicted Hourly Rentals", height=385, hovermode="closest", bottom_margin=64)

    res_series = eval_df["residual"]
    abs_err = res_series.abs()
    q25_r, q75_r = float(res_series.quantile(0.25)), float(res_series.quantile(0.75))
    res_summary_df = pd.DataFrame(
        [
            ("Mean Residual (Bias)", f"{res_series.mean():+.2f} rentals/hr", "Positive mean indicates modest under-prediction during late-2012 growth."),
            ("Median Residual", f"{res_series.median():+.2f} rentals/hr", "Closer to zero than mean, reflecting high-peak right skew."),
            ("Residual Std. Deviation", f"{res_series.std():.2f} rentals/hr", "Spread of out-of-sample forecast errors across 2,888 hours."),
            ("Interquartile Range (IQR)", f"{q75_r - q25_r:.2f} rentals/hr", f"Middle 50% of errors fall between {q25_r:+.1f} and {q75_r:+.1f} rentals/hr."),
            ("5th / 95th Percentiles", f"{res_series.quantile(0.05):+.1f} / {res_series.quantile(0.95):+.1f}", "90% of hourly holdout errors lie within this interval."),
            ("Hours Within ±50 Rentals", f"{(abs_err <= 50.0).mean() * 100.0:.1f}%", f"{int((abs_err <= 50.0).sum()):,} of {len(eval_df):,} test hours."),
            ("Hours Within ±100 Rentals", f"{(abs_err <= 100.0).mean() * 100.0:.1f}%", f"{int((abs_err <= 100.0).sum()):,} of {len(eval_df):,} test hours."),
        ],
        columns=["Diagnostic Metric", "Holdout Value", "Interpretation"],
    )

    perm_df = pd.DataFrame(metrics["test_permutation_importance_rmse"]).sort_values("rmse_increase_mean", ascending=True)
    fig_imp = go.Figure(
        go.Bar(
            x=perm_df["rmse_increase_mean"],
            y=perm_df["feature"],
            orientation="h",
            error_x=dict(type="data", array=perm_df["rmse_increase_std"], visible=True),
            marker_color=COLORS["primary"],
            text=[f"+{v:.1f}" for v in perm_df["rmse_increase_mean"]],
            textposition="outside",
            hovertemplate="Feature: %{y}<br>Mean RMSE Increase: +%{x:.2f} rentals/hr<extra></extra>",
        )
    )
    fig_imp.update_xaxes(
        title_text="Holdout Test RMSE Increase When Shuffled (rentals / hour)",
        range=[0, float(perm_df["rmse_increase_mean"].max()) * 1.16],
    )
    fig_imp.update_yaxes(title_text="Input Feature")
    fig_imp = apply_standard_layout(fig_imp, "Held-Out Test Permutation Importance (10 Repeats)", height=420, hovermode="closest", bottom_margin=58)

    top_err = eval_df.assign(abs_error=eval_df["residual"].abs()).nlargest(10, "abs_error").copy()
    top_err["Timestamp"] = top_err["timestamp"].dt.strftime("%Y-%m-%d %H:00")
    top_err["Day Type"] = top_err["workingday"].map({1: "Working Day", 0: "Non-Working Day"})
    top_err_disp = top_err[["Timestamp", "weekday_name", "Day Type", "weather_label", "cnt", "predicted_cnt", "residual", "abs_error"]].rename(
        columns={
            "weekday_name": "Weekday",
            "weather_label": "Weather",
            "cnt": "Actual",
            "predicted_cnt": "Predicted",
            "residual": "Residual (Act−Pred)",
            "abs_error": "Abs Error",
        }
    )

    return {
        "selected_name": selected_name,
        "best_row": best_row,
        "base_row": base_row,
        "rf_row": rf_row,
        "rmse_reduction": rmse_reduction,
        "cv_best": cv_best,
        "display_core": display_core,
        "holdout_df": holdout_df,
        "res_summary_df": res_summary_df,
        "top_err_disp": top_err_disp,
        "fig_comp": fig_comp,
        "fig_r2": chart_model_r2_comparison(core_df, selected_name),
        "fig_cv": fig_cv,
        "fig_avp": fig_avp,
        "fig_window": chart_chronological_forecast_window(eval_df),
        "fig_hist": chart_residual_histogram(eval_df["residual"]),
        "fig_res": fig_res,
        "fig_imp": fig_imp,
        "fig_err_hr": chart_error_by_hour(eval_df),
        "fig_err_wx": chart_error_by_weather(eval_df),
    }


def render_page_header(title: str, subtitle: str, kicker: str = "CycleSense Analytics") -> None:
    st.markdown(
        f"""
        <div class="page-header">
            <div class="page-kicker">{kicker}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(title: str, subtitle: str | None = None) -> None:
    st.markdown(f'<div class="section-heading">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<p class="section-sub">{subtitle}</p>', unsafe_allow_html=True)


def render_insight(text: str) -> None:
    st.markdown(f'<div class="insight-box">{text}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page 1: Executive Overview
# ---------------------------------------------------------------------------
def page_executive_overview() -> None:
    render_page_header(
        "Executive Overview",
        "System-wide historical ridership summary, temporal demand cycles, and extreme-day benchmarks (Washington, D.C., 2011–2012).",
        kicker="CycleSense — Bike-Sharing Demand Analysis & Forecasting System",
    )

    st.markdown(
        '<div class="scope-note">'
        "<strong>What This Dashboard Measures:</strong> All KPIs and historical visualizations aggregate "
        "<strong>system-wide Capital Bikeshare trip counts (<code>cnt = casual + registered</code>)</strong> across "
        "<strong>17,379 observed hours</strong> and <strong>731 calendar days</strong> (2011–2012) from the UCI Bike Sharing Dataset. "
        "Use the sidebar to explore interactive slices, rider segments, meteorological relationships, live scenario forecasting, and holdout diagnostics."
        "</div>",
        unsafe_allow_html=True,
    )

    b = get_executive_bundle()

    # 4 Clean Executive KPIs (directional arrow ONLY on YoY growth; neutral styling on reference stats)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Rentals (2011–2012)", f"{b['total_rentals']:,}", f"+{b['yoy_pct']:.1f}% YoY in 2012", delta_color="normal")
    k2.metric("Average Daily Rentals", f"{b['avg_daily']:,.0f}", f"Median: {b['median_daily']:,.0f}/day", delta_color="off")
    k3.metric("Average Hourly Rentals", f"{b['avg_hourly']:.1f}", f"Peak {b['peak_hr']:02d}:00 ({b['peak_hr_avg']:.0f}/hr)", delta_color="off")
    k4.metric("Registered Rider Share", f"{b['reg_pct']:.1f}%", f"Casual: {b['cas_pct']:.1f}% ({b['cas_total']:,})", delta_color="off")

    st.markdown("---")

    render_section_heading(
        "Overall Rental Demand Trajectory",
        "Daily system-wide ridership and 14-day centered rolling average across the 24-month historical window.",
    )
    st.plotly_chart(b["fig_daily"], width="stretch")

    col_hr, col_seas = st.columns(2)
    with col_hr:
        st.plotly_chart(b["fig_hourly"], width="stretch")
    with col_seas:
        st.plotly_chart(b["fig_seasonal"], width="stretch")

    render_insight(
        f"<strong>Executive Demand Summary:</strong> System-wide volume expanded <strong>+{b['yoy_pct']:.1f}%</strong> from 2011 "
        f"({b['y2011'] / 1e6:.2f}M rides) to 2012 ({b['y2012'] / 1e6:.2f}M rides), anchored by registered riders "
        f"(<strong>{b['reg_pct']:.1f}%</strong> of total trips). Demand follows two distinct intraday regimes — "
        f"bimodal weekday commute surges at <strong>08:00</strong> ({b['wd_am_peak']:.1f}/hr) and <strong>17:00</strong> "
        f"({b['wd_pm_peak']:.1f}/hr) versus a broad non-working-day midday peak around <strong>{b['nw_peak_hr']:02d}:00</strong> "
        f"({b['nw_peak_val']:.1f}/hr). Seasonally, <strong>{b['best_season']}</strong> averages <strong>{b['best_season_daily']:,.0f} rentals/day</strong> "
        f"({b['best_season_hourly']:.1f}/hr) — <strong>{b['summer_winter_ratio']:.2f}×</strong> Winter's "
        f"<strong>{b['winter_daily']:,.0f}/day</strong> (Kruskal–Wallis <code>p = 4.11×10⁻⁵⁴</code>)."
    )

    # Full-width stacked Busiest & Quietest Days tables (zero clipped columns at all desktop/laptop widths)
    st.markdown("---")
    render_section_heading(
        "Busiest & Quietest Days Analysis",
        "Historical calendar extremes computed directly from the 731-day cleaned daily dataset (<code>bikes_daily_clean.csv</code>).",
    )
    busiest_df, quietest_df = b["busiest_df"], b["quietest_df"]
    table_fmt = {"Temp (°C)": "{:.1f}", "Casual": "{:,}", "Registered": "{:,}", "Total Rentals": "{:,}"}

    st.markdown("**Top 5 Busiest Days**")
    st.dataframe(busiest_df.style.format(table_fmt), width="stretch", hide_index=True)

    st.markdown("**Top 5 Quietest Days**")
    st.dataframe(quietest_df.style.format(table_fmt), width="stretch", hide_index=True)

    top_day = busiest_df.iloc[0]
    low_day = quietest_df.iloc[0]
    busiest_sat_count = int((busiest_df["Weekday"] == "Saturday").sum())
    busiest_temp_min, busiest_temp_max = float(busiest_df["Temp (°C)"].min()), float(busiest_df["Temp (°C)"].max())
    quietest_temp_max = float(quietest_df["Temp (°C)"].max())
    quietest_rain_count = int((quietest_df["Weather"] == "Light Rain / Snow").sum())

    render_insight(
        f"<strong>Extreme-Day Interpretation:</strong> The single busiest date was <strong>{top_day['Date']}</strong> "
        f"({top_day['Weekday']}, {top_day['Season']}, {top_day['Weather']}, {top_day['Temp (°C)']:.1f} °C) with "
        f"<strong>{int(top_day['Total Rentals']):,} rentals</strong> ({int(top_day['Casual']):,} casual + {int(top_day['Registered']):,} registered). "
        f"All five peak days occurred in 2012 under mild temperatures (<strong>{busiest_temp_min:.1f}–{busiest_temp_max:.1f} °C</strong>), "
        f"with <strong>{busiest_sat_count} of 5 falling on Saturdays</strong> where high casual leisure ridership compounds strong member usage. "
        f"Conversely, the quietest date was <strong>{low_day['Date']}</strong> (<strong>{int(low_day['Total Rentals']):,} rentals</strong>), "
        f"explicitly documented in the UCI dataset notes as <strong>Hurricane Sandy</strong>. The remaining four quietest days "
        f"all occurred in Winter under cold temperatures (≤ {quietest_temp_max:.1f} °C), with <strong>{quietest_rain_count} of the 5 quietest dates</strong> "
        "experiencing Light Rain / Snow."
    )


# ---------------------------------------------------------------------------
# Page 2: Demand Analytics
# ---------------------------------------------------------------------------
def page_demand_analytics(hourly: pd.DataFrame) -> None:
    render_page_header(
        "Demand Analytics",
        "Explore interactive temporal and meteorological slices with automatic complete-day vs. filtered-hour aggregation safeguards.",
        kicker="Interactive Exploration",
    )

    with st.expander("Interactive Data Filters", expanded=True):
        f1, f2, f3 = st.columns(3)
        sel_years = f1.multiselect("Year", options=[2011, 2012], default=[2011, 2012])
        sel_seasons = f2.multiselect("Season", options=SEASON_ORDER, default=SEASON_ORDER)
        sel_months = f3.multiselect(
            "Month",
            options=list(range(1, 13)),
            default=list(range(1, 13)),
            format_func=lambda m: MONTH_NAMES[m],
        )

        f4, f5, f6 = st.columns(3)
        sel_weekdays = f4.multiselect("Weekday", options=WEEKDAY_ORDER, default=WEEKDAY_ORDER)
        sel_workday = f5.multiselect(
            "Working Day Status",
            options=[1, 0],
            default=[1, 0],
            format_func=lambda v: "Working Day" if v == 1 else "Non-Working Day",
        )
        sel_weather = f6.multiselect("Weather Condition", options=WEATHER_ORDER, default=WEATHER_ORDER)

        sel_hour_range = st.slider(
            "Hour of Day Range (0–23)",
            min_value=0,
            max_value=23,
            value=(0, 23),
            help="Selecting a subset of hours activates Filtered-Hour Mode so partial days are never displayed as complete daily totals.",
        )

    if not (sel_years and sel_seasons and sel_months and sel_weekdays and sel_workday and sel_weather):
        st.warning("Select at least one option in every filter category above to view demand analytics.")
        return

    filtered_h = hourly[
        hourly["year_label"].isin(sel_years)
        & hourly["season_label"].isin(sel_seasons)
        & hourly["mnth"].isin(sel_months)
        & hourly["weekday_name"].isin(sel_weekdays)
        & hourly["workingday"].isin(sel_workday)
        & hourly["weather_label"].isin(sel_weather)
        & hourly["hr"].between(sel_hour_range[0], sel_hour_range[1])
    ].copy()

    if filtered_h.empty:
        st.warning("No hourly records match the selected filter combination. Broaden at least one filter above.")
        return

    agg = prepare_demand_analytics_aggregation(filtered_h, hourly)
    year_span = agg["year_span"]
    is_filtered_hour_mode = agg["mode"] == "filtered_hour"
    hr_means = filtered_h.groupby("hr")["cnt"].mean()
    peak_hr_val = int(hr_means.idxmax())
    peak_hr_avg = float(hr_means.max())

    # 4 live filtered KPIs with uniform height and neutral informational subtitles
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Filtered Hours", f"{len(filtered_h):,}", f"{len(filtered_h)/len(hourly)*100:.1f}% of dataset", delta_color="off")
    k2.metric("Filtered Total Rentals", f"{int(filtered_h['cnt'].sum()):,}", f"{agg['total_dates']:,} retained dates", delta_color="off")
    k3.metric("Filtered Mean Hourly", f"{filtered_h['cnt'].mean():.1f}", f"Median: {filtered_h['cnt'].median():.0f}/hr", delta_color="off")
    k4.metric("Filtered Peak Hour", f"{peak_hr_val:02d}:00", f"{peak_hr_avg:.1f} avg/hr", delta_color="off")

    if is_filtered_hour_mode:
        st.info(
            f"**Filtered-Hour Aggregation Mode Active:** Your active filters exclude one or more observed hours on "
            f"**{agg['incomplete_dates_count']:,} of {agg['total_dates']:,} retained dates** "
            f"(matching hours per date range from **{agg['min_matched_hours']} to {agg['max_matched_hours']}**). "
            "To avoid presenting partial-day sums as complete daily totals, the date trend and monthly comparison "
            "charts below display **mean hourly rentals across matching observations**."
        )

    st.markdown("---")

    daily_fig = chart_daily_trajectory(
        agg["daily_df"],
        y_col=agg["daily_y_col"],
        title=agg["daily_title"],
        y_label=agg["daily_y_label"],
        trace_name=agg["daily_trace_name"],
        rolling_name=agg["daily_rolling_name"],
        show_matched_hours=is_filtered_hour_mode,
    )
    monthly_fig = chart_monthly_demand(
        agg["monthly_source_df"],
        y_col=agg["monthly_y_col"],
        title=agg["monthly_title"],
        y_label=agg["monthly_y_label"],
        unit_suffix=agg["monthly_unit_suffix"],
    )

    c1, c2 = st.columns(2)
    with c1:
        hr_grp = filtered_h.groupby("hr", as_index=False).agg(mean_cnt=("cnt", "mean"), median_cnt=("cnt", "median"))
        fig_hr = go.Figure()
        fig_hr.add_trace(
            go.Scatter(
                x=hr_grp["hr"], y=hr_grp["mean_cnt"], mode="lines+markers", name="Mean",
                line=dict(color=COLORS["primary"], width=2.5),
                marker=dict(symbol="circle", size=6),
                hovertemplate="Hour %{x:02d}:00 — Mean: %{y:.1f} rentals/hr<extra></extra>",
            )
        )
        fig_hr.add_trace(
            go.Scatter(
                x=hr_grp["hr"], y=hr_grp["median_cnt"], mode="lines+markers", name="Median",
                line=dict(color=COLORS["accent"], width=2.1, dash="dash"),
                marker=dict(symbol="diamond", size=6),
                hovertemplate="Hour %{x:02d}:00 — Median: %{y:.1f} rentals/hr<extra></extra>",
            )
        )
        fig_hr.update_xaxes(title_text="Hour of Day (0–23)", dtick=2)
        fig_hr.update_yaxes(title_text="Hourly Rentals (cnt)")
        st.plotly_chart(apply_standard_layout(fig_hr, f"Filtered Hourly Profile ({year_span})", height=395), width="stretch")

    with c2:
        st.plotly_chart(daily_fig, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(monthly_fig, width="stretch")
    with c4:
        st.plotly_chart(chart_seasonal_demand(filtered_h), width="stretch")

    st.plotly_chart(chart_hour_weekday_heatmap(filtered_h), width="stretch")
    st.caption(
        "Methodology Note: Hourly metrics reflect observed intervals only; the 165 missing historical timestamps in the UCI dataset are preserved without synthetic imputation. "
        + (
            f"Filtered-hour mode: {agg['incomplete_dates_count']:,}/{agg['total_dates']:,} dates have partial observed hours "
            f"({agg['min_matched_hours']}–{agg['max_matched_hours']} matched hrs/date); daily and monthly charts show matching-hour mean rentals rather than complete daily totals."
            if is_filtered_hour_mode
            else f"Complete-day mode: all {agg['total_dates']:,} retained dates include 100% of their observed hours; daily and monthly charts show complete daily totals."
        )
    )


# ---------------------------------------------------------------------------
# Page 3: Customer Insights
# ---------------------------------------------------------------------------
def page_customer_insights() -> None:
    render_page_header(
        "Customer Insights",
        "Segment comparison contrasting registered commuters and casual leisure riders across time, day type, and season.",
        kicker="Behavioral Segmentation",
    )

    b = get_customer_bundle()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registered Rentals", f"{b['tot_reg']:,}", f"{b['tot_reg']/b['tot_all']*100:.2f}% share", delta_color="off")
    c2.metric("Casual Rentals", f"{b['tot_cas']:,}", f"{b['tot_cas']/b['tot_all']*100:.2f}% share", delta_color="off")
    c3.metric("Registered Workday Lift", f"{b['reg_ratio']:.2f}×", "Cliff's δ = +0.380 (Medium)", delta_color="off")
    c4.metric("Casual Non-Workday Lift", f"{b['cas_ratio']:.2f}×", "Cliff's δ = -0.515 (Large)", delta_color="off")
    st.caption("Effect-size guide: Cliff's δ ranges from −1 to +1 and measures non-parametric separation between working and non-working days (|δ| ≥ 0.33 medium, ≥ 0.474 large).")

    st.markdown("---")

    col_d, col_tr = st.columns([1.0, 1.65])
    with col_d:
        st.plotly_chart(b["fig_donut"], width="stretch")
    with col_tr:
        st.plotly_chart(b["fig_monthly_seg"], width="stretch")

    st.plotly_chart(b["fig_seg_hr"], width="stretch")

    col_w, col_s = st.columns(2)
    with col_w:
        st.plotly_chart(b["fig_wd"], width="stretch")
    with col_s:
        st.plotly_chart(b["fig_sc"], width="stretch")

    render_insight(
        "<strong>Segment Divergence Explains Aggregate Day-Type Parity:</strong> Hypothesis testing on aggregate daily rentals "
        "(<code>cnt</code>) found no statistically significant difference between working and non-working days "
        "(Mann–Whitney <code>p = 0.1186</code>, negligible <code>δ = +0.072</code>) because opposite rider behaviors offset one another. "
        f"<strong>Registered riders</strong> log <strong>+{b['reg_work_diff']:,.0f} more rides/day</strong> on working days "
        "(<code>p = 1.41×10⁻¹⁶</code>, peaking at <code>08:00</code> and <code>17:00</code>), whereas "
        f"<strong>Casual riders</strong> ride <strong>{b['cas_ratio']:.2f}× more</strong> on non-working days "
        f"(<code>p = 3.79×10⁻²⁹</code>, peaking around <code>{b['cas_nw_peak_hr']:02d}:00</code>) and expand "
        f"<strong>{b['cas_sw_ratio']:.2f}×</strong> from Winter to Summer (compared to {b['reg_sw_ratio']:.2f}× for registered riders)."
    )


# ---------------------------------------------------------------------------
# Page 4: Weather Impact
# ---------------------------------------------------------------------------
def page_weather_impact() -> None:
    render_page_header(
        "Weather Impact Analysis",
        "Observed associations between bike-sharing demand and weather category, temperature, humidity, and windspeed.",
        kicker="Meteorological Sensitivity",
    )

    b = get_weather_bundle()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Temp ↔ Demand (r)", f"{b['r_temp_h']:+.3f}", f"Daily r = {b['r_temp_d']:+.3f}", delta_color="off")
    c2.metric("Humidity ↔ Demand (r)", f"{b['r_hum_h']:+.3f}", f"Excl. 0% flag: {b['r_hum_clean']:+.3f}", delta_color="off")
    c3.metric("Windspeed ↔ Demand (r)", f"{b['r_wind_h']:+.3f}", f"Daily r = {b['r_wind_d']:+.3f}", delta_color="off")
    c4.metric("Light Rain/Snow Drop", f"-{b['rain_drop_pct']:.1f}%", "vs. Clear / Few Clouds", delta_color="off")

    st.info(
        "**Statistical Interpretation & Rare-Category Caveat:** Reported correlations (Pearson *r*, range −1 to +1) represent "
        "**observed associations only, not causal proof**, because temperature, humidity, and wind co-vary with time of day and season. "
        "**Weather Category 4** (*Heavy Rain / Ice Pellets / Snow and Fog*) contains **only 3 hourly observations** "
        "(0 daily rows) across the entire 2-year dataset and is statistically unreliable on its own. "
        "The **22 zero-humidity records on 2011-03-10** (`flag_zero_humidity`) and **2,180 zero-windspeed records** "
        "(`flag_zero_windspeed`) are preserved unaltered and explicitly flagged in the plots below."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(b["fig_cat"], width="stretch")
    with col2:
        st.plotly_chart(b["fig_temp"], width="stretch")

    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(b["fig_hum"], width="stretch")
    with col4:
        st.plotly_chart(b["fig_wind"], width="stretch")

    render_section_heading(
        "Weather Category Comparison Summary",
        "Sample size, hourly demand distribution, and registered rider share across all four UCI weather codes.",
    )
    st.dataframe(
        b["wx_display"].style.format(
            {
                "Observed Hours": "{:,}",
                "Share (%)": "{:.2f}%",
                "Mean Rentals/hr": "{:.1f}",
                "Median Rentals/hr": "{:.0f}",
                "Registered Share (%)": "{:.1f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    render_insight(
        "<strong>Meteorological Summary:</strong> Warmer, drier, and clearer hours coincide with markedly higher bike usage — "
        f"mean hourly volume rises from <code>{b['cold_mean']:.1f}</code> below 0 °C to <code>{b['hot_mean']:.1f}</code> above 30 °C "
        f"and declines from <code>{b['low_hum_mean']:.1f}</code> at 1–40% humidity to <code>{b['high_hum_mean']:.1f}</code> above 80% humidity. "
        f"During <em>Light Rain / Snow</em> (n = {b['rain_hours']:,} hrs), average demand drops <strong>{b['rain_drop_pct']:.1f}%</strong> "
        f"relative to clear weather, yet registered riders still account for <strong>{b['rain_reg_pct']:.1f}%</strong> of trips."
    )


# ---------------------------------------------------------------------------
# Page 5: Demand Prediction
# ---------------------------------------------------------------------------
def page_demand_prediction() -> None:
    render_page_header(
        "Demand Prediction",
        "Estimate hourly system-wide bike rentals and run weather or temperature what-if comparisons using the serialized Gradient Boosting pipeline.",
        kicker="Interactive Forecasting Engine",
    )

    st.warning(
        "**Historical Scope Notice:** The production pipeline (`models/bike_model.joblib`, Gradient Boosting with One-Hot Encoding) "
        "was trained on **2011–2012 Washington, D.C. Capital Bikeshare records** (`yr = 0` for 2011, `yr = 1` for 2012). "
        "Outputs represent historical system-wide scenario estimates and are **not calibrated for current-year volume or station-level inventory**."
    )

    thresholds = get_training_thresholds()

    with st.form("prediction_form"):
        st.subheader("Scenario Input Parameters")
        st.caption("Select calendar context and physical weather conditions (automatically validated and normalized to the UCI [0, 1] feature scale).")
        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        season_val = r1c1.selectbox(
            "Season (Astronomical)",
            options=[1, 2, 3, 4],
            index=2,
            format_func=lambda k: f"{k} — {SEASON_MAP[k]}",
        )
        yr_val = r1c2.selectbox(
            "Historical Year Regime",
            options=[0, 1],
            index=1,
            format_func=lambda k: f"{k} — {YEAR_MAP[k]}",
            help="0 = 2011 ridership regime; 1 = 2012 ridership regime (+64.9% higher baseline).",
        )
        mnth_val = r1c3.selectbox(
            "Calendar Month",
            options=list(range(1, 13)),
            index=8,
            format_func=lambda m: f"{m:02d} — {MONTH_NAMES[m]}",
        )
        hr_val = r1c4.slider("Hour of Day (0–23)", min_value=0, max_value=23, value=17)

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        weekday_val = r2c1.selectbox(
            "Day of Week",
            options=[1, 2, 3, 4, 5, 6, 0],
            index=2,
            format_func=lambda k: f"{k} — {WEEKDAY_MAP[k]}",
        )
        workingday_val = r2c2.selectbox(
            "Working Day Status",
            options=[1, 0],
            index=0,
            format_func=lambda k: "1 — Working Day" if k == 1 else "0 — Non-Working Day",
        )
        holiday_val = r2c3.selectbox(
            "Official Holiday Status",
            options=[0, 1],
            index=0,
            format_func=lambda k: "0 — Non-Holiday" if k == 0 else "1 — Official Holiday",
        )
        weathersit_val = r2c4.selectbox(
            "Weather Condition",
            options=[1, 2, 3, 4],
            index=0,
            format_func=lambda k: f"{k} — {WEATHER_MAP[k]}",
        )

        r3c1, r3c2, r3c3, r3c4 = st.columns(4)
        temp_c = r3c1.number_input(
            "Temperature (°C, -8 to 39)",
            min_value=-8.0,
            max_value=39.0,
            value=24.0,
            step=0.5,
            help="Supported model domain: -8.0 °C to 39.0 °C (UCI scale: (temp_c + 8) / 47).",
        )
        feels_c = r3c2.number_input(
            "Feels-Like Temp (°C, -16 to 50)",
            min_value=-16.0,
            max_value=50.0,
            value=24.0,
            step=0.5,
            help="Supported model domain: -16.0 °C to 50.0 °C (UCI scale: (feels_c + 16) / 66).",
        )
        hum_pct = r3c3.number_input(
            "Relative Humidity (%, 0 to 100)",
            min_value=0.0,
            max_value=100.0,
            value=55.0,
            step=1.0,
            help="Supported model domain: 0% to 100%.",
        )
        wind_orig = r3c4.number_input(
            "Windspeed (0 to 67 UCI units)",
            min_value=0.0,
            max_value=67.0,
            value=12.0,
            step=1.0,
            help="Supported model domain: 0.0 to 67.0 original UCI windspeed units.",
        )

        submitted = st.form_submit_button("Predict Bike Demand", type="primary", width="stretch")

    # Non-destructive input consistency warnings (never overwrite user selections)
    consistency_warnings = check_prediction_input_warnings(
        season=season_val,
        mnth=mnth_val,
        weekday=weekday_val,
        workingday=workingday_val,
        holiday=holiday_val,
        weathersit=weathersit_val,
        temperature_c=temp_c,
        feels_like_c=feels_c,
        humidity_percent=hum_pct,
    )
    for warn_msg in consistency_warnings:
        st.warning(warn_msg)

    if submitted:
        try:
            model_features = convert_user_inputs_to_model_dict(
                season=season_val,
                yr=yr_val,
                mnth=mnth_val,
                hr=hr_val,
                weekday=weekday_val,
                workingday=workingday_val,
                holiday=holiday_val,
                weathersit=weathersit_val,
                temperature_c=temp_c,
                feels_like_c=feels_c,
                humidity_percent=hum_pct,
                windspeed_original=wind_orig,
            )
            model = get_trained_model()
            pred_df = predict_demand(model_features, model=model)
            pred_val = float(pred_df.loc[0, "predicted_cnt"])
            pred_int = int(pred_df.loc[0, "predicted_cnt_rounded"])
        except (ValueError, TypeError, FileNotFoundError) as exc:
            st.error(f"Prediction input error: {exc}")
            return

        tier_label, tier_color, tier_desc = classify_demand_level(pred_val, thresholds)

        st.markdown("---")
        res_left, res_right = st.columns([1.05, 1.45])
        with res_left:
            st.markdown(
                f"""
                <div class="pred-card">
                    <div style="font-size:0.9rem; font-weight:600; color:#475569; text-transform:uppercase; letter-spacing:0.04em;">Predicted Hourly Bike Demand</div>
                    <div class="pred-number">{pred_int:,}</div>
                    <div style="font-size:0.86rem; color:#475569;">Model point estimate: {pred_val:.2f} rentals / hour</div>
                    <span class="tier-badge" style="background-color:{tier_color};">{tier_label}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with res_right:
            render_section_heading("Forecast Interpretation")
            st.write(tier_desc)
            st.caption(
                f"**Training-Set Demand Tier Cutoffs** (`timestamp < 2012-09-01`, n = {thresholds['train_n']:,} hrs): "
                f"Low (< {thresholds['q25']:.0f}) | Moderate ({thresholds['q25']:.0f}–{thresholds['q50'] - 1:.0f}) | "
                f"High ({thresholds['q50']:.0f}–{thresholds['q75'] - 1:.0f}) | Peak (≥ {thresholds['q75']:.0f} rentals/hr)."
            )
            with st.expander("View Normalized Model Input Payload (Passed to src/prediction.py)"):
                st.dataframe(pd.DataFrame([model_features]).round(4), width="stretch", hide_index=True)

        # What-If Sensitivity Comparison
        st.markdown("---")
        render_section_heading(
            "What-If Sensitivity Analysis",
            "Live counterfactual comparison showing how predicted hourly volume changes under alternative weather categories or temperature shifts while holding all other inputs fixed.",
        )

        weather_wi, temp_wi = run_what_if_analysis(model_features, temp_c, feels_c, model)
        wi1, wi2 = st.columns(2)
        with wi1:
            fig_wi_w = go.Figure(
                go.Bar(
                    x=weather_wi["Weather Scenario"],
                    y=weather_wi["Predicted Rentals"],
                    customdata=weather_wi[["Weather Full"]].to_numpy(),
                    marker_color=[
                        COLORS["accent"] if code == weathersit_val else COLORS["secondary"]
                        for code in weather_wi["weathersit"]
                    ],
                    text=[f"{v:.0f}" for v in weather_wi["Predicted Rentals"]],
                    textposition="outside",
                    hovertemplate="%{customdata[0]}<br>Predicted: %{y:.1f} rentals/hr<extra></extra>",
                )
            )
            fig_wi_w.update_yaxes(
                title_text="Predicted Rentals / hr",
                range=[0, max(float(weather_wi["Predicted Rentals"].max()), 10.0) * 1.22],
            )
            st.plotly_chart(
                apply_standard_layout(fig_wi_w, "What-If: Weather Condition Comparison", height=385, hovermode="closest", bottom_margin=84),
                width="stretch",
            )
            st.caption("*Weather Category 4 (Heavy Rain / Ice Pellets / Snow and Fog) had only 3 historical hours; interpret Category 4 bars cautiously.")

        with wi2:
            fig_wi_t = go.Figure(
                go.Bar(
                    x=temp_wi["Temperature Scenario"],
                    y=temp_wi["Predicted Rentals"],
                    marker_color=[
                        COLORS["accent"] if lbl == "Selected" else COLORS["primary"]
                        for lbl in temp_wi["Temperature Scenario"]
                    ],
                    text=[f"{v:.0f}" for v in temp_wi["Predicted Rentals"]],
                    textposition="outside",
                    hovertemplate="%{x}<br>Predicted: %{y:.1f} rentals/hr<extra></extra>",
                )
            )
            fig_wi_t.update_yaxes(
                title_text="Predicted Rentals / hr",
                range=[0, max(float(temp_wi["Predicted Rentals"].max()), 10.0) * 1.22],
            )
            st.plotly_chart(
                apply_standard_layout(fig_wi_t, "What-If: Temperature Sensitivity (±3 °C, ±6 °C)", height=385, hovermode="closest", bottom_margin=84),
                width="stretch",
            )
            st.caption("Highlighted amber bar marks the currently selected scenario; ambient and feels-like temperatures shift together within valid UCI bounds.")
    else:
        st.info("Configure your calendar and weather scenario above and click **Predict Bike Demand** to generate a forecast and what-if comparison.")


# ---------------------------------------------------------------------------
# Page 6: Model Performance (Major Diagnostic Showcase)
# ---------------------------------------------------------------------------
def page_model_performance() -> None:
    render_page_header(
        "Model Performance & Diagnostic Evaluation",
        "Chronological holdout benchmarks (Sep–Dec 2012, n = 2,888), 5-fold TimeSeriesSplit CV, residual diagnostics, permutation importance, and error analysis.",
        kicker="Forecasting Validation",
    )

    b = get_model_performance_bundle()
    best_row = b["best_row"]
    base_row = b["base_row"]
    rf_row = b["rf_row"]
    cv_best = b["cv_best"]
    selected_name = b["selected_name"]

    # 4 Headline Model Performance KPIs (RMSE reduction uses delta_color="inverse" so lower error renders GREEN)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Selected Production Model", "Gradient Boosting", "OHE Categoricals", delta_color="off")
    k2.metric("Holdout Test MAE", f"{best_row['Test_MAE']:.2f}", f"vs. {base_row['Test_MAE']:.1f} baseline", delta_color="off")
    k3.metric("Holdout Test RMSE", f"{best_row['Test_RMSE']:.2f}", f"-{b['rmse_reduction']:.1f}% vs. baseline", delta_color="inverse")
    k4.metric("Holdout Test R²", f"{best_row['Test_R2']:.4f}", f"5-Fold CV R²: {cv_best['mean_r2']:.3f}", delta_color="off")
    st.caption(
        "Metric guide: **MAE** (Mean Absolute Error) and **RMSE** (Root Mean Squared Error) measure average prediction error in rentals/hour (lower is better; RMSE penalizes large peak-hour misses more heavily). "
        "**R²** measures the share of holdout demand variance explained by the model (closer to 1.0 is better)."
    )

    st.markdown("---")

    # A. Model Comparison
    render_section_heading(
        "A. Model Comparison (Chronological Holdout & 5-Fold TimeSeriesSplit CV)",
        "All models trained strictly on records prior to 2012-09-01 (n = 14,491) and evaluated on Sep–Dec 2012 (n = 2,888) without target leakage.",
    )
    st.dataframe(
        b["display_core"].style.format(
            {
                "Train MAE": "{:.2f}", "Train RMSE": "{:.2f}", "Train R²": "{:.4f}",
                "Test MAE": "{:.2f}", "Test RMSE": "{:.2f}", "Test R²": "{:.4f}",
                "5-Fold CV RMSE": "{:.2f}", "5-Fold CV R²": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    with st.expander("View All 8 Evaluated Configurations (Including Integer-Cat & No-atemp Ablations)"):
        st.dataframe(b["holdout_df"].round(4), width="stretch", hide_index=True)

    mc1, mc2 = st.columns(2)
    with mc1:
        st.plotly_chart(b["fig_comp"], width="stretch")
    with mc2:
        st.plotly_chart(b["fig_r2"], width="stretch")

    st.plotly_chart(b["fig_cv"], width="stretch")

    # B. Actual vs. Predicted
    st.markdown("---")
    render_section_heading(
        "B. Actual vs. Predicted Analysis (Chronological Holdout: Sep–Dec 2012)",
        "Out-of-sample predictions generated by the saved production pipeline (<code>models/bike_model.joblib</code>) across all 2,888 held-out test hours.",
    )
    avp1, avp2 = st.columns(2)
    with avp1:
        st.plotly_chart(b["fig_avp"], width="stretch")
    with avp2:
        st.plotly_chart(b["fig_window"], width="stretch")

    # C. Residual Diagnostics
    st.markdown("---")
    render_section_heading(
        "C. Residual Diagnostics",
        "Inspecting error distribution symmetry, bias, and variance across predicted volume levels on the Sep–Dec 2012 holdout slice.",
    )
    res1, res2 = st.columns(2)
    with res1:
        st.plotly_chart(b["fig_hist"], width="stretch")
    with res2:
        st.plotly_chart(b["fig_res"], width="stretch")

    st.dataframe(b["res_summary_df"], width="stretch", hide_index=True)

    # D. Feature Importance
    st.markdown("---")
    render_section_heading(
        "D. Feature Importance (Held-Out Test Permutation Importance)",
        "Increase in holdout test RMSE when each original input feature is randomly shuffled across 10 repeats (predictive contribution only — not causal proof).",
    )
    st.plotly_chart(b["fig_imp"], width="stretch")

    render_insight(
        f"<strong>Why {selected_name} Was Selected & How to Read Permutation Importance:</strong> "
        f"Gradient Boosting (OHE) achieved the lowest chronological holdout error "
        f"(<code>MAE = {best_row['Test_MAE']:.2f}</code>, <code>RMSE = {best_row['Test_RMSE']:.2f}</code>, "
        f"<code>R² = {best_row['Test_R2']:.4f}</code>), the lowest mean 5-fold expanding-window CV error "
        f"(<code>CV RMSE = {cv_best['mean_rmse']:.2f} ± {cv_best['std_rmse']:.2f}</code>) — outperforming Random Forest and Linear Regression in all 5 folds and the "
        f"<code>hr × workingday</code> baseline in 4 of 5 folds (the baseline achieved a lower Fold 3 RMSE of <code>63.15</code> vs. <code>77.44</code> due to the 2011→2012 year-regime shift and accidental error cancellation) — and generalized more cleanly than "
        f"Random Forest (Train R² <code>{best_row['Train_R2']:.3f}</code> → Test R² <code>{best_row['Test_R2']:.3f}</code> vs. "
        f"<code>{rf_row['Train_R2']:.3f}</code> → <code>{rf_row['Test_R2']:.3f}</code>). "
        "Hour of day (<code>hr</code>, +185.7 RMSE) dominates because intraday commute and overnight swings represent the largest source of variance. "
        "<strong>Important caveat:</strong> <code>yr</code> scores <code>0.0</code> on the Sep–Dec 2012 test permutation solely because "
        "every test row has <code>yr = 1</code> (shuffling a constant column produces zero change), even though <code>yr</code> is a major split feature during training. "
        "Permutation scores measure <em>predictive reliance</em>, not causal effect."
    )

    # E. Error Analysis & Holdout Limitations
    st.markdown("---")
    render_section_heading(
        "E. Error Analysis & Test-Period Limitations",
        "Where the production model makes its largest errors across hours of the day, weather categories, and specific historical events.",
    )
    ea1, ea2 = st.columns(2)
    with ea1:
        st.plotly_chart(b["fig_err_hr"], width="stretch")
    with ea2:
        st.plotly_chart(b["fig_err_wx"], width="stretch")

    st.markdown("**Top 10 Largest Holdout Prediction Errors (Sep–Dec 2012)**")
    st.dataframe(
        b["top_err_disp"].style.format(
            {"Actual": "{:.0f}", "Predicted": "{:.1f}", "Residual (Act−Pred)": "{:+.1f}", "Abs Error": "{:.1f}"}
        ),
        width="stretch",
        hide_index=True,
    )

    render_insight(
        "<strong>Holdout Error Patterns & Limitations:</strong> Prediction MAE peaks during working-day rush hours "
        "(08:00 and 17:00–18:00) where baseline volume and variance are highest. The largest individual over-predictions "
        "occur during rare unencoded shocks — including <strong>Hurricane Sandy (2012-10-29 to 2012-10-30)</strong> and "
        "<strong>unmarked quasi-holidays</strong> (such as Christmas Eve 2012-12-24 and the day after Thanksgiving 2012-11-23), "
        "which appear as regular working days (<code>holiday = 0</code>) in the UCI calendar. Additionally, the Sep–Dec 2012 holdout "
        "window contains <strong>zero Category 4 weather hours</strong> and spans Autumn–early Winter only."
    )


# ---------------------------------------------------------------------------
# Page 7: Business Recommendations
# ---------------------------------------------------------------------------
def page_business_recommendations(hourly: pd.DataFrame, daily: pd.DataFrame) -> None:
    render_page_header(
        "Business Recommendations",
        "Structured, evidence-backed operational actions derived from EDA, statistical testing, and forecasting error analysis.",
        kicker="Decision Support",
    )

    st.info(
        "**Scope Guardrail:** Every recommendation strictly reflects **system-wide Washington, D.C. aggregate ridership** "
        "(2011–2012 UCI dataset). Because the dataset contains **no station-level, dock-level, or geospatial origin–destination records**, "
        "these actions focus on city-wide scheduling, capacity scaling, maintenance windows, weather readiness, and customer retention — "
        "not dock-to-dock vehicle routing."
    )

    hr_wd = hourly.groupby(["workingday", "hr"])["cnt"].mean()
    wd_am = float(hr_wd.loc[(1, 8)])
    wd_pm = float(hr_wd.loc[(1, 17)])
    wd_pm18 = float(hr_wd.loc[(1, 18)])
    nw_peak_hr = int(hr_wd.loc[0].idxmax())
    nw_peak_val = float(hr_wd.loc[(0, nw_peak_hr)])

    season_d = daily.groupby("season_label")["cnt"].mean()
    summer_d = float(season_d["Summer"])
    winter_d = float(season_d["Winter"])
    sw_ratio = summer_d / winter_d

    y2011 = int(daily.loc[daily["year_label"] == 2011, "cnt"].sum())
    y2012 = int(daily.loc[daily["year_label"] == 2012, "cnt"].sum())
    yoy_pct = (y2012 / y2011 - 1.0) * 100.0

    w_means = hourly.groupby("weathersit")["cnt"].mean()
    rain_drop = (1.0 - float(w_means.loc[3]) / float(w_means.loc[1])) * 100.0
    rain_reg_share = float(
        hourly.loc[hourly["weathersit"] == 3, "registered"].sum()
        / hourly.loc[hourly["weathersit"] == 3, "cnt"].sum()
        * 100.0
    )

    reg_share = float(hourly["registered"].sum() / hourly["cnt"].sum() * 100.0)
    wd_seg = daily.groupby("workingday")[["registered", "casual"]].mean()
    reg_wd_diff = float(wd_seg.loc[1, "registered"] - wd_seg.loc[0, "registered"])
    cas_nw_lift = float(wd_seg.loc[0, "casual"] / wd_seg.loc[1, "casual"])
    trough_hr = float(hourly.groupby("hr")["cnt"].mean().loc[4])

    recommendations = [
        (
            "1. Rush-Hour Demand & Weekday Commute Scheduling",
            "Working-day demand is strongly bimodal, concentrating sharply in morning and evening commute windows rather than spreading evenly across the day.",
            f"Mean working-day ridership reaches {wd_am:.1f} rentals/hr at 08:00 and {wd_pm:.1f}–{wd_pm18:.1f} rentals/hr at 17:00–18:00, while overnight volume falls to {trough_hr:.1f} rentals/hr at 04:00. Holdout prediction MAE also peaks during these commuter hours.",
            "Front-load system-wide fleet readiness and field staffing ahead of 07:00 and 16:00 Monday–Friday, and concentrate routine inspections, battery/lock checks, and software updates inside the 01:00–05:00 overnight trough.",
            "Higher active fleet availability during peak commuter surges and reduced service disruption during routine maintenance windows.",
        ),
        (
            "2. Weekend & Non-Working-Day Leisure Operations",
            "Non-working days shift completely away from rush-hour peaks into a sustained midday leisure plateau driven by discretionary ridership.",
            f"Non-working-day demand peaks at {nw_peak_hr:02d}:00 ({nw_peak_val:.1f} rentals/hr) across a broad 11:00–17:00 plateau; 4 of the 5 busiest historical days in 2011–2012 were clear, mild Saturdays exceeding 8,290 daily rentals.",
            "Adopt a dedicated weekend/holiday staffing schedule that shifts peak operational readiness to 10:00–17:00 instead of repeating weekday early-morning shift patterns.",
            "Better alignment of weekend operational capacity with midday peak utilization without over-staffing quiet weekend early mornings.",
        ),
        (
            "3. Seasonal Demand & Annual Capacity Scaling",
            "Ridership varies more than twofold across seasons and exhibited rapid year-over-year structural expansion.",
            f"Summer averages {summer_d:,.0f} rentals/day versus {winter_d:,.0f}/day in Winter ({sw_ratio:.2f}× ratio; Kruskal–Wallis p = 4.11×10⁻⁵⁴, η²_H = 0.341), while Spring and Fall operate as statistically comparable shoulder seasons (p_Holm = 0.091). Total annual trips grew +{yoy_pct:.1f}% from 2011 to 2012.",
            "Ramp active system-wide fleet capacity ahead of May–October peak months, align Spring and Fall under a shared shoulder staffing tier, and schedule major mechanical overhauls and capital refurbishments during December–February.",
            "Lower winter carrying/idle-maintenance costs, smoother spring capacity ramp-up, and improved readiness for multi-year ridership growth.",
        ),
        (
            "4. Weather-Related Demand & Disruption Readiness",
            "Meteorological conditions and unencoded severe-weather or quasi-holiday events strongly alter day-to-day ridership and drive the model's largest forecast errors.",
            f"Temperature correlates positively with demand (r = +0.405 hourly / +0.628 daily) while Light Rain/Snow coincides with a {rain_drop:.1f}% drop in mean hourly trips; however, registered commuters still generate {rain_reg_share:.1f}% of wet-weather rides. Error analysis highlighted sharp drops on Hurricane Sandy (22 rides on 2012-10-29) and unmarked holiday eves.",
            "Pair short-term weather forecasts with the hourly forecasting pipeline for next-day capacity planning, add operational flags for non-federal holiday eves and severe weather advisories, and preserve core commuter availability during light precipitation.",
            "Faster operational response to sudden weather drops, fewer staffing mismatches on quasi-holidays, and reliable commuter service in light rain.",
        ),
        (
            "5. Customer Segment Strategy (Registered vs. Casual Riders)",
            "Aggregate daily totals obscure two fundamentally different customer segments whose weekday and weekend behaviors move in opposite directions.",
            f"Registered members account for {reg_share:.1f}% of total rentals and log +{reg_wd_diff:,.0f} more rides/day on working days (Cliff's δ = +0.380, p = 1.41×10⁻¹⁶). Casual riders log {cas_nw_lift:.2f}× higher volume on non-working days (δ = -0.515, p = 3.79×10⁻²⁹) and surge 3.52× from Winter to Summer.",
            "Prioritize weekday peak reliability and wet-weather service consistency to protect high-retention registered members, while running seasonal Spring–Summer weekend promotions and trial-to-membership conversion campaigns during 11:00–17:00 peak casual windows.",
            "Stronger subscriber retention alongside higher seasonal conversion of casual weekend riders into recurring registered members.",
        ),
    ]

    for title, finding, evidence, action, benefit in recommendations:
        st.markdown(
            f"""
            <div class="rec-card">
                <h4>{title}</h4>
                <div class="rec-grid">
                    <div class="rec-item">
                        <span class="rec-label">Finding</span>
                        {finding}
                    </div>
                    <div class="rec-item">
                        <span class="rec-label">Evidence</span>
                        {evidence}
                    </div>
                    <div class="rec-item">
                        <span class="rec-label">Recommended Action</span>
                        {action}
                    </div>
                    <div class="rec-item">
                        <span class="rec-label">Expected Operational Benefit</span>
                        {benefit}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page 8: About the Project
# ---------------------------------------------------------------------------
def page_about_project(metrics: dict[str, Any], metadata: dict[str, Any]) -> None:
    render_page_header(
        "About the Project",
        "Project objective, official UCI dataset citation, analytical and ML methodology, limitations, and future roadmap.",
        kicker="Documentation & Governance",
    )

    best_name = metrics["selected_model"]
    best_m = next(r for r in metrics["holdout_comparison"] if r["Model"] == best_name)
    cv_m = metrics["time_series_cv"]["model_results"][best_name]

    col1, col2 = st.columns(2)
    with col1:
        render_section_heading("Project Objective")
        st.write(
            "**CycleSense — Bike-Sharing Demand Analysis & Forecasting System** is an end-to-end data science "
            "and machine learning portfolio application that audits, cleans, analyzes, statistically tests, and forecasts "
            "hourly system-wide bike-sharing demand (`cnt`) from calendar and meteorological inputs."
        )

        render_section_heading("Dataset Source, Citation & License")
        st.write(
            "Built on the **UCI Machine Learning Repository — Bike Sharing Dataset (ID: 275)** combining "
            "2011–2012 Washington, D.C. Capital Bikeshare trip logs with Freemeteo weather records and official D.C. holiday calendars."
        )
        st.code(
            "Fanaee-T, H. (2013). Bike Sharing [Dataset].\n"
            "UCI Machine Learning Repository.\n"
            "https://doi.org/10.24432/C5W894\n\n"
            "Original paper:\n"
            'Fanaee-T, H., & Gama, J. (2013). "Event labeling combining\n'
            'ensemble detectors and background knowledge", Progress in\n'
            "Artificial Intelligence, pp. 1-15, Springer.\n"
            "https://doi.org/10.1007/s13748-013-0040-3",
            language=None,
            wrap_lines=True,
        )
        st.caption(
            "License Distinction: The UCI Bike Sharing Dataset is distributed under **CC BY 4.0** (attribution required). "
            "The CycleSense Python source code, notebooks, and dashboard application are separate original project code."
        )

        render_section_heading("Technologies Used")
        st.markdown(
            """
            - **Language & Environment:** Python 3.11+
            - **Data Processing & Statistics:** Pandas, NumPy, SciPy
            - **Machine Learning:** Scikit-learn (`Pipeline`, `ColumnTransformer`, `GradientBoostingRegressor`), Joblib
            - **Visualization & Web App:** Plotly, Matplotlib, Seaborn, Streamlit
            """
        )

    with col2:
        render_section_heading("Analytical & Model Evaluation Methodology")
        st.markdown(
            f"""
            - **Data Preservation & Validation:** Raw CSV files remain untouched; cleaned datasets retain all original columns, preserve 165 missing historical timestamps without synthetic zero-imputation, flag anomalies (`2011-03-10` zero humidity, zero windspeed), and pass a 9-check automated validator (`src/validate_data.py`).
            - **Statistical Testing:** Non-parametric Mann–Whitney U, Kruskal–Wallis with Holm-adjusted Dunn post-hoc comparisons, and Cliff's delta effect sizes verify segment and seasonal hypotheses.
            - **Leak-Free ML Forecasting:** Predicts `cnt` while strictly excluding `casual` and `registered`. Evaluates models on a chronological holdout (`Train < 2012-09-01`, n = 14,491; `Test ≥ 2012-09-01`, n = 2,888) and 5-fold expanding-window `TimeSeriesSplit` CV.
            - **Production Pipeline:** `{best_name}` (scikit-learn `{metadata.get('sklearn_version', 'N/A')}`)
              - **Holdout Test MAE:** `{best_m['Test_MAE']:.2f}` | **RMSE:** `{best_m['Test_RMSE']:.2f}` | **R²:** `{best_m['Test_R2']:.4f}`
              - **5-Fold TS-CV RMSE:** `{cv_m['mean_rmse']:.2f} ± {cv_m['std_rmse']:.2f}` | **CV R²:** `{cv_m['mean_r2']:.3f} ± {cv_m['std_r2']:.3f}`
            """
        )

        render_section_heading("Known Limitations")
        st.markdown(
            """
            - **Historical Window (2011–2012):** Reflects historical Washington, D.C. ridership and is not calibrated for current-year volume or live feeds.
            - **System-Wide Granularity Only:** No station-level, dock-level, or geospatial origin–destination records are present.
            - **Rare Categories & Unmarked Events:** Weather Category 4 has only 3 hourly rows (0 in the holdout test slice), and non-federal holiday eves are encoded as regular working days.
            - **Observational Evidence:** Correlations and permutation importance quantify association and predictive reliance, not causal mechanisms.
            """
        )

        render_section_heading("Future Improvements")
        st.markdown(
            """
            - **Station-Level & Geospatial Expansion:** Integrate station-level GBFS/trip feeds to support dock inventory balancing and corridor-level demand mapping.
            - **Operational Time-Series Features:** Add lagged demand (`t-1h`, `t-24h`, `t-168h`) and short-term weather forecast APIs for live short-horizon operational deployment.
            - **Calendar & Severe-Weather Enrichment:** Incorporate quasi-holiday flags (holiday eves, school breaks) and NWS severe-weather advisories to reduce shock-day over-predictions.
            - **Uncertainty Quantification & Monitoring:** Add prediction intervals (quantile gradient boosting) and automated drift monitoring across retraining cycles.
            """
        )

    st.markdown("---")
    render_section_heading("Modular Project Architecture")
    arch_df = pd.DataFrame(
        [
            ("data/raw/", "Immutable original UCI CSV files (hour.csv, day.csv)"),
            ("data/processed/", "Cleaned, enriched, anomaly-flagged CSVs (bikes_hourly_clean.csv, bikes_daily_clean.csv)"),
            ("src/preprocessing.py & validate_data.py", "Reproducible preprocessing pipeline and 9-check automated data validation suite"),
            ("src/train_model.py", "End-to-end deterministic model training and serialization script"),
            ("src/prediction.py", "Stateless BikeFeatureEngineer, strict input validator, and serialized pipeline inference API"),
            ("src/dashboard_utils.py & app.py", "Modular Plotly builders, aggregation safeguards, and 8-page Streamlit application"),
            ("src/test_demand_analytics.py", "7-scenario unit and Streamlit UI regression test suite for Demand Analytics aggregations"),
            ("notebooks/", "Executed EDA (03), statistical hypothesis testing (04), and ML training (05) notebooks"),
            ("models/", "Serialized bike_model.joblib, model_metrics.json, and feature_metadata.json"),
            ("reports/ & visualizations/", "Dataset audit, preprocessing, EDA, statistical, and ML reports + static & dashboard visuals"),
        ],
        columns=["Component", "Responsibility"],
    )
    st.dataframe(arch_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Main App Router
# ---------------------------------------------------------------------------
def main() -> None:
    try:
        hourly, daily = get_datasets()
        metrics = get_metrics()
        metadata = get_feature_metadata()
    except FileNotFoundError as exc:
        st.error(f"Required project artifact missing: {exc}")
        st.stop()

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <h2>CycleSense</h2>
                <p>Bike-Sharing Demand Analysis &amp; Forecasting System</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        pages = [
            "Executive Overview",
            "Demand Analytics",
            "Customer Insights",
            "Weather Impact",
            "Demand Prediction",
            "Model Performance",
            "Business Recommendations",
            "About the Project",
        ]
        selected_page = st.radio("Navigation", options=pages, label_visibility="collapsed")

        st.markdown("---")
        best_row = next(r for r in metrics["holdout_comparison"] if r["Model"] == metrics["selected_model"])
        st.markdown(
            f"""
            <div class="sidebar-meta">
                <strong>Dataset:</strong> UCI Bike Sharing (2011–2012)<br>
                <strong>Coverage:</strong> {len(hourly):,} hrs &middot; {len(daily):,} days<br>
                <strong>Model:</strong> {metrics['selected_model']}<br>
                <strong>Holdout:</strong> MAE {best_row['Test_MAE']:.2f} &middot; R² {best_row['Test_R2']:.4f}
            </div>
            """,
            unsafe_allow_html=True,
        )

    if selected_page == "Executive Overview":
        page_executive_overview()
    elif selected_page == "Demand Analytics":
        page_demand_analytics(hourly)
    elif selected_page == "Customer Insights":
        page_customer_insights()
    elif selected_page == "Weather Impact":
        page_weather_impact()
    elif selected_page == "Demand Prediction":
        page_demand_prediction()
    elif selected_page == "Model Performance":
        page_model_performance()
    elif selected_page == "Business Recommendations":
        page_business_recommendations(hourly, daily)
    elif selected_page == "About the Project":
        page_about_project(metrics, metadata)


if __name__ == "__main__":
    main()
