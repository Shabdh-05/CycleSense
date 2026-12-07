# 1. Title Page

<div align="center">

# CycleSense
## Bike-Sharing Demand Analysis & Forecasting System

**Final Technical Project Report**

*End-to-End Data Audit, Preprocessing, Exploratory Analysis, Statistical Testing, Machine Learning Forecasting, and Interactive Dashboard*

| Attribute | Specification |
| :--- | :--- |
| **Dataset** | UCI Bike Sharing Dataset (ID: 275), Capital Bikeshare, Washington, D.C. (2011–2012) |
| **Target** | Total Hourly Bike Rentals (`cnt = casual + registered`) |
| **Selected Model** | Gradient Boosting Regressor with One-Hot Encoding (`models/bike_model.joblib`) |
| **Holdout Accuracy** | MAE: `47.58` · RMSE: `70.87` · $R^2$: `0.8940` (`Sep–Dec 2012`, $n = 2{,}888$) |
| **Dashboard** | Eight-Page Interactive Streamlit & Plotly Application (`app.py`) |

</div>

---

# 2. Executive Summary

**CycleSense — Bike-Sharing Demand Analysis & Forecasting System** is a reproducible data science and machine learning system built on the official UCI Bike Sharing Dataset covering Capital Bikeshare in Washington, D.C. from January 1, 2011 through December 31, 2012 (**17,379** hourly records; **731** daily records; **3,292,679** total rentals).

- **Data Integrity:** Raw CSV files remain unmodified. All **17,379** hourly and **731** daily records pass nine automated checks (`src/validate_data.py`), preserving **165** missing hourly intervals without synthetic zero-imputation and flagging weather anomalies (`22` zero-humidity hours on `2011-03-10`, `2,180` zero-windspeed hours, and `3` records in rare weather category 4).
- **Behavioral & Seasonal Findings:** Ridership grew **+64.88%** from 2011 (`1,243,103`) to 2012 (`2,049,576`), led by registered riders (**81.17%** share) over casual riders (**18.83%**). Aggregate daily demand does not differ significantly between working and non-working days (Mann–Whitney $U = 61{,}893.0$, $p = 0.1186$, negligible Cliff's $\delta = +0.0717$) because opposing segments cancel out: registered ridership increases on working days ($p = 1.41 \times 10^{-16}$, medium $\delta = +0.3798$), while casual ridership jumps **2.26×** on non-working days ($p = 3.79 \times 10^{-29}$, large $\delta = -0.5151$). Seasonality strongly drives volume (Kruskal–Wallis $H = 250.93$, $p = 4.11 \times 10^{-54}$, $\eta_H^2 = 0.3410$), with Summer averaging **2.17×** Winter demand.
- **Forecasting Performance (Production Stateless Model):** Using a strict chronological cutoff (`2012-09-01`, training $n = 14{,}491$, holdout $n = 2{,}888$) with zero target leakage, **Gradient Boosting (OHE)** achieved holdout **MAE `47.58`**, **RMSE `70.87`**, and **$R^2$ `0.8940`** — cutting RMSE by **48.8%** and MAE by **49.8%** versus the `hr × workingday` baseline (**MAE `94.78`**, **RMSE `138.53`**, **$R^2$ `0.5950`**). Separately, across 5-fold expanding-window `TimeSeriesSplit` CV within the training window, Gradient Boosting achieved the lowest mean CV error (**CV RMSE `74.11 ± 11.73`**, **CV $R^2$ `0.768 ± 0.119`**), outperforming Random Forest and Linear Regression on all 5 folds and outperforming the baseline on 4 of 5 folds (Folds 1, 2, 4, and 5), while trailing the season-blind baseline on Fold 3 (`77.44` vs. `63.15`) due to an unseen `2011 → 2012` year-regime shift paired with accidental error cancellation in the baseline.
- **Controlled Follow-Up Experiment & Independent Audit (Stage 5.1):** A controlled follow-up study (`reports/model_improvement_experiment.md`) and independent forensic audit (`reports/stage_5_1_final_audit.md`, verdict: **`PASS WITH LIMITATIONS`**) confirmed that stateless hyperparameter tuning degraded holdout RMSE (`75.01` vs. `70.87`), justifying retention of the original stateless production model (`models/bike_model.joblib`). Under a separate **rolling 1-hour-ahead** inference contract requiring observed historical rentals (`t − 1h` through `t − 168h`), an experimental lag-feature Gradient Boosting model (`models/experimental/exp_best_lag1h_gbr.joblib`) achieved holdout **RMSE `45.07`**, **MAE `28.79`**, and **$R^2$ `0.9571`**. Because the two models operate under different input contracts, this `-36.4%` RMSE difference is not an apples-to-apples algorithmic comparison, and because multiple experimental candidates were evaluated on Sep–Dec 2012, the holdout is no longer an untouched blind test set for further model selection.
- **Interactive Delivery:** Findings and stateless scenario inference are delivered in an eight-page Streamlit dashboard (`app.py`) validated by automated regression tests and real-browser Chrome QA (`1440×900`, `1280×800`, `820×1024`), accompanied by an eight-slide executive presentation (`reports/CycleSense_Project_Presentation.pptx`). All results reflect **historical 2011–2012 system-wide hourly totals** and do not claim contemporary calibration, live weather feeds, real-time telemetry, or station-level optimization.

---

# 3. Introduction and Business Problem

Bike-sharing networks face steep temporal and meteorological volatility: historical Washington, D.C. hourly rentals swing from **1 rental/hour** overnight to **977 rentals/hour** during peak evening commutes. Managing system-wide operations without demand visibility creates recurring friction:

1. **Schedule Misalignment:** Uniform daily schedules under-serve bimodal weekday rush hours while misallocating early-morning staffing on weekends, when ridership shifts to midday.
2. **Maintenance Disruption:** Routine servicing performed outside overnight troughs or winter lows reduces active fleet availability during peak demand.
3. **Weather Shocks:** Precipitation and temperature drops depress demand sharply, yet core commuter trips persist through light rain, requiring calibrated operational readiness.
4. **Aggregate Blind Spots:** Tracking total daily rentals alone conceals opposing weekday and weekend behaviors between registered subscribers and casual riders.

CycleSense converts historical trip and weather logs into audited datasets, hypothesis-tested insights, a leak-free hourly forecasting pipeline, and an interactive web dashboard for system-wide planning.

---

# 4. Project Objectives and Scope

### Objectives
1. Audit raw hourly and daily datasets and build a non-destructive preprocessing and automated validation pipeline.
2. Quantify temporal, seasonal, weather, and customer-segment patterns while distinguishing correlation from causation.
3. Formally test working-day, segment, and seasonal differences using non-parametric statistics and effect sizes.
4. Train, compare, and serialize leak-free hourly regression models using chronological holdout and `TimeSeriesSplit` CV.
5. Deliver a browser-verified eight-page Streamlit dashboard supporting filtering, scenario forecasting, what-if analysis, and model diagnostics.

### Scope Boundaries
- **System-Wide Totals Only:** The UCI dataset contains city-wide Washington, D.C. counts with no station IDs, dock capacities, or GPS routes. CycleSense supports **system-wide hourly demand analysis**, not station-level forecasting or actual fleet routing.
- **Historical Horizon (2011–2012):** Model weights reflect 2011–2012 ridership (`yr ∈ {0, 1}`) and do not provide real-time forecasting or present-day calibration without retraining on current operational data.

---

# 5. Dataset Description and Source

CycleSense uses the **UCI Machine Learning Repository — Bike Sharing Dataset (ID: 275)** compiled from Washington, D.C. Capital Bikeshare logs, Freemeteo weather observations, and official D.C. holiday schedules (Fanaee-T & Gama, 2013).

| File | Rows | Columns | Date Span | `NaN` / Duplicates | Size |
| :--- | ---: | :---: | :--- | :---: | ---: |
| `data/raw/hour.csv` | 17,379 | 17 | `2011-01-01` – `2012-12-31` | 0 / 0 | 1.10 MB |
| `data/raw/day.csv` | 731 | 16 | `2011-01-01` – `2012-12-31` | 0 / 0 | 56.2 KB |

**Schema Overview:** Calendar fields include `dteday`, `season` (`1` = Winter, `2` = Spring, `3` = Summer, `4` = Fall), `yr` (`0` = 2011, `1` = 2012), `mnth` (`1–12`), `hr` (`0–23`), `holiday`, `weekday` (`0` = Sunday..`6` = Saturday), and `workingday`. Normalized meteorology (`[0, 1]`) includes `temp`, `atemp`, `hum`, `windspeed`, and `weathersit` (`1` = Clear/Few Clouds, `2` = Mist/Cloudy, `3` = Light Rain/Snow, `4` = Heavy Rain/Ice Pellets/Snow and Fog). Rental counts comprise `casual`, `registered`, and target **`cnt`**, linked identically by **`cnt = casual + registered`**.

---

# 6. Data Understanding and Quality Assessment

Auditing the raw files (`reports/dataset_overview.md`) uncovered five critical properties beyond null counts:

1. **Exact Arithmetic Integrity:** `cnt == casual + registered` holds with **0 mismatches** across all 17,379 hourly and 731 daily rows, and daily sums of `hour.csv` match `day.csv` exactly across all 731 days (365 in 2011 + 366 in leap year 2012).
2. **165 Missing Hourly Slots (0.94%):** Whereas `day.csv` is continuous, `hour.csv` omits `165` of `17,544` expected hourly timestamps across `76` dates (`75` gap boundaries). Because `min(cnt) = 1`, hours with zero recorded rentals or service/logging interruptions were omitted rather than logged as `cnt = 0`: **59.4%** (`98` hours) occur overnight (`02:00–05:00`), while multi-hour gaps reflect extreme storms — notably **36 consecutive missing hours** during **Hurricane Sandy** (`2012-10-29`–`30`, daily minimum `cnt = 22`) and **13 hours** during Hurricane Irene (`2011-08-27`–`28`).
3. **Sensor & Rarity Anomalies:** All **22 observed hours on `2011-03-10`** report `hum = 0.0` despite `Light Rain / Snow` (`20/22` hrs, `mean cnt = 28.32`/hr), indicating a weather-feed dropout. Zero windspeed (`windspeed = 0.0`) appears in **2,180 hourly rows (12.54%)**. Severe weather **Category 4** has only **3 hourly records (0.017%)** and **0 daily records**, preventing reliable standalone inference.
4. **Documentation Discrepancies Resolved:** Empirical date/temperature checks confirmed `season = 1..4` maps to Northern Hemisphere Winter–Fall (correcting a UCI `Readme.txt` typo), and standardized temperature decoding on the official UCI catalog min-max ranges (`temp * 47 - 8` for −8 °C to +39 °C; `atemp * 66 - 16` for −16 °C to +50 °C).
5. **Skew & Collinearity:** Hourly `cnt` is right-skewed (`mean = 189.46`, `median = 142.00`, `SD = 181.39`), and `temp` and `atemp` are strongly collinear ($r = 0.9877$).

---

# 7. Data Cleaning and Preprocessing

Implemented modularly in `src/preprocessing.py` and verified by `src/validate_data.py` (`reports/preprocessing_report.md`), preprocessing never alters raw files, drops `0` rows, and introduces `0` synthetic observations.

| Cleaned Output | Shape | Derived Additions |
| :--- | :---: | :--- |
| `data/processed/bikes_hourly_clean.csv` | `17,379 × 30` | `timestamp`, 4 decoded labels, 4 physical weather columns, 4 quality flags |
| `data/processed/bikes_daily_clean.csv` | `731 × 27` | 4 decoded labels, 4 physical weather columns, 3 quality flags |

**Key Steps:**
- **Chronological Indexing:** Constructed unique, strictly monotonic `timestamp = dteday + hr` (`2011-01-01 00:00` to `2012-12-31 23:00`).
- **Interpretable Enrichment:** Added `season_label`, `year_label`, `weekday_name`, `weather_label`, `temperature_c`, `feels_like_c`, `humidity_percent`, and `windspeed_original_units` (`windspeed * 67`, neutrally named since exact wind units are unspecified in the archive) while keeping original normalized columns intact.
- **Explicit Anomaly Preservation:** Flagged `flag_zero_humidity` (`22h`/`1d`), `flag_zero_windspeed` (`2,180h`/`0d`), `flag_rare_weather` (`3h`/`0d`), and `flag_preceded_by_gap` (`75h`). Missing timestamps remain unfilled so overnight lulls are never conflated with storm shutdowns or fabricated weather readings.
- **Validation:** `python -m src.validate_data` passes **9/9 automated checks** (exact row/column preservation, key parity, target identity, monotonicity, formula tolerances within $10^{-9}$, complete labels, and exact flag counts).

---

# 8. Exploratory Data Analysis

Executed in `notebooks/03_exploratory_analysis.ipynb` (`reports/eda_report.md`), EDA examined **3,292,679** historical rentals (`mean = 189.46`/hr; `4,504.35`/day).

### 8.1 Year-over-Year Growth and Extreme Days
Annual volume rose **+64.88%** from 2011 (**1,243,103**; `3,405.76`/day) to 2012 (**2,049,576**; `5,599.93`/day), with registered trips growing faster (**+68.38%**) than casual trips (**+50.76%**). The busiest day was Saturday, **2012-09-15** (**8,714** rentals; clear, 20.6 °C), with 4 of the top 5 busiest days falling on mild 2012 Saturdays (`17.5–22.6 °C`). The quietest day was **2012-10-29** (**22** rentals during Hurricane Sandy), followed by four cold Winter dates (`431–605` rentals at ≤ 9.7 °C).

![Two-Year Daily Rental Trajectory and Annual User-Type Volume](../visualizations/overall_demand_yoy.png)
*Figure 1: Daily demand trajectory with 14-day rolling mean and annual segment totals (2011–2012), showing +64.88% YoY growth, warm-season cycles, and Hurricane Sandy (`cnt = 22`).*

### 8.2 Temporal and Seasonal Regimes
Working days (`n = 11,865` hrs) display a sharp **bimodal commuter curve** peaking at **08:00** (`477.01`/hr) and **17:00–18:00** (`525.29` and `492.23`/hr) with an overnight trough at `04:00` (`6.35`/hr overall). Non-working days (`n = 5,514` hrs) exhibit a **unimodal midday leisure plateau** across **11:00–17:00** peaking at **13:00** (`372.73`/hr). Monthly averages peak in **June** (`5,772.37`/day) and **September** (`5,766.52`/day), staying above `5,199`/day from May through October, and trough in **January** (`2,176.34`/day, **2.65×** lower). Seasonally, **Summer** (`5,644.30`/day) averages **2.17×** **Winter** (`2,604.13`/day), while Spring (`4,992.33`/day) and Fall (`4,728.16`/day) form strong shoulder seasons.

![Overall Hourly Distribution and Working vs. Non-Working Day Intraday Profiles](../visualizations/hourly_demand.png)
*Figure 2: Intraday demand contrasting bimodal weekday commuter peaks (08:00, 17:00–18:00) against the unimodal non-working-day midday plateau (11:00–17:00).*

### 8.3 Customer Segments: Registered vs. Casual
Registered riders (**81.17%** of rides) drive weekday commuting (`3,978.3` vs. `2,959.0`/day on non-working days — **1.34×** higher), peak at `08:00` (`454.7`/hr) and `17:00` (`468.4`/hr), and sustain **85.61%** of Light Rain/Snow rides. Casual riders (**18.83%**) ride **2.26× more** on non-working days (`1,371.1` vs. `606.6`/day, peaking at `14:00`: `139.6`/hr) and expand **3.52×** from Winter to Summer (vs. `1.92×` for registered riders).

![Registered vs. Casual Usage Across Day Types, Weekdays, and Months](../visualizations/customer_type_analysis.png)
*Figure 3: Registered versus casual ridership by hour, weekday, and month, illustrating weekday commuter concentration versus weekend and summer leisure surges.*

### 8.4 Weather and Temperature Relationships (Observational Only)
Reported correlations capture **observed association, not causation**, as weather co-varies with time of day and season. Ambient temperature shows the strongest positive association (**hourly $r = +0.4048$**, **daily $r = +0.6275$**), rising monotonically from `57.2`/hr (`< 0 °C`) to `326.3`/hr (`> 30 °C`). Humidity correlates negatively (**hourly $r = -0.3229$**; `-0.3290` excluding `2011-03-10`), declining from `288.0`/hr (`1–40%`) to `107.2`/hr (`81–100%`). Windspeed correlates weakly hourly ($r = +0.0932$) and negatively daily ($r = -0.2345$).

![Temperature vs. Hourly and Daily Bike Rental Demand](../visualizations/temperature_demand.png)
*Figure 4: Ambient temperature (°C) versus hourly and daily demand across 2011–2012, showing monotonic ridership gains across warmer bands.*

Mean hourly demand drops **-45.5%** from **Clear / Few Clouds** (`204.87`/hr, $n = 11{,}413$) to **Light Rain / Snow** (`111.58`/hr, $n = 1{,}419$), with **Mist / Cloudy** at `175.17`/hr ($n = 4{,}544$). **Category 4** (`74.33`/hr, $n = 3$) is too sparse for reliable generalization.

![Hourly and Daily Demand Across Weather Categories](../visualizations/weather_demand.png)
*Figure 5: Demand across UCI weather categories showing the -45.5% hourly drop in Light Rain/Snow and the tiny $n = 3$ sample size of Category 4.*

---

# 9. Statistical Analysis and Hypothesis Testing

Formal testing (`notebooks/04_statistical_analysis.ipynb`, `reports/statistical_analysis_report.md`) evaluated daily demand ($N = 731$, $\alpha = 0.05$). Because Shapiro–Wilk rejected normality for `cnt` ($p = 2.08 \times 10^{-8}$), `registered` ($4.62 \times 10^{-7}$), and `casual` ($7.27 \times 10^{-23}$, skewness $+1.267$), non-parametric **Mann–Whitney U** and **Kruskal–Wallis H** tests (with **Holm–Bonferroni** post-hoc corrections) were paired with **Cliff's $\delta$** (Romano et al., 2006) and $\eta_H^2$ effect sizes.

| Test ($\alpha = 0.05$) | Comparison | Statistic | $p$-value | Effect Size | Magnitude | Decision |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: |
| **Daily `cnt` (Main)** | Work ($500$) vs. Non-Work ($231$) | $U = 61{,}893.0$ | `0.1186` | $\delta = +0.0717$ | Negligible | Fail to Reject $H_0$ |
| **Daily `registered`** | Work vs. Non-Work | $U = 79{,}685.0$ | `1.41 × 10⁻¹⁶` | $\delta = +0.3798$ | Medium | Reject $H_0$ |
| **Daily `casual`** | Work vs. Non-Work | $U = 28{,}004.0$ | `3.79 × 10⁻²⁹` | $\delta = -0.5151$ | Large | Reject $H_0$ |
| *Hourly `cnt` (Suppl.)* | Work vs. Non-Work ($N=17{,}379$) | $U = 33.57\text{M}$ | `0.00556` | $\delta = +0.0261$ | Negligible | *Reject $H_0$ (tiny)* |
| **Seasonal Daily `cnt`** | 4 Seasons ($df = 3$) | $H = 250.93$ | `4.11 × 10⁻⁵⁴` | $\eta_H^2 = 0.3410$ | Large | Reject $H_0$ |

![Opposing Working-Day Shifts for Registered vs. Casual Riders](../visualizations/stat_customer_segments_workingday.png)
*Figure 6: Daily segment distributions showing opposing medium (+0.380) and large (-0.515) day-type shifts that offset in aggregate daily `cnt`.*

Holm-adjusted pairwise seasonal tests confirmed significance in **5 of 6 pairs**: Winter trails Summer ($\delta = -0.8546$), Spring ($\delta = -0.7139$), and Fall ($\delta = -0.6689$) with large effects ($p_{\text{Holm}} \le 2.38 \times 10^{-27}$), and Summer exceeds both Fall (Summer vs. Fall: $\delta = +0.3153$, $p_{\text{Holm}} = 5.52 \times 10^{-7}$) and Spring (Spring vs. Summer: $\delta = -0.2095$, $p_{\text{Holm}} = 9.52 \times 10^{-4}$). Only **Spring versus Fall is non-significant** ($p_{\text{Holm}} = 0.0908$, negligible $\delta = +0.1028$).

![Seasonal Daily Demand Distributions and Holm-Adjusted Cliff's Delta Matrix](../visualizations/stat_seasonal_posthoc.png)
*Figure 7: Seasonal daily distributions and Holm-adjusted pairwise Cliff's $\delta$ matrix establishing Summer peak, Spring/Fall shoulder, and Winter trough tiers.*

**Statistical vs. Practical Significance:** Daily `cnt` exhibits strong autocorrelation (**lag-1 $r_1 = 0.8486$**, **lag-7 $r_7 = 0.7566$**), making i.i.d. $p$-values anti-conservative, and large-$N$ hourly testing produces $p = 0.00556$ despite a negligible effect ($\delta = +0.0261$). Effect sizes confirm that segment divergence ($|\delta| = 0.38\text{–}0.52$) and Winter contrasts ($|\delta| = 0.67\text{–}0.85$) are genuinely meaningful operationally.

---

# 10. Machine Learning Methodology

Modeled in `notebooks/05_model_training.ipynb`, `src/train_model.py`, and `src/prediction.py` (`reports/model_training_report.md`), the regression task forecasts hourly `cnt` from **12 raw-scale predictors** (`season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`).

### Leakage Prevention & Chronological Splitting
1. **Excluded Columns:** `casual`, `registered` (direct sum components of `cnt`), `instant`, raw `dteday`, and raw `timestamp` are excluded and checked via runtime assertions.
2. **Chronological Holdout (`2012-09-01` cutoff):** Sorted strictly by `timestamp`, **14,491** hours (`83.38%`, `2011-01-01` – `2012-08-31`) form the training set and **2,888** future hours (`16.62%`, `2012-09-01` – `2012-12-31`) form the holdout test set. Random splitting would leak adjacent same-day hours across splits; chronological splitting evaluates realistic forward generalization under growth drift.
3. **Expanding-Window CV & Pipeline Scoping:** Five-fold `TimeSeriesSplit` ran strictly inside the training set (`val_n = 2,415`/fold), with all encoders and scalers fitted exclusively on training folds inside Scikit-learn `Pipeline` / `ColumnTransformer` objects.

### Feature Engineering & Candidate Architectures
A stateless transformer (`src.prediction.BikeFeatureEngineer`) computes cyclical encodings (`hr`, `mnth`, `weekday` sin/cos) and deterministic flags (`is_weekend`, `is_commute_window`), while `OneHotEncoder(handle_unknown="ignore")` encodes nominal categoricals (`season`, `weathersit`, `weekday`) safely for rare categories. Lag targets were intentionally omitted from the core production pipeline to keep scenario inference stateless and avoid gap-shift distortion across the 165 missing hours (timestamp-aligned lag features were subsequently evaluated separately in the Stage 5.1 controlled experiment; see Section 11.3). Four core approaches (`random_state = 42`) were compared alongside integer-categorical and `No atemp` ablations: `HourlyWorkingdayBaseline`, `LinearRegression` (with `StandardScaler` + OHE), `RandomForestRegressor` (`n_estimators=200`, `min_samples_leaf=2`), and `GradientBoostingRegressor` (`n_estimators=250`, `learning_rate=0.08`, `max_depth=5`, `min_samples_leaf=5`, `subsample=0.85`).

---

# 11. Model Comparison and Evaluation

Holdout test results and 5-fold expanding-window CV results are reported strictly separately.

### 11.1 Chronological Holdout Comparison (`Sep–Dec 2012`, $n = 2{,}888$)

| Model | Train MAE | Train RMSE | Train $R^2$ | Test MAE | Test RMSE | Test $R^2$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gradient Boosting (OHE)** *(Selected)* | **20.27** | **31.09** | **0.9671** | **47.58** | **70.87** | **0.8940** |
| Gradient Boosting (OHE, No `atemp`) | 20.28 | 31.20 | 0.9669 | 49.09 | 72.13 | 0.8902 |
| Gradient Boosting (Integer Cat) | 20.29 | 31.19 | 0.9669 | 48.36 | 72.18 | 0.8900 |
| Random Forest (Integer Cat) | 11.43 | 19.58 | 0.9870 | 48.54 | 73.69 | 0.8854 |
| **Random Forest (OHE)** | 11.41 | 19.53 | 0.9870 | 50.48 | 75.72 | 0.8790 |
| Random Forest (OHE, No `atemp`) | 11.64 | 20.09 | 0.9863 | 51.41 | 76.73 | 0.8757 |
| **Linear Regression** | 63.86 | 84.74 | 0.7558 | 88.30 | 119.10 | 0.7006 |
| **Baseline (`hr × workingday`)** | 68.82 | 103.91 | 0.6327 | 94.78 | 138.53 | 0.5950 |

**Gradient Boosting (OHE)** reduces holdout **RMSE by 48.8%** (`138.53` → `70.87`) and **MAE by 49.8%** (`94.78` → `47.58`) over the baseline, generalizes better than Random Forest (`Train R² 0.967 → Test 0.894` vs. `0.987 → 0.879`), and outperforms both integer-categorical and `No atemp` ablations. Four slightly negative raw overnight test predictions are clipped to `0.0` at inference in `src/prediction.py`.

### 11.2 Five-Fold TimeSeriesSplit Cross-Validation (`2011-01` – `2012-08`)

| Core Model | CV MAE (Mean ± SD) | CV RMSE (Mean ± SD) | CV $R^2$ (Mean ± SD) | Per-Fold RMSE (1–5) |
| :--- | :---: | :---: | :---: | :--- |
| **Gradient Boosting (OHE)** | **50.72 ± 8.62** | **74.11 ± 11.73** | **0.768 ± 0.119** | `[80.06, 55.79, 77.44, 90.14, 67.14]` |
| Random Forest (OHE) | 53.02 ± 13.19 | 80.64 ± 17.95 | 0.730 ± 0.127 | `[89.60, 57.56, 77.70, 109.70, 68.62]` |
| Linear Regression | 79.06 ± 11.83 | 104.26 ± 15.75 | 0.589 ± 0.090 | `[110.42, 91.01, 81.34, 114.21, 124.31]` |
| Baseline (`hr × workingday`) | 86.79 ± 31.51 | 120.22 ± 39.00 | 0.470 ± 0.239 | `[145.89, 85.50, 63.15, 140.98, 165.55]` |

Gradient Boosting achieved the lowest mean CV RMSE (`74.11 ± 11.73`), highest mean CV $R^2$ (`0.768 ± 0.119`), and lowest cross-fold variance among all four core models, outperforming Random Forest and Linear Regression across all five folds and outperforming the Baseline by wide margins on Folds 1, 2, 4, and 5.

**Fold 3 (`Nov 2011 – Feb 2012`) Diagnosis:** On Fold 3, the Baseline (`RMSE = 63.15`, $R^2 = 0.714$) outperformed every ML model (`77.44` GBR, `77.70` RF, `81.34` LR). Month-by-month audit (`reports/model_improvement_experiment.md`) shows that GBR outperformed the Baseline cleanly during `2011-11` (`52.86` vs. `59.98`) and `2011-12` (`59.95` vs. `70.56`). However, because all `7,246` Fold 3 training rows came strictly from 2011 (`yr = 0`), GBR could not learn any `yr = 1` split and projected early-2011 Winter ridership (`~60–72`/hr) onto `Jan–Feb 2012` (`130.6–143.5`/hr), producing `RMSE 97.86` and `102.39` (under-prediction bias `+69.2` to `+71.2`/hr). Meanwhile, the season-blind Baseline predicted the higher all-2011 mean (`146.7`/hr), so its omitted winter seasonal drop and omitted 2012 growth accidentally offset each other. Once a full annual cycle plus `yr = 1` observations enter training, Fold 5 (`May–Aug 2012`) reaches **`R² = 0.907`** (`RMSE = 67.14`), aligning closely with holdout performance.

![Holdout and 5-Fold TimeSeriesSplit Model Comparison](../visualizations/model_comparison.png)
*Figure 8: Holdout test error and 5-fold TimeSeriesSplit CV RMSE across the four core models, confirming Gradient Boosting (OHE) as the strongest overall and lowest-variance stateless model.*

### 11.3 Controlled Follow-Up Experiment & Independent Audit (Stage 5.1)

To investigate whether the production model could be improved without data leakage or silent modification of production artifacts, Stage 5.1 evaluated four controlled interventions strictly inside the original training window (`timestamp < 2012-09-01`, identical 5-fold `TimeSeriesSplit`): (1) Gradient Boosting hyperparameter tuning (10 configurations), (2) cyclical sine/cosine ablations, (3) timestamp-aligned causal lag and rolling-mean features, and (4) advance-known calendar indicators (`reports/model_improvement_experiment.md`). All experimental models are stored strictly in `models/experimental/` and remain isolated from `models/bike_model.joblib`.

| Model & Contract | Inference Input Contract | 5-Fold CV RMSE (Mean ± SD) | Fold 3 RMSE | Holdout MAE | Holdout RMSE | Holdout $R^2$ | Holdout Mean Bias |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **Original GBR (OHE)** *(Production — Retained)* | Stateless (12 calendar + weather inputs) | `74.11 ± 11.73` | 77.44 | 47.58 | 70.87 | 0.8940 | `+23.23` |
| Tuned GBR *(Experimental — Rejected)* | Stateless (12 calendar + weather inputs) | `72.65 ± 13.09` | 77.23 | 50.95 | 75.01 | 0.8813 | `+29.40` |
| Combined 24h-Ahead Lag + Tuned *(Experimental)* | Rolling 24h-ahead (requires observed `cnt` up to `t − 24h`) | `63.60 ± 13.16` | 49.28 | 41.73 | 63.85 | 0.9140 | `+8.60` |
| **Best Combined 1h-Ahead Lag + Tuned** *(Experimental)* | Rolling 1h-ahead (requires observed `cnt` up to `t − 1h`) | **`50.65 ± 15.54`** | **31.92** | **28.79** | **45.07** | **0.9571** | **`+6.47`** |

*(Additional training-CV-only ablations: multi-harmonic cyclical encoding `82.57 ± 10.87` RMSE; extra calendar indicators `74.59 ± 11.60`; no-sin/cos ablation `71.40 ± 14.38`.)*

![Stage 5.1 Controlled Model Improvement Comparison](../visualizations/model_improvement_comparison.png)
*Figure 9: Stage 5.1 per-fold TimeSeriesSplit RMSE (highlighting Fold 3), mean 5-fold CV RMSE ± SD, and Sep–Dec 2012 holdout RMSE and $R^2$ across stateless and experimental rolling lag contracts.*

An independent read-only forensic audit (`reports/stage_5_1_final_audit.md`) issued a verdict of **`PASS WITH LIMITATIONS`**, verifying **zero temporal leakage** across all `17,379` rows, exact elapsed-hour lag alignment across all `75` gap boundaries (`100%` of gap-entry rows — including Hurricane Sandy's 36-hour outage — received `lag_1h = NaN` and `lag_1h_valid = 0`), and bit-exact metric reproducibility (`< 10⁻⁹`), while establishing four mandatory interpretation guardrails:

1. **Two Distinct Inference Contracts (Not an Apples-to-Apples Comparison):** The production stateless model predicts `cnt(t)` for any hypothetical calendar/weather scenario with zero knowledge of recent ridership, whereas `exp_best_lag1h_gbr.joblib` requires **actual historical rental observations** (`t − 1h`, `t − 2h`, `t − 24h`, `t − 168h`, and causal rolling windows — `168` past hours / 7 full days for full-fidelity inference; `191` hours for 24h-ahead). Consequently, the **36.4% holdout RMSE difference (`70.87 → 45.07`)** measures the information value of adding observed recent demand telemetry (hourly lag-1 autocorrelation $r_1 = 0.8438$) under a rolling 1-hour-ahead operational contract — **not** an apples-to-apples algorithmic improvement over the stateless scenario model, and **not** a recursive multi-step forecast.
2. **Production Model Retained:** Because stateless hyperparameter tuning (`min_samples_leaf=15`, `lr=0.05`, `n_estimators=400`) over-regularized late-2012 rush-hour peaks and degraded holdout RMSE (`75.01` vs. `70.87`), and because the interactive dashboard collects only 12 stateless scenario inputs without a historical demand store, **`models/bike_model.joblib` remains the sole production model**.
3. **Holdout Integrity Disclosure:** Although all Stage 5.1 candidate selection used training-window CV exclusively, evaluating three experimental models alongside the control on Sep–Dec 2012 means **the Sep–Dec 2012 holdout is no longer an untouched blind test set** for any further model selection.
4. **Engineering Prerequisites Before Operational Use:** Experimental lag training currently resides outside the core repository (`scratch/`), fills missing lags with global training medians (`~135.5`/hr) rather than hour-conditional fallbacks, and lacks a dedicated `src/rolling_prediction.py` inference API.

---

# 12. Model Diagnostics and Feature Importance

Holdout predictions track actual rentals closely along the $y = x$ diagonal ($R^2 = 0.8940$) and accurately reproduce both weekday double-peak commuter days and weekend plateaus in the 10-day Sep 10–19, 2012 chronological sample.

![Actual vs. Predicted Holdout Scatter and 10-Day Forecast Sample](../visualizations/actual_vs_predicted.png)
*Figure 10: Holdout Actual versus Predicted scatter (`n = 2,888`) and 10-day forecast overlay (Sep 10–19, 2012).*

**Residual Behavior & Temporal Drift:** Residuals (`actual − predicted`) show a modest positive bias (**mean `+23.23`**, **median `+12.17`**, **SD `66.95`**; **65.9%** within `±50` rentals and **85.8%** within `±100`), reflecting continued late-2012 ridership growth above earlier training averages. Error variance widens during peak rush hours (heteroscedasticity). Holdout MAE is highest in **October 2012** (`55.00`, Hurricane Sandy) and **Light Rain/Snow** (`64.36` vs. `46.49` Clear), and the largest single-hour misses stem from unmarked quasi-holidays (`2012-12-24 08:00` actual `66` vs. predicted `464.6`; `2012-11-23 08:00` `94` vs. `488.8`), partially observed Veterans Day (`2012-11-12 08:00`), and post-Sandy recovery (`2012-10-30 19:00`).

![Holdout Residual Distribution and Residuals vs. Predicted Values](../visualizations/residual_analysis.png)
*Figure 11: Holdout residual histogram and residuals versus predicted scatter illustrating modest positive drift (+23.23) and peak-hour heteroscedasticity.*

**Held-Out Permutation Importance (10 Repeats, Predictive Contribution Only):** Shuffling `hr` increases test RMSE by **`+185.73 ± 2.56`**, followed by `workingday` (**`+49.29`**), `temp` (**`+23.30`**), `weekday` (**`+17.39`**), `hum` (**`+10.23`**), `atemp` (**`+7.23`**), `weathersit` (**`+5.71`**), `mnth` (`+5.37`), `season` (`+4.32`), `windspeed` (`+0.54`), and `holiday` (`+0.31`). Feature `yr` scores **`0.00`** on test permutation strictly because `yr = 1` is constant across Sep–Dec 2012, though tree impurity confirms its major training role.

![Held-Out Permutation Feature Importance and Tree Impurity Importance](../visualizations/feature_importance.png)
*Figure 12: Held-out test permutation importance (RMSE increase) and training tree impurity; permutation scores measure predictive reliance, not causation.*

---

# 13. Streamlit Dashboard Architecture and Features

Built in `app.py` and `src/dashboard_utils.py` with a Deep Teal (`#0F4C5C`) SaaS theme (`.streamlit/config.toml`), the eight-page Streamlit dashboard was verified by automated regression tests and real-browser Chrome QA across `1440×900`, `1280×800`, and `820×1024` viewports (zero horizontal overflow, zero chart overlaps, and zero JS errors). The application operates strictly on local historical 2011–2012 datasets and the serialized stateless model — it does **not** connect to live weather APIs, real-time ridership streams, or operational dispatch systems:

1. **Executive Overview:** Scope callout, four dynamically computed historical KPIs, daily trajectory, hourly and seasonal comparisons, and full-width **Top 5 Busiest** and **Top 5 Quietest Days** tables.
2. **Demand Analytics:** Seven interactive filters (Year, Season, Month, Weekday, Working Day, Weather, Hour Range `0–23`). A data-driven safeguard (`prepare_demand_analytics_aggregation`) automatically switches between **Complete-Day Mode** and **Filtered-Hour Mode** (displaying matching-hour means with an explicit banner and matched-hour tooltips) so partial days never appear as complete daily totals.
3. **Customer Insights:** Segment donut, chronological monthly segment trends, working-day vs. non-working-day faceted hourly curves (using color + dash/marker encoding), weekday/seasonal bars, and Cliff's $\delta$ explanations.
4. **Weather Impact:** Correlation KPIs, non-causality and Category 4 (`n = 3`) caveats, weather-category bars, temperature/humidity/windspeed scatter plots highlighting flagged anomalies, and a category summary table.
5. **Demand Prediction:** Prominent **Historical Scope Notice**, 12 validated user inputs, non-destructive calendar/season/weather consistency warnings, on-demand stateless inference via `models/bike_model.joblib`, training-quartile Demand Tier badges, inspectable normalized payload, and **model-based Weather & Temperature What-If sensitivity scenarios** (not live weather forecasts).
6. **Model Performance:** Five sections from `models/model_metrics.json` and cached holdout inference — model comparison (with green inverse-delta `-48.8%` RMSE indicator) and 5-fold CV, Actual vs. Predicted + 10-day overlay, residual histogram + summary table, permutation importance, and error analysis by hour, weather, and Top 10 misses.
7. **Business Recommendations:** System-wide scope guardrail and five structured Finding → Evidence → Proposed Action → Projected Benefit cards.
8. **About the Project:** Objectives, official UCI citation and CC BY 4.0 vs. code license distinction, methodology, limitations, future roadmap, and architecture table.

![CycleSense Executive Overview Dashboard Page](../visualizations/dashboard_screenshots/01_executive_overview.png)
*Figure 13: Real-browser Chrome capture (`1440×900`) of Executive Overview showing dynamically computed historical KPIs, temporal patterns, and full-width Busiest & Quietest Days tables.*

![CycleSense Demand Prediction and What-If Sensitivity Page](../visualizations/dashboard_screenshots/05_demand_prediction.png)
*Figure 14: Real-browser Chrome capture (`1440×900`) of Demand Prediction showing the historical scope warning, 12-input form, stateless scenario forecast (`813` rentals/hr), and model-based What-If sensitivity charts.*

![CycleSense Model Performance and Diagnostic Evaluation Page](../visualizations/dashboard_screenshots/06_model_performance.png)
*Figure 15: Real-browser Chrome capture (`1440×900`) of Model Performance displaying the green `-48.8%` RMSE improvement indicator, holdout/CV charts, residual diagnostics, permutation importance, and error analysis.*

---

# 14. Key Business Findings and Recommendations

All recommendations below represent **proposed system-wide operational planning actions** grounded in 2011–2012 historical city-wide counts. They have not been field-tested in live operations and represent projected operational hypotheses rather than proven real-world gains or station-level rebalancing instructions:

1. **Weekday Rush-Hour Scheduling** — **Finding:** Working-day demand concentrates sharply in bimodal rush hours and drops near zero overnight. **Evidence:** Working days average `477.0`/hr at `08:00` and `525.3–492.2`/hr at `17:00–18:00`, versus `6.4`/hr at `04:00`. **Proposed Action:** Front-load system-wide fleet readiness before `07:00` and `16:00` Monday–Friday and schedule routine servicing during `01:00–05:00`. **Projected Benefit:** Stronger commuter peak availability with minimal maintenance disruption.
2. **Weekend Leisure Readiness** — **Finding:** Non-working days shift completely to a midday leisure plateau. **Evidence:** Non-working demand peaks at `13:00` (`372.7`/hr) across `11:00–17:00`; 4 of the 5 busiest historical days were mild Saturdays (`>8,290`/day). **Proposed Action:** Shift weekend/holiday operational readiness to `10:00–17:00` instead of repeating weekday early-morning shifts. **Projected Benefit:** Tighter staffing alignment with midday weekend demand without early-morning over-staffing.
3. **Seasonal Capacity Scaling** — **Finding:** Demand more than doubles from Winter to Summer alongside strong annual expansion. **Evidence:** Summer (`5,644`/day) is `2.17×` Winter (`2,604`/day; $p = 4.11 \times 10^{-54}$, $\eta_H^2 = 0.341$), Spring and Fall match statistically ($p_{\text{Holm}} = 0.0908$), and volume rose `+64.88%` in 2012. **Proposed Action:** Ramp active fleet capacity ahead of May–October, manage Spring/Fall as a shared shoulder tier, and concentrate major overhauls in December–February. **Projected Benefit:** Lower winter overhead and smoother spring peak readiness.
4. **Weather & Disruption Readiness** — **Finding:** Meteorology and unencoded shocks drive sharp demand swings and the largest forecast misses. **Evidence:** Temperature correlates positively (`r = +0.405` hourly / `+0.628` daily) and Light Rain/Snow drops volume `-45.5%`, yet registered riders generate `85.6%` of wet-weather rides; Hurricane Sandy (`22` rides) and unmarked holiday eves caused top model misses. **Proposed Action:** In a future retrained deployment, pair short-term weather forecasts with hourly demand predictions, add quasi-holiday and severe-storm flags, and maintain core commuter readiness in light rain. **Projected Benefit:** Faster weather adaptation and fewer quasi-holiday staffing mismatches.
5. **Differentiated Customer Strategy** — **Finding:** Aggregate daily parity masks opposing commuter and leisure segments. **Evidence:** Registered riders (`81.2%` share) log `+1,019`/day more on working days ($\delta = +0.380$); casual riders surge `2.26×` on non-working days ($\delta = -0.515$) and `3.52×` from Winter to Summer. **Proposed Action:** Prioritize weekday rush-hour and wet-weather reliability for subscriber retention while running Spring–Summer weekend casual-to-member conversion campaigns during `11:00–17:00`. **Projected Benefit:** Higher subscriber retention and stronger seasonal membership conversion.

---

# 15. Technical Architecture and Tools Used

| Component | Repository Path | Role |
| :--- | :--- | :--- |
| **Raw & Clean Data** | `data/raw/`, `data/processed/` | Immutable UCI CSVs and validated enriched outputs |
| **Data & ML Modules** | `src/preprocessing.py`, `validate_data.py`, `train_model.py`, `prediction.py` | Non-destructive cleaning, 9-check validation, deterministic training, stateless inference API |
| **Production & Experimental Artifacts** | `models/bike_model.joblib`, `models/model_metrics.json`, `models/experimental/*` | Production stateless pipeline & metrics; isolated Stage 5.1 experimental lag artifacts & JSON results |
| **Notebooks, Reports & Presentation** | `notebooks/03..05_*.ipynb`, `reports/*.md`, `scripts/create_presentation.py`, `reports/CycleSense_Project_Presentation.pptx` | Executed notebooks, technical & audit reports, portable presentation generator & 8-slide `.pptx` |
| **Dashboard & Tests** | `app.py`, `src/dashboard_utils.py`, `src/test_demand_analytics.py` | Eight-page Streamlit UI, zero-hash `@st.cache_data` bundles, 7-scenario regression suite |

**Tools:** Python 3.11+ (verified on `3.11.8`), Pandas `2.3.2`, NumPy `2.3.3`, SciPy `1.16.2`, Scikit-learn `1.7.2`, Joblib `1.5.2`, Matplotlib `3.10.6`, Seaborn `0.13.2`, Plotly `7.2.0`, Streamlit `1.68.0`, `python-pptx 1.0.2`, and `Pillow 11.3.0`. Eliminating redundant DataFrame hashing via zero-argument cached view bundles reduced full 8-page `AppTest` runtime from `94s` to `24s` (~4× faster) while keeping interactive filters and model-based scenario predictions responsive.

---

# 16. Limitations and Risks

1. **Historical Calibration (2011–2012 Only):** Model weights reflect 2011–2012 Washington, D.C. adoption (`+64.88%` YoY) and cannot predict contemporary demand or power real-time operations without retraining on current data.
2. **No Station-Level Granularity:** System-wide aggregates cannot detect dock-level stockouts, individual station demand, or corridor flows.
3. **Temporal Drift & Unmarked Events:** Production holdout residuals exhibit `+23.23`/hr mean under-prediction from late-2012 growth, and largest misses occur on unmarked quasi-holidays and severe storm recoveries.
4. **Sparsity & Sensor Artifacts:** `weathersit = 4` has `3` hourly rows (`0` in test), `165` hourly slots remain missing, `22` zero-humidity rows exist on `2011-03-10`, and `2,180` rows report zero windspeed.
5. **Autocorrelation & Observational Scope:** Serial autocorrelation ($r_1 = 0.8486$) makes i.i.d. $p$-values anti-conservative, and correlations/permutation scores do not prove causation.
6. **Stage 5.1 Experimental Lag & Holdout Governance Caveats:** Experimental lag pipelines require `168` hours (1h-ahead) or `191` hours (24h-ahead) of actual observed `cnt` history, evaluate rolling 1-step-ahead rather than recursive multi-step accuracy, rely on global median lag imputation (`~135.5`/hr), and cannot drop into the stateless dashboard without a dedicated API and stateful history store. Moreover, because three experimental candidates were evaluated alongside the control on Sep–Dec 2012, that holdout is no longer an untouched blind test set for further model selection.

---

# 17. Future Enhancements

1. **Station-Level & Geospatial Modeling:** Incorporate station trip logs and GBFS dock feeds for corridor and dock-availability forecasting.
2. **Productionizing Rolling Lag Forecasting (Building on Stage 5.1):** Package the verified experimental lag pipeline (`RMSE 45.07`, $R^2 = 0.9571$) into a repository-tracked `src/train_rolling_model.py` script and self-contained `src/rolling_prediction.py` API with hour-and-workingday conditional gap fallback, automated causality unit tests, a persistent 7-day demand store, and a separate rolling-forecast dashboard mode (distinct from stateless What-If scenario prediction).
3. **Quasi-Holiday & Storm Flags:** Add holiday-eve, school-break, civic-event, and NWS severe-weather indicators to reduce shock-day misses.
4. **Uncertainty Intervals & Drift Monitoring:** Add quantile/conformal prediction intervals and scheduled retraining pipelines on contemporary ridership streams to track growth drift.

---

# 18. Conclusion

**CycleSense — Bike-Sharing Demand Analysis & Forecasting System** delivers a rigorous, reproducible end-to-end analytical workflow across **3,292,679** historical Washington, D.C. bike-sharing trips. Non-destructive preprocessing preserved every anomaly and missing time interval transparently (`9/9` QA checks); exploratory and non-parametric statistical analyses demonstrated how opposing commuter and leisure segments cancel in daily totals while establishing a clear three-tier seasonal structure; and chronological machine learning produced a serialized stateless **Gradient Boosting (OHE)** production pipeline (`models/bike_model.joblib`) achieving holdout **`MAE = 47.58`**, **`RMSE = 70.87`** (`-48.8%` vs. baseline), and **`R² = 0.8940`**, alongside the lowest mean 5-fold `TimeSeriesSplit` CV error (`74.11 ± 11.73`, outperforming RF and LR in all 5 folds and the baseline in 4 of 5 folds). A controlled Stage 5.1 follow-up experiment and independent forensic audit (`PASS WITH LIMITATIONS`) confirmed retaining the stateless production model for interactive scenario planning while demonstrating experimentally that causal lag features under a separate rolling 1-hour-ahead contract reach holdout `RMSE = 45.07` ($R^2 = 0.9571$). Exposed through a real-browser-verified eight-page Streamlit dashboard and an eight-slide presentation, CycleSense provides a transparent, reproducible benchmark for system-wide historical bike-sharing demand analysis and scenario forecasting.

---

# 19. References

1. Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894
2. Fanaee-T, H., & Gama, J. (2013). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence*, 2(2–3), 113–127 (pp. 1–15, Springer Berlin Heidelberg). https://doi.org/10.1007/s13748-013-0040-3
3. **Dataset Licensing Note:** The UCI Bike Sharing Dataset (`data/raw/` and cleaned derivatives in `data/processed/`) is distributed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license (https://creativecommons.org/licenses/by/4.0/). This license applies solely to the UCI dataset and is separate from CycleSense's own source code, notebooks, dashboard, and written documentation (for which no separate software license file has been assigned yet by the repository author).
4. Romano, J., Kromrey, J. D., Coraggio, J., & Skowronek, J. (2006). Appropriate statistics for ordinal level data. *Annual Meeting of the Florida Association of Institutional Research*.
5. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830; Virtanen, P., et al. (2020). SciPy 1.0. *Nature Methods*, 17, 261–272; Pandas, Plotly, and Streamlit official documentation.
