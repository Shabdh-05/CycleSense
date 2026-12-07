# CycleSense — Machine Learning Model Training & Evaluation Report

## 1. Problem Definition

The goal of this phase is to design, train, validate, compare, and serialize a reproducible supervised machine learning regression engine that forecasts **total hourly bike-sharing demand** (`cnt`) for the **CycleSense** system using historical Capital Bikeshare records (2011–2012) from `data/processed/bikes_hourly_clean.csv` (`17,379 × 30`).

---

## 2. Target Variable & Target-Leakage Prevention

- **Target variable:** `cnt` (total hourly bike rentals, `min = 1`, `max = 977`, `mean = 189.46`, `median = 142.0`).
- **Explicitly excluded columns (zero target leakage):**
  - `casual` and `registered` — excluded strictly because `cnt = casual + registered` identically; including either would constitute direct target leakage.
  - `instant` — sequential row identifier with no predictive meaning.
  - Raw `dteday` and `timestamp` — excluded as direct model predictors (`timestamp` is used strictly for chronological sorting and time-based splitting).
  - Redundant human-readable display labels (`season_label`, `year_label`, `weekday_name`, `weather_label`), linearly equivalent weather columns (`temperature_c`, `feels_like_c`, `humidity_percent`, `windspeed_original_units`), and audit flags — excluded from model inputs so inference requires a single unambiguous 12-feature input schema.

---

## 3. Feature Selection

All machine learning pipelines take the **12 core raw-scale predictors** as input:

| Feature | Type / Range | Rationale for Inclusion |
| :--- | :--- | :--- |
| `season` | `int` (`1–4`) | Captures major seasonal demand regimes (Winter trough vs. Summer peak; Kruskal–Wallis $\eta_H^2 = 0.341$). |
| `yr` | `int` (`0–1`) | Captures the `+64.9%` year-over-year system adoption shift from 2011 to 2012. |
| `mnth` | `int` (`1–12`) | Captures finer monthly seasonality beyond broad 4-season buckets. |
| `hr` | `int` (`0–23`) | Primary driver of intraday demand shape (commuter peaks vs. overnight trough). |
| `holiday` | `int` (`0–1`) | Identifies official Washington, D.C. public holidays where commuting drops. |
| `weekday` | `int` (`0–6`) | Distinguishes individual weekdays and weekend days (`0 = Sunday` .. `6 = Saturday`). |
| `workingday` | `int` (`0–1`) | Separates bimodal commuter days from unimodal weekend/holiday leisure days. |
| `weathersit` | `int` (`1–4`) | Captures precipitation and cloud/fog conditions (`-45.5%` drop in Light Rain/Snow). |
| `temp` | `float` (`[0, 1]`) | Strongest meteorological correlate with hourly demand (`r = +0.405`). |
| `atemp` | `float` (`[0, 1]`) | Feels-like temperature; retained after ablation confirmed slight holdout RMSE gain (`70.87` vs. `72.13`). |
| `hum` | `float` (`[0, 1]`) | Second strongest weather correlate (`r = -0.323` hourly). |
| `windspeed` | `float` (`[0, 1]`) | Retains ambient wind information (small predictive contribution, `+0.54` RMSE permutation importance). |

---

## 4. Feature Engineering (`src.prediction.BikeFeatureEngineer`)

Encapsulated inside a stateless, row-wise Scikit-learn transformer (`BikeFeatureEngineer`) to guarantee identical training and inference behavior with zero future leakage:

- **Cyclical Temporal Encodings:**
  - `hr_sin`, `hr_cos` (`period = 24`) — preserves circular adjacency between `23:00` and `00:00`.
  - `mnth_sin`, `mnth_cos` (`period = 12`) — preserves circular adjacency between December (`12`) and January (`1`).
  - `weekday_sin`, `weekday_cos` (`period = 7`) — preserves circular wraparound between Saturday (`6`) and Sunday (`0`).
- **Deterministic Calendar Indicators:**
  - `is_weekend`: `1` if `weekday` in `{0, 6}`, else `0`.
  - `is_commute_window`: `1` if `workingday == 1` and `hr` in `{7, 8, 9, 16, 17, 18, 19}`, else `0`.
- **Categorical Encoding:** Nominal categoricals (`season`, `weathersit`, `weekday`) are One-Hot Encoded via `OneHotEncoder(handle_unknown="ignore")` inside a Scikit-learn `ColumnTransformer` (for Linear Regression, `mnth` and `hr` are also One-Hot Encoded with `StandardScaler` on numeric columns).
- **Ablation Study (`temp` + `atemp` vs. `temp` only):** Although `temp` and `atemp` are strongly collinear (`r = 0.988`), removing `atemp` degraded holdout test RMSE on both tree ensembles—Gradient Boosting RMSE worsened from **`70.87` → `72.13`** (`MAE 47.58 → 49.09`) and Random Forest RMSE worsened from **`75.72` → `76.73`** (`MAE 50.48 → 51.41`). Both thermal features are therefore retained in the final tree pipeline.

---

## 5. Data Splitting Strategy

- **Strict Chronological Holdout Split** (no random `train_test_split`, dataset explicitly sorted by `timestamp`):
  - **Training set (`timestamp < 2012-09-01`):** **`14,491` rows (`83.38%`)** spanning `2011-01-01 00:00:00` to `2012-08-31 23:00:00` (mean `cnt = 179.34`, median `135.0`).
  - **Testing set (`timestamp >= 2012-09-01`):** **`2,888` rows (`16.62%`)** spanning `2012-09-01 00:00:00` to `2012-12-31 23:00:00` (mean `cnt = 240.23`, median `193.0`).
- All transformers, encoders, scalers, and estimators were fitted **exclusively on the training set** via Scikit-learn `Pipeline` and `ColumnTransformer`.

---

## 6. Baseline Methodology

The reference baseline (`HourlyWorkingdayBaseline`) computes the historical training-set mean `cnt` grouped by `(hr, workingday)` with a safe fallback hierarchy (`(hr, workingday)` mean → `hr` mean → global training mean) for any unseen combination.

- **Holdout Test Performance:** `MAE = 94.78`, `RMSE = 138.53`, `R² = 0.5950`.
- Explaining `59.5%` of variance with only `(hr, workingday)` confirms EDA's finding that intraday commuter vs. leisure timing is the foundational driver of demand—while leaving `40.5%` of variance unexplained (due to year-over-year growth, seasonality, temperature, and weather).

---

## 7. Models Trained & Categorical Handling Comparison

Four core approaches were trained and benchmarked (with reproducible `random_state = 42`), alongside explicit categorical-encoding comparisons (One-Hot vs. raw integer codes) for tree models:

1. **Baseline (`hr × workingday` historical mean)**
2. **Linear Regression:** `BikeFeatureEngineer` + `StandardScaler` (numeric) + `OneHotEncoder(drop="first")` (`season`, `weathersit`, `weekday`, `mnth`, `hr`).
3. **Random Forest Regressor (`n_estimators=200`, `min_samples_leaf=2`, `random_state=42`):** Evaluated with both One-Hot Encoded nominal categoricals (`season`, `weathersit`, `weekday`) and raw integer codes.
4. **Gradient Boosting Regressor (`n_estimators=250`, `learning_rate=0.08`, `max_depth=5`, `min_samples_leaf=5`, `subsample=0.85`, `random_state=42`):** Evaluated with both One-Hot Encoded nominal categoricals and raw integer codes.

---

## 8. Evaluation Metrics & Holdout Comparison (Sep–Dec 2012, $n = 2,888$)

### Plain-Language Metric Definitions
- **MAE (Mean Absolute Error):** Average absolute error in hourly rentals; directly interpretable as typical prediction miss.
- **RMSE (Root Mean Squared Error):** Square root of mean squared errors; penalizes large peak-hour and event misses more heavily than MAE.
- **$R^2$ (Coefficient of Determination):** Fraction of variance in test hourly rentals explained by the model (`1.0` = perfect).

### Holdout Performance Table

| Model | Train MAE | Train RMSE | Train $R^2$ | Test MAE | Test RMSE | Test $R^2$ | Raw Neg. Test Preds |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gradient Boosting (OHE)** *(Selected)* | **20.27** | **31.09** | **0.9671** | **47.58** | **70.87** | **0.8940** | **4** |
| Gradient Boosting (OHE, No `atemp`) | 20.28 | 31.20 | 0.9669 | 49.09 | 72.13 | 0.8902 | 23 |
| Gradient Boosting (Integer Cat) | 20.29 | 31.19 | 0.9669 | 48.36 | 72.18 | 0.8900 | 12 |
| Random Forest (Integer Cat) | 11.43 | 19.58 | 0.9870 | 48.54 | 73.69 | 0.8854 | 0 |
| **Random Forest (OHE)** | 11.41 | 19.53 | 0.9870 | 50.48 | 75.72 | 0.8790 | 0 |
| Random Forest (OHE, No `atemp`) | 11.64 | 20.09 | 0.9863 | 51.41 | 76.73 | 0.8757 | 0 |
| **Linear Regression** | 63.86 | 84.74 | 0.7558 | 88.30 | 119.10 | 0.7006 | 36 |
| **Baseline (`hr × workingday`)** | 68.82 | 103.91 | 0.6327 | 94.78 | 138.53 | 0.5950 | 0 |

- **Improvement over Baseline:** **Gradient Boosting (OHE)** cuts holdout **RMSE by 48.8%** (`138.53 → 70.87`) and **MAE by 49.8%** (`94.78 → 47.58`), boosting **$R^2$ from `0.5950` to `0.8940`**.
- **Categorical Encoding Insight:** One-Hot Encoding nominal categoricals (`season`, `weathersit`, `weekday`) improved Gradient Boosting holdout RMSE (`72.18 → 70.87`), whereas Random Forest performed slightly better with raw integer codes (`73.69` vs. `75.72`) because shallow feature subsampling across one-hot splits slightly reduces split efficiency in bagged trees.
- **Non-Negative Clipping at Inference:** The 4 slightly negative raw test predictions from Gradient Boosting (occurring during near-zero overnight hours) are clipped at `0.0` inside `src/prediction.py`.

---

## 9. Time-Series Cross-Validation Results (5-Fold `TimeSeriesSplit`)

Executed strictly inside the training set (`2011-01-01` – `2012-08-31`) with expanding training windows and zero future leakage:

- **Fold 1:** Train `2011-01-01..2011-04-15` ($n=2,416$) → Val `2011-04-15..2011-07-25` ($n=2,415$)
- **Fold 2:** Train `2011-01-01..2011-07-25` ($n=4,831$) → Val `2011-07-25..2011-11-03` ($n=2,415$)
- **Fold 3:** Train `2011-01-01..2011-11-03` ($n=7,246$) → Val `2011-11-03..2012-02-12` ($n=2,415$)
- **Fold 4:** Train `2011-01-01..2012-02-12` ($n=9,661$) → Val `2012-02-12..2012-05-23` ($n=2,415$)
- **Fold 5:** Train `2011-01-01..2012-05-23` ($n=12,076$) → Val `2012-05-23..2012-08-31` ($n=2,415$)

| Model | CV MAE (Mean ± SD) | CV RMSE (Mean ± SD) | CV $R^2$ (Mean ± SD) | Per-Fold RMSE (Folds 1–5) | Per-Fold $R^2$ (Folds 1–5) |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Gradient Boosting (OHE)** | **50.72 ± 8.62** | **74.11 ± 11.73** | **0.768 ± 0.119** | `[80.06, 55.79, 77.44, 90.14, 67.14]` | `[0.710, 0.857, 0.570, 0.795, 0.907]` |
| Random Forest (OHE) | 53.02 ± 13.19 | 80.64 ± 17.95 | 0.730 ± 0.127 | `[89.60, 57.56, 77.70, 109.70, 68.62]` | `[0.637, 0.848, 0.567, 0.697, 0.903]` |
| Linear Regression | 79.06 ± 11.83 | 104.26 ± 15.75 | 0.589 ± 0.090 | `[110.42, 91.01, 81.34, 114.21, 124.31]` | `[0.448, 0.619, 0.526, 0.672, 0.682]` |
| Baseline (`hr × workingday`) | 86.79 ± 31.51 | 120.22 ± 39.00 | 0.470 ± 0.239 | `[145.89, 85.50, 63.15, 140.98, 165.55]` | `[0.037, 0.664, 0.714, 0.500, 0.436]` |

### Temporal Stability Discussion
- **Performance varies across historical regimes:** Early Fold 1 trains only on Winter/early Spring before validating on Summer (`GBR R² = 0.710`), and Fold 3 (`Nov 2011 – Feb 2012`) crosses the **2011 → 2012 boundary** where all `7,246` training rows belong exclusively to 2011 (`yr = 0`) while validation extends into early 2012 (`yr = 1`, `GBR R² = 0.570`).
- **Strong stability once a full seasonal + year cycle is learned:** In Fold 5 (`May–Aug 2012`), Gradient Boosting reaches **`R² = 0.907` (`RMSE = 67.14`)**, closely matching our final holdout test (`Sep–Dec 2012`: **`R² = 0.894`, `RMSE = 70.87`**).
- **Overall superiority and Fold 3 baseline interpretation:** Gradient Boosting achieved the lowest mean 5-fold CV RMSE (**`74.11 ± 11.73`**) and lowest cross-fold variance (`RMSE SD = 11.73` vs. `17.95` for Random Forest), outperforming Random Forest and Linear Regression across all five folds and outperforming the `hr × workingday` baseline in **four of five folds** (Folds 1, 2, 4, and 5). On **Fold 3**, the baseline achieved a lower RMSE (**`63.15`** vs. **`77.44`** for Gradient Boosting): because Fold 3 training contained only 2011 data (`yr = 0`), Gradient Boosting projected early-2011 winter demand levels onto Jan–Feb 2012 (despite beating the baseline in Nov–Dec 2011), whereas the season-blind baseline benefited from accidental error cancellation between its omitted winter seasonal drop and omitted 2012 growth—not evidence that the baseline is a better overall model (detailed month-by-month audit in `reports/model_improvement_experiment.md`).

---

## 10. Visual Analysis & Error Diagnostics

Five evaluation figures were generated and saved in `visualizations/`:

1. **`model_comparison.png`:** Visualizes the step-change improvement from Baseline (`RMSE 138.5`) and Linear Regression (`119.1`) to tree ensembles, with Gradient Boosting achieving both the lowest holdout error (`70.87`) and tightest CV error bars (`74.11 ± 11.73`).
2. **`actual_vs_predicted.png`:** Scatter plot aligns tightly along the `y = x` diagonal (`R² = 0.8940`), and the 10-day chronological overlay (`Sep 10–19, 2012`) shows the model accurately tracking both weekday double-peak commuter days and weekend unimodal plateaus.
3. **`residual_analysis.png`:** Residuals are unimodal with a modest positive bias (`mean = +23.23`, `median = +12.17`, `std = 66.95`), indicating slight under-prediction during late-2012 peak months as ridership continued growing above the 2011–Aug 2012 training average. Residuals vs. Predicted also reveals **heteroscedasticity**—absolute error spread widens during high-demand peak hours (`400–800` rentals/hr), consistent with count data variance scaling with demand magnitude.
4. **`prediction_error_analysis.png`:** Pinpoints **where** large errors occur:
   - **By hour:** Largest working-day MAE occurs during peak commute hours (`08:00`, `17:00–18:00`), whereas non-working-day MAE peaks at midday (`12:00–16:00`) — proportional to baseline hourly volume.
   - **By month:** **October 2012** has the highest test MAE (`55.00` vs. `44.05` in September), driven by **Hurricane Sandy (`2012-10-29`–`30`)**.
   - **By weather:** **Light Rain / Snow** shows higher MAE (`64.36`) than Clear (`46.49`) or Mist/Cloudy (`45.96`), because warm-weather rush-hour commuters sometimes still ride through light rain.
   - **Largest single-hour errors:** Unmarked "quasi-holidays" (`2012-12-24 08:00` Christmas Eve: actual `66` vs. predicted `464.6`; `2012-11-23 08:00` Day after Thanksgiving: actual `94` vs. predicted `488.8`), partially observed federal holidays (`2012-11-12 08:00` Veterans Day: actual `540` vs. predicted `204.3`), and post-storm recovery (`2012-10-30 19:00` after Hurricane Sandy: actual `115` vs. predicted `450.8`).

---

## 11. Feature Importance & Interpretation (`feature_importance.png`)

> **Interpretation Caveat:** Permutation importance and tree impurity reduction measure predictive contribution within this dataset—they do **not** prove causal effects.

### Held-Out Test Permutation Importance (10 Repeats, RMSE Increase When Shuffled)

| Rank | Raw Feature | Mean RMSE Increase | Std Dev | Interpretation Connected to EDA |
| :---: | :--- | ---: | ---: | :--- |
| 1 | **`hr`** | **+185.73** | ±2.56 | Dominant predictor; drives the intraday demand curve (`6.4`/hr at 04:00 vs. `461.5`/hr at 17:00). |
| 2 | **`workingday`** | **+49.29** | ±1.47 | Essential interaction with `hr`, separating bimodal weekday commuting from unimodal weekend leisure. |
| 3 | **`temp`** | **+23.30** | ±0.76 | Strongest weather predictor (matches EDA `r = +0.405` hourly / `+0.628` daily). |
| 4 | **`weekday`** | **+17.39** | ±0.59 | Captures Friday afternoon / Saturday / Sunday shifts beyond binary `workingday`. |
| 5 | **`hum`** | **+10.23** | ±0.78 | Captures negative demand association under damp/high-humidity conditions (`r = -0.323`). |
| 6 | **`atemp`** | **+7.23** | ±0.23 | Contributes complementary feels-like thermal signal alongside `temp`. |
| 7 | **`weathersit`** | **+5.71** | ±0.57 | Distinguishes clear/cloudy hours from precipitation (`-45.5%` drop in Light Rain/Snow). |
| 8 | **`mnth`** | **+5.37** | ±0.48 | Captures intra-seasonal monthly trajectory (Sep peak → Dec decline). |
| 9 | **`season`** | **+4.32** | ±0.28 | Reinforces broad seasonal regimes (Fall vs. Winter in test period). |
| 10 | **`windspeed`** | **+0.54** | ±0.16 | Minimal incremental signal once temperature, humidity, and weather code are included. |
| 11 | **`holiday`** | **+0.31** | ±0.08 | Small aggregate contribution due to rarity (`2.9%` of hours) and overlap with `workingday = 0`. |
| 12 | **`yr`** | **0.00*** | ±0.00 | *Constant (`yr = 1`) across all Sep–Dec 2012 test rows; highly important during training (`+64.9%` YoY growth) as confirmed in the tree impurity panel.* |

---

## 12. Limitations

1. **Historical Calibration Only (2011–2012):** Trained exclusively on 2011–2012 Capital Bikeshare logs (`yr ∈ {0, 1}`). This model **does not predict current 2026 demand** without retraining on contemporary fleet, population, and ridership data.
2. **System-Wide Aggregate Only (No Station-Level Forecasts):** Predicts city-wide total hourly rentals across Washington, D.C., not station-level arrivals, departures, or dock stockouts.
3. **Unmodeled External Events & Quasi-Holidays:** Calendar flags lack non-federal holiday eves (Christmas Eve, Black Friday), special city events, transit strikes, and multi-day storm aftermath indicators (Hurricane Sandy).
4. **Rare Extreme Weather (`weathersit = 4`):** Only 3 hourly training observations exist for category 4 (`0` in test), limiting reliability under severe storms.
5. **No Autoregressive Lag Features (Stateless Production Contract):** Intentionally omitted lag targets (`cnt_{t-1}`) to keep the production inference engine stateless and directly usable for scenario forecasting from calendar + weather inputs alone without live telemetry or gap-interpolation issues across the `165` missing hourly intervals. *(Timestamp-aligned rolling lag models were later evaluated separately as research-only artifacts in `models/experimental/` and documented in `reports/model_improvement_experiment.md` and `reports/stage_5_1_final_audit.md`; they are not connected to the production pipeline or dashboard.)*

---

## 13. Final Model Selection & Justification

**Selected Model:** **`Gradient Boosting (OHE)`** — serialized as a complete Scikit-learn `Pipeline` (`BikeFeatureEngineer → ColumnTransformer → GradientBoostingRegressor`) at `models/bike_model.joblib`, accompanied by `models/model_metrics.json`, `models/feature_metadata.json`, and reusable inference API `src/prediction.py`.

**Justification:**
- **Best chronological holdout accuracy:** Lowest MAE (`47.58`), lowest RMSE (`70.87`), and highest $R^2$ (`0.8940`) across all 8 tested configurations.
- **Best temporal generalization & stability:** Lowest mean 5-fold `TimeSeriesSplit` RMSE (`74.11 ± 11.73`) and highest mean CV $R^2$ (`0.768 ± 0.119`), outperforming Random Forest and Linear Regression across all five folds and outperforming the `hr × workingday` baseline in four of five folds (with the baseline's lower Fold 3 RMSE of `63.15` vs. `77.44` resulting from the unseen `2011 → 2012` year-regime shift and accidental error cancellation rather than superior overall performance).
- **Better bias-variance balance than Random Forest:** Exhibits substantially smaller train-to-test gap (`Train R² 0.967 → Test R² 0.894`) than Random Forest (`0.987 → 0.879`) while producing a compact, fast serialized artifact suitable for interactive dashboard inference in the next phase.
