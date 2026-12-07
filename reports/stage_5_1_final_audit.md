# CycleSense — Stage 5.1 Final Independent Technical Audit

## 1. Executive Verdict

**VERDICT: `PASS WITH LIMITATIONS`**

An independent, read-only forensic audit of the Stage 5.1 lag-feature forecasting experiment verified **zero temporal target leakage**, **exact calendar-timestamp lag alignment across all 17,379 hourly records and 75 gap boundaries**, **exact 5-fold chronological cross-validation integrity**, and **bit-accurate metric reproducibility (`< 1e-9`) directly from the serialized experimental `.joblib` models**.

The verdict is **`PASS WITH LIMITATIONS`** (rather than an unconditional `PASS`) due to six governance, evaluation, and engineering caveats that must be understood before building any operational rolling-forecasting feature:
1. Evaluating three experimental candidates on the Sep–Dec 2012 holdout slightly weakens its strictly single-use "untouched" status for future stateless model selection.
2. The experimental training script currently lives outside the repository (`scratch/run_stage51_experiments.py`) and lacks a self-contained inference API matching `src/prediction.py`.
3. The `-36.4%` holdout RMSE reduction (`70.87 → 45.07`) compares **two different inference contracts** (stateless vs. rolling 1-hour-ahead autoregressive) and is not an apples-to-apples algorithmic benchmark.
4. Missing lag values are filled with global training medians (`~135.5` rentals/hr) rather than hour-conditional fallbacks.
5. Evaluation measures **rolling 1-step-ahead** (and 24-hour-ahead) accuracy using actual incoming demand, not recursive multi-step forecasting.
6. The current Streamlit dashboard (`app.py`) cannot support lag-based inference without a dedicated UI workflow and stateful historical demand store.

---

## 2. Scope of Read-Only Inspection & Forensic Execution

The following artifacts were directly inspected without modifying any existing file:
- `src/train_model.py` and `src/prediction.py`
- `notebooks/05_model_training.ipynb`
- `reports/model_improvement_experiment.md`
- `models/experimental/experiment_results.json` and `models/experimental/experimental_metadata.json`
- `models/experimental/exp_best_lag1h_gbr.joblib`, `exp_best_lag24h_gbr.joblib`, `exp_best_stateless_gbr.joblib`, and `models/bike_model.joblib`
- Experimental training script: `scratch/run_stage51_experiments.py` (outside repository root — flagged in Section 8)

All causal lag checks, gap-boundary alignments, CV fold boundary checks, Baseline refits, and holdout `.joblib` predictions were independently executed via a read-only audit script against `data/processed/bikes_hourly_clean.csv`.

---

## 3. Temporal Leakage Audit

### 3.1 Exact Lag Causality (Exhaustive 17,379-Row Check)
In `run_stage51_experiments.py` (`build_feature_table`, lines 103–117), lags are constructed via exact timestamp lookup (`shifted_ts = df["timestamp"] - pd.Timedelta(hours=hours_back)` -> `ts_series.reindex(shifted_ts)`). Exhaustive row-by-row verification across all **17,379** observations confirmed **0 mismatches**:

| Lag Feature | Formula Audited | Mismatches (of 17,379) | Total `NaN`s | Strictly `< t`? |
| :--- | :--- | :---: | ---: | :---: |
| `lag_1h` | `cnt(t − 1h)` | `0` | `76` | **Yes** |
| `lag_2h` | `cnt(t − 2h)` | `0` | `87` | **Yes** |
| `lag_24h` | `cnt(t − 24h)` | `0` | `160` | **Yes** |
| `lag_48h` | `cnt(t − 48h)` | `0` | `199` | **Yes** |
| `lag_168h` | `cnt(t − 168h)` | `0` | `304` | **Yes** |

### 3.2 Rolling Mean Causality (Strict Exclusion of Target `cnt(t)`)
In lines 120–130, `ts_series` is reindexed onto a complete hourly grid (`full_grid`), then explicitly shifted backward before rolling:
- `roll_mean_24h = grid_cnt.shift(1).rolling(24, min_periods=6).mean()` → strictly `[t − 24h, t − 1h]`.
- `roll_mean_168h = grid_cnt.shift(1).rolling(168, min_periods=24).mean()` → strictly `[t − 168h, t − 1h]`.
- `roll_mean_168h_d1 = grid_cnt.shift(24).rolling(168, min_periods=24).mean()` → strictly `[t − 191h, t − 24h]`.

Independent recomputation across **567 audited timestamps** (the first 200 rows, 300 random rows, and **all 75 gap-entry rows**) yielded **0 mismatches** (tolerance $10^{-9}$), proving that neither the current target `cnt(t)` nor any future target value `cnt(> t)` enters any rolling window.

### 3.3 Safety of Global Feature Table Construction Before Cross-Validation
`build_feature_table(hourly)` runs once before `TimeSeriesSplit` and before the `2012-09-01` split:
- **Lag & Rolling Features:** **Safe.** Because every lookup and shifted rolling mean is purely backward-looking in calendar time (no global statistics, scalers, or future values), computing them prior to splitting yields bit-identical values to computing them causally inside each split.
- **Imputation & Categorical Encoding:** **Safe.** `SimpleImputer(strategy="median")` and `OneHotEncoder(handle_unknown="ignore")` reside inside `make_gbr_pipeline()` (`ColumnTransformer`) and are fitted strictly on `df_train.iloc[tr_idx]` inside each CV fold and strictly on `train_feat` ($n = 14{,}491$) for the holdout model. Inspection of the saved `exp_best_lag1h_gbr.joblib` imputer confirmed training-only medians (`lag_1h = 135.5`, `lag_2h = 136.0`, `lag_24h = 136.0`, `lag_168h = 135.0`, `roll_mean_24h = 179.4`, `roll_mean_168h = 178.3`).
- **Minor Caveat on Calendar Holiday Adjacency (Line 88):** `holiday_dates` was collected from the full 2011–2012 `df["holiday"]` column (`is_day_before_holiday`). Official D.C. public holidays are deterministic calendar dates known years in advance (not target leakage), and calendar features were **not** included in the selected lag models anyway. Nevertheless, production code should source future holidays from an external calendar rather than scanning the full dataset table.

---

## 4. Rolling Forecast Evaluation Audit

### 4.1 One-Step-Ahead Rolling Evaluation vs. Multi-Step Forecasting
- **Verified Evaluation Regime:** During both 5-fold CV and the Sep–Dec 2012 holdout, predictions at timestamp `t` consume **actual observed demand** from `t − 1h`, `t − 2h`, `t − 24h`, and `t − 168h` within the validation/test window (`exp_best_lag1h_gbr.joblib`), or strictly `≤ t − 24h` (`exp_best_lag24h_gbr.joblib`).
- **Validity:** This is a valid **rolling 1-step-ahead (1-hour-ahead)** evaluation (and rolling 24-hour-ahead evaluation) assuming actual ridership becomes known as each hour/day concludes before forecasting the next period.
- **Distinction from Multi-Step Forecasting:** It is **not** a recursive multi-step forecast (e.g., predicting all 2,888 hours of Sep–Dec 2012 on August 31 without seeing actual Sep–Dec ridership). In a multi-step recursive rollout, predicted values would have to be fed back into `lag_1h`, compounding errors across hours and yielding substantially higher RMSE than `45.07`.

### 4.2 Exact Elapsed-Hour Semantics & Missing-Timestamp Behavior
- **Exact Elapsed Hour Confirmed:** `100%` of all **75 gap-entry rows** (`flag_preceded_by_gap == True`) have `lag_1h = NaN` and `lag_1h_valid = 0`. `lag_1h` never falls back to the preceding row across a missing interval.
- **Concrete Hurricane Sandy Verification (`2012-10-29` – `2012-10-30`):**
  - `2012-10-29 00:00`: `cnt = 22`, `lag_1h = 14.0` (`lag_1h_valid = 1`), `lag_24h = 117.0`, `roll_mean_24h = 185.79`.
  - Following the **36-hour service outage**, the first resumed hour (`2012-10-30 13:00`, `cnt = 116`) cleanly received `lag_1h = NaN`, `lag_1h_valid = 0`, `lag_24h = NaN`, `roll_mean_24h = NaN` — and `exp_best_lag1h_gbr.joblib` predicted **`82.5`** (vs. production stateless prediction **`100.3`**).
  - By `2012-10-30 14:00` (`cnt = 126`), `lag_1h` immediately resumed at `116.0` (`lag_1h_valid = 1`), while `roll_mean_24h` stayed `NaN` until 6 observed hours accumulated (`19:00`: `121.83`).
- **Holdout Missing-Lag Performance:** Across the `2,888` holdout hours, `lag_1h` is missing on only **5 rows** (`lag_2h = 6`, `lag_24h = 28`, `lag_168h = 39`, `roll_mean_24h = 6`, `roll_mean_168h = 0`). On the `2,883` valid `lag_1h` rows, RMSE is `45.10` (`MAE 28.82`, `R² 0.9571`); on the `5` gap-entry rows (`lag_1h_valid == 0`), RMSE is `15.82` (`MAE 11.24`, `R² 0.8697`).

---

## 5. Cross-Validation Integrity Audit

Independent verification against `src/train_model.py`, `notebooks/05_model_training.ipynb`, and `run_stage51_experiments.py` confirmed:
- **Identical Folds Across All Models:** All baseline, original, and experimental models used `TimeSeriesSplit(n_splits=5)` on the exact same chronologically sorted `14,491`-row training set (`val_n = 2,415` per fold; `12,075` total validation predictions).
- **Strict Chronological Ordering:** Verified `max(train_timestamp) < min(val_timestamp)` on all 5 folds:
  - Fold 1: `train_n = 2,416` (`end 2011-04-15 13:00`) < `val_n = 2,415` (`start 2011-04-15 14:00`)
  - Fold 2: `train_n = 4,831` (`end 2011-07-25 04:00`) < `val_n = 2,415` (`start 2011-07-25 05:00`)
  - Fold 3: `train_n = 7,246` (`end 2011-11-03 12:00`) < `val_n = 2,415` (`start 2011-11-03 13:00`)
  - Fold 4: `train_n = 9,661` (`end 2012-02-12 11:00`) < `val_n = 2,415` (`start 2012-02-12 12:00`)
  - Fold 5: `train_n = 12,076` (`end 2012-05-23 08:00`) < `val_n = 2,415` (`start 2012-05-23 09:00`)
- **Baseline Fold-Only Refitting Recomputed:** Independently refitted `HourlyWorkingdayBaseline` on each fold's training indices and reproduced exact reported RMSEs to 4 decimals: **`[145.8893, 85.5048, 63.1548, 140.9820, 165.5455]`**.
- **Exact Artifact-Level Holdout Metric Verification:** Independently loaded all four saved `.joblib` pipelines and scored them on all `2,888` holdout rows (`test_df`):

| Saved Artifact | Independently Recomputed MAE / RMSE / $R^2$ | Reported in `model_improvement_experiment.md` | Match? |
| :--- | :---: | :---: | :---: |
| `models/bike_model.joblib` | `47.5842` / `70.8699` / `0.8940` | `47.58` / `70.87` / `0.8940` | **Exact (`< 1e-9`)** |
| `exp_best_stateless_gbr.joblib` | `50.9542` / `75.0059` / `0.8813` | `50.95` / `75.01` / `0.8813` | **Exact (`< 1e-9`)** |
| `exp_best_lag24h_gbr.joblib` | `41.7286` / `63.8478` / `0.9140` | `41.73` / `63.85` / `0.9140` | **Exact (`< 1e-9`)** |
| `exp_best_lag1h_gbr.joblib` | `28.7889` / `45.0652` / `0.9571` | `28.79` / `45.07` / `0.9571` | **Exact (`< 1e-9`)** |

---

## 6. Holdout Integrity Assessment

- **No Holdout Feedback During Model Selection:** Direct code inspection of `run_stage51_experiments.py` (lines 268–381) confirms that all 10 hyperparameter grid configs, 3 cyclical ablations, 2 lag horizons, calendar indicators, and combined models were scored and selected **exclusively** using 5-fold CV inside `train_feat` (`timestamp < 2012-09-01`). `test_feat` and `y_test` are never referenced before line 389.
- **Explicit Audit Disclosure on Multi-Model Holdout Evaluation:** Lines 388–421 evaluated **four models** on the Sep–Dec 2012 holdout in a single pass: the Original GBR control plus **three experimental models** (`Tuned GBR (Stateless)`, `Best Combined 1h-Ahead Lag + Tuned`, and `Combined 24h-Ahead Lag + Tuned`). Furthermore, the experiment report used the holdout failure of `Tuned GBR (Stateless)` (`RMSE 75.01` vs. `70.87`) as evidence to reject the tuned stateless model and retain the original.
  - *Assessment:* Because no iterative retuning against the holdout occurred, the lag-model holdout metrics (`RMSE 45.07` / `63.85`) remain trustworthy indicators of 1h-ahead and 24h-ahead rolling performance. However, strictly speaking, once multiple experimental candidates have been scored and compared on the holdout, **the Sep–Dec 2012 holdout is no longer an untouched blind test set** for any further stateless tuning rounds.

---

## 7. Metric Comparability Assessment

- **Identical Target Row Alignment:** Verified programmatically that all compared models — stateless and lag-based — were scored on the **exact same `2,415` target rows per CV fold** (`12,075` total) and the **exact same `2,888` holdout rows (`2012-09-01 00:00` – `2012-12-31 23:00`)**. Zero rows were dropped for lag warm-up (missing early lags were handled via fold-scoped median imputation + validity indicators).
- **Is the `-36.4%` Holdout RMSE Improvement (`70.87 → 45.07`) a Fair Comparison?**
  - **No, not as competing algorithms for the same task.** The stateless model predicts `cnt(t)` knowing only calendar + weather features (zero knowledge of recent demand), whereas the 1h-ahead lag model receives **observed `cnt(t − 1h)`** (where hourly lag-1 autocorrelation is $r_1 = 0.8438$), `cnt(t − 2h)`, `cnt(t − 24h)`, `cnt(t − 168h)`, and causal rolling averages.
  - The `-36.4%` RMSE drop validly quantifies the **information value of adding recent demand telemetry** when transitioning from stateless scenario forecasting to rolling operational forecasting — **not** an equal-input modeling upgrade.
- **Non-Interchangeability Check:** Verified that `reports/model_improvement_experiment.md` and `models/experimental/experimental_metadata.json` explicitly distinguish the two inference contracts (`requires_lag_cnt: false` vs. `true`), state the forecast horizon (`1-hour-ahead` / `24-hour-ahead`), and correctly recommend retaining the original stateless model for the interactive dashboard.

---

## 8. Operational Inference Requirements & Dashboard Readiness

1. **Historical Data Required for First Full-Fidelity Prediction:**
   - **1h-Ahead Model (`exp_best_lag1h_gbr.joblib`):** Requires **168 past hours (7 full calendar days)** of timestamp-indexed observed hourly `cnt` prior to target hour `t` to populate all lags (`t−1h`, `t−2h`, `t−24h`, `t−168h`) and rolling means (`min_periods=6` over `[t−24h, t−1h]`; `min_periods=24` over `[t−168h, t−1h]`) without fallback imputation.
   - **24h-Ahead Model (`exp_best_lag24h_gbr.joblib`):** Requires **191 past hours (~8 days)** prior to `t` to populate `lag_168h` and `roll_mean_168h_d1` (`[t−191h, t−24h]`) without imputation.
2. **Behavior After a Missing Hourly Observation:**
   - Immediately after a missing hour `t_miss`, predicting `t_miss + 1h` sets `lag_1h = NaN` and `lag_1h_valid = 0`; `SimpleImputer` substitutes the training median (`135.5`). Missingness propagates to `lag_2h` at `t_miss + 2h`, `lag_24h` at `t_miss + 24h`, and `lag_168h` at `t_miss + 168h`. If a multi-hour outage exceeds 18 hours, `roll_mean_24h` also drops below `min_periods=6` and falls back to median (`179.4`).
3. **Continuous Rolling Operation:**
   - Requires a persistent timestamp-keyed demand store (e.g., database or ring buffer storing the last 192+ hours of observed `cnt`). After each hour closes and actual `cnt(t)` arrives, the service appends `(t, cnt(t))`, recomputes exact `timestamp − Δt` lookups and causal rolling means for `t + 1h`, combines them with forecasted weather for `t + 1h`, and generates the next prediction.
4. **Current Streamlit Dashboard Compatibility (`app.py`):**
   - **Not compatible without code changes.** Page 5 (`Demand Prediction`) collects only 12 stateless scenario inputs and routes them through `src/prediction.py` (`validate_input_data`), which strictly rejects extra/lag schemas. Additionally, `exp_best_lag1h_gbr.joblib` does **not** include `BikeFeatureEngineer` or a lag-lookup transformer inside its saved pipeline — it expects 29 precomputed columns (`hr_sin`, `lag_1h`, `roll_mean_24h`, etc.).

---

## 9. Discrepancies, Limitations & Corrections Required

1. **Discrepancy in Earlier Reports (`reports/model_training_report.md`, `README.md`, `app.py`):** Pre-Stage-5.1 narrative text stating that Gradient Boosting outperformed all models across "every single CV fold" is inaccurate on Fold 3 relative to the Baseline (`63.15` vs. `77.44`), as already flagged in `reports/model_improvement_experiment.md`. *(Left untouched per read-only audit rules; recommended for a future documentation cleanup.)*
2. **Reproducibility Gap:** `run_stage51_experiments.py` is currently outside the repository (`scratch/`). Before any experimental promotion, the lag-training script must be committed inside the repository (e.g., `src/train_rolling_model.py`).
3. **Global Median Imputation Limitation:** Imputing missing `lag_1h` with the global training median (`135.5`) is physically awkward during overnight `03:00–05:00` gaps (where true demand is `5–15`/hr). While `lag_1h_valid` helps trees compensate, an hour-and-workingday conditional fallback is cleaner for production rolling systems.
4. **Minor `holiday_dates` Scoping:** Future production calendar-feature code should read an external holiday calendar rather than scanning the full dataframe column before splitting.
5. **No Recursive Multi-Step Benchmark:** Only 1-hour-ahead and 24-hour-ahead rolling horizons were tested; multi-step recursive degradation was not measured.

---

## 10. Final Recommendation

**Recommendation:** **Do NOT replace the production stateless model (`models/bike_model.joblib`).** The experimental 1-hour-ahead (`RMSE 45.07`, `R² 0.9571`) and 24-hour-ahead (`RMSE 63.85`, `R² 0.9140`) lag models are **scientifically sound and leak-free**, and are **strong candidates for a separate operational rolling-forecasting feature**, **contingent on four engineering prerequisites**:
1. Move the reproducible training script into the repository (`src/train_rolling_model.py`).
2. Create a dedicated, self-contained `src/rolling_prediction.py` API encapsulating strict validation, `BikeFeatureEngineer`, exact timestamp lag/rolling computation, and hour-conditional gap fallback.
3. Add automated unit tests verifying strict causality (`t − k`), missing-hour gap handling, and cold-start rejection/fallback.
4. Expose rolling forecasting as a clearly separated mode in Streamlit (distinct from stateless Scenario & What-If Prediction) with explicit 7-day historical input requirements and historical-scope disclaimers.
