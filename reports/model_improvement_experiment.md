# CycleSense — Stage 5.1: Controlled Model Improvement Experiment

## 1. Objective and Guardrails

This experiment investigates whether the existing production **Gradient Boosting (OHE)** model (`models/bike_model.joblib`) can be meaningfully and reliably improved without risking data leakage or overfitting the chronological holdout test set.

**Strict Experimental Guardrails:**
- **Zero Production Modifications:** `models/bike_model.joblib`, `models/model_metrics.json`, `models/feature_metadata.json`, `data/raw/*`, `data/processed/*`, existing notebooks, and existing reports remain completely untouched.
- **Training-Window Selection Only:** All feature ablations and hyperparameter tuning ran strictly inside the original training window (`timestamp < 2012-09-01`, $n = 14{,}491$) via the exact same 5-fold expanding-window `TimeSeriesSplit`.
- **Single Frozen Holdout Check:** The untouched chronological holdout (`2012-09-01` – `2012-12-31`, $n = 2{,}888$) was evaluated only once after training-window candidate selection was locked.
- **Honest Retention Criterion:** No model is forced to replace the original; improvements must be reliable, leak-free, and compatible with the target deployment contract.

---

## 2. Step 1 — Audit of Existing 5-Fold TimeSeriesSplit Results & Fold 3 Investigation

### 2.1 Verification of Cross-Validation Integrity
Inspection of `src/train_model.py` (lines 422–460), `notebooks/05_model_training.ipynb` (Cell 4), and `models/model_metrics.json` confirmed:
1. **Identical Validation Periods:** All four core models (`Baseline (hr x workingday)`, `Linear Regression`, `Random Forest (OHE)`, and `Gradient Boosting (OHE)`) were evaluated on the exact same five chronological expanding-window splits:
   - **Fold 1:** Train `2011-01-01..2011-04-15` ($n=2,416$) → Val `2011-04-15..2011-07-25` ($n=2,415$)
   - **Fold 2:** Train `2011-01-01..2011-07-25` ($n=4,831$) → Val `2011-07-25..2011-11-03` ($n=2,415$)
   - **Fold 3:** Train `2011-01-01..2011-11-03` ($n=7,246$) → Val `2011-11-03..2012-02-12` ($n=2,415$)
   - **Fold 4:** Train `2011-01-01..2012-02-12` ($n=9,661$) → Val `2012-02-12..2012-05-23` ($n=2,415$)
   - **Fold 5:** Train `2011-01-01..2012-05-23` ($n=12,076$) → Val `2012-05-23..2012-08-31` ($n=2,415$)
2. **Leak-Free Baseline Refitting:** `HourlyWorkingdayBaseline()` is instantiated fresh inside each fold (`build_candidate_models()[name]`) and fitted strictly on `X_train.iloc[tr_idx], y_train.iloc[tr_idx]`, using zero validation data.
3. **Audit Correction Noted:** Exact per-fold RMSE values from `models/model_metrics.json` are:

| Core Model | Fold 1 | Fold 2 | **Fold 3** | Fold 4 | Fold 5 | Mean RMSE ± SD |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Baseline (`hr × workingday`)** | 145.89 | 85.50 | **63.15** | 140.98 | 165.55 | `120.22 ± 39.00` |
| **Linear Regression** | 110.42 | 91.01 | **81.34** | 114.21 | 124.31 | `104.26 ± 15.75` |
| **Random Forest (OHE)** | 89.60 | 57.56 | **77.70** | 109.70 | 68.62 | `80.64 ± 17.95` |
| **Gradient Boosting (OHE)** | 80.06 | 55.79 | **77.44** | 90.14 | 67.14 | `74.11 ± 11.73` |

> **Audit Finding:** Gradient Boosting outperformed Random Forest and Linear Regression on all 5 folds and outperformed the Baseline by wide margins on Folds 1, 2, 4, and 5 — **except on Fold 3, where the Baseline (`63.15`) beat every ML model (`77.44` GBR, `77.70` RF, `81.34` LR)**. Earlier narrative summaries stating GBR won "every single CV fold" against all candidates overstated Fold 3 relative to the Baseline and should be corrected if reports are updated later.

### 2.2 Root-Cause Diagnosis of Fold 3 (`Nov 2011 – Feb 2012`)
Decomposing Fold 3 predictions month by month exposes the exact mechanism:

| Validation Month | Observed Hours | Actual Mean `cnt` | Baseline RMSE (Bias) | Original GBR RMSE (Bias) |
| :--- | ---: | ---: | ---: | ---: |
| **2011-11 (Fall)** | 658 | 140.5 | 59.98 (`-6.0`) | **52.86** (`-13.8`) |
| **2011-12 (Fall/Winter)** | 741 | 117.8 | 70.56 (`-28.1`) | **59.95** (`-22.3`) |
| **2012-01 (Winter)** | 741 | 130.6 | **60.20** (`-15.3`) | 97.86 (`+69.2`) |
| **2012-02 (Winter)** | 275 | 143.5 | **56.92** (`+0.7`) | 102.39 (`+71.2`) |
| **Fold 3 Total** | **2,415** | **130.9** | **63.15** (`-14.9`) | **77.44** (`+18.7`) |

*(Bias = Mean(`Actual − Predicted`); positive values indicate under-prediction.)*

**Why This Happened:**
1. **Unseen Year Regime (`yr = 1`) + Non-Stationary Growth:** All `7,246` training rows in Fold 3 belong strictly to 2011 (`yr = 0`). Early-2011 Winter (`Jan–Mar 2011`) averaged only **`70.6` rentals/hr** during initial network adoption. By `Jan–Feb 2012`, ridership had nearly doubled (`130.6`–`143.5`/hr). Because Fold 3 training had zero `yr = 1` examples, GBR could not learn any split on `yr`; when `season = 1` and `mnth ∈ {1, 2}` returned in Jan–Feb 2012, GBR faithfully predicted early-2011 Winter levels (`~60–72`/hr), producing `+69.2` to `+71.2`/hr under-prediction bias.
2. **Accidental Error Cancellation in the Baseline:** In Nov–Dec 2011, GBR beat the Baseline cleanly (`52.86` vs `59.98`; `59.95` vs `70.56`). In Jan–Feb 2012, `HourlyWorkingdayBaseline` ignored season, month, and temperature completely — predicting the all-2011 Jan–Nov mean (`146.7`/hr, inflated by Summer 2011). Purely by coincidence, ignoring the Winter seasonal drop and ignoring 2012 growth offset each other, landing near Jan–Feb 2012's grown Winter demand (`130.6`–`143.5`/hr).

---

## 3. Step 2 — Controlled Independent Experiments (5-Fold Training CV)

All experiments ran on the identical 5-fold `TimeSeriesSplit` inside `timestamp < 2012-09-01` (`random_state = 42`), with all encoders and imputers fitted strictly per training fold.

### Experiment 1 — Gradient Boosting Hyperparameter Tuning
Ten structured configurations were evaluated across `learning_rate ∈ {0.04..0.08}`, `n_estimators ∈ {250..450}`, `max_depth ∈ {4, 5, 6}`, `min_samples_leaf ∈ {5..15}`, `subsample ∈ {0.80, 0.85}`, and `max_features ∈ {None, 0.8}`:
- Best CV configuration: **`lr0.05_n400_d5_l15_s0.85`** (`n_estimators=400`, `learning_rate=0.05`, `max_depth=5`, `min_samples_leaf=15`, `subsample=0.85`).
- Mean 5-fold CV RMSE improved modestly from `74.11 ± 11.73` to **`72.65 ± 13.09`** (`-1.46` RMSE; MAE `50.72 → 49.36`; $R^2$ `0.768 → 0.774`), but Fold 3 barely changed (`77.44 → 77.23`) because tuning cannot resolve an unseen `yr = 1` level shift.

### Experiment 2 — Cyclical Hour & Weekday Encoding (Sine/Cosine)
Audit of `src/prediction.py` confirmed that the **Original GBR** already includes 1st-harmonic `hr_sin/cos`, `mnth_sin/cos`, and `weekday_sin/cos` alongside raw `hr`/`mnth` and OHE `weekday`. Three controlled ablations isolated the effect of cyclical encodings:
1. **No Cyclical (Ablation — drop all sin/cos):** `CV RMSE = 71.40 ± 14.38` (`MAE 48.54`, `$R^2$ 0.781`, Fold 3 = `77.28`). Dropping sin/cos reduced mean CV RMSE by `-2.71` (driven by Fold 2: `46.55` vs `55.79`), though cross-fold SD widened (`14.38` vs `11.73`). Tree models already carve exact rush-hour cutpoints on raw `hr`, so redundant smooth trigonometric features can slightly dilute tree splits.
2. **Pure Cyclical Only (replace raw `hr` and `weekday` OHE with sin/cos):** `CV RMSE = 76.43 ± 8.10` (`MAE 52.39`, `$R^2$ 0.759`) — worse overall (`+2.32` RMSE) because axis-aligned splits struggle to isolate sharp 1-hour rush-hour spikes from circular coordinates alone.
3. **Enhanced Multi-Harmonic Cyclical (add 2nd/3rd hour harmonics, 2nd weekday harmonic, and `doy_sin/cos`):** `CV RMSE = 82.57 ± 10.87` (`MAE 56.44`, `$R^2$ 0.713`) — degraded early folds (`Fold 1: 94.07`, `Fold 2: 84.14`) due to overfitting smooth annual `doy` curves into unseen seasons.

### Experiment 3 — Carefully Constructed Causal Lag Features (Timestamp-Aligned)
Because `bikes_hourly_clean.csv` preserves **165 missing hourly timestamps** (`75` gap boundaries), naive `df["cnt"].shift(k)` would misalign elapsed intervals. Instead, every lag was computed via exact timestamp lookup (`timestamp - Δt`) and rolling averages were computed strictly over shifted past windows `[t - W, t - 1h]` (or `[t - 191h, t - 24h]` for day-ahead) on a reindexed hourly grid, with validity flags and fold-scoped median imputation (`SimpleImputer` fitted strictly on training folds):
- **1-Hour-Ahead Lag Model** (`lag_1h`, `lag_2h`, `lag_24h`, `lag_168h`, `roll_mean_24h`, `roll_mean_168h`, validity flags):
  - **CV RMSE dropped `-31.4%`**: `74.11` → **`50.87 ± 15.48`** (`MAE 31.89`, **$R^2$ `0.900 ± 0.048`**).
  - **Fold 3 RMSE plunged `-58.4%`**: `77.44` → **`32.19`** (`R² = 0.9257`), beating Baseline (`63.15`) by nearly 2×!
- **24-Hour-Ahead Lag Model** (`lag_24h`, `lag_48h`, `lag_168h`, `roll_mean_168h_d1` strictly `≤ t - 24h`):
  - **CV RMSE dropped `-12.1%`**: `74.11` → **`65.18 ± 15.66`** (`MAE 42.26`, **$R^2$ `0.841 ± 0.046`**), with **Fold 3 = `49.39`** (also beating Baseline cleanly).

### Experiment 4 — Additional Calendar Indicators
Deterministic advance-known calendar features (`is_day_before_holiday`, `is_day_after_holiday`, `is_holiday_bridge`, `is_year_end_week`, `is_friday`, `is_monday`, `day_of_month`) yielded **`CV RMSE = 74.59 ± 11.60`** (`+0.48` worse than Original GBR; Fold 3 = `78.20`). With only 1–2 occurrences of each major holiday eve inside 2011–2012 training folds, extra sparse date indicators slightly increased split noise rather than generalizing.

---

## 4. Step 3 — Full Per-Fold Comparison Table (5-Fold Expanding-Window CV)

### 4.1 Per-Fold RMSE (rentals/hr, lower is better)

| Model | Fold 1 | Fold 2 | **Fold 3** | Fold 4 | Fold 5 | Mean RMSE ± SD |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Original Gradient Boosting (OHE)** | 80.06 | 55.79 | 77.44 | 90.14 | 67.14 | `74.11 ± 11.73` |
| **Tuned Gradient Boosting** (`lr=0.05, n=400, leaf=15`) | 80.83 | 51.48 | 77.23 | 88.81 | 64.90 | `72.65 ± 13.09` |
| **Cyclical-Feature Model (Multi-Harmonic)** | 94.07 | 84.14 | 74.66 | 93.77 | 66.19 | `82.57 ± 10.87` |
| *Cyclical Ablation: No Sin/Cos* | *78.24* | *46.55* | *77.28* | *88.91* | *66.05* | *`71.40 ± 14.38`* |
| **Calendar-Indicator Model** | 81.84 | 57.32 | 78.20 | 89.81 | 65.79 | `74.59 ± 11.60` |
| **Lag-Feature Model (24h-Ahead)** | 65.75 | 50.26 | 49.39 | 92.50 | 67.98 | `65.18 ± 15.66` |
| **Lag-Feature Model (1h-Ahead)** | 62.13 | 36.45 | 32.19 | 73.54 | 50.01 | `50.87 ± 15.48` |
| **Best Combined Stateless Model** *(Tuned GBR)* | 80.83 | 51.48 | 77.23 | 88.81 | 64.90 | `72.65 ± 13.09` |
| **Combined 24h-Ahead Lag + Tuned** | 67.51 | 50.39 | 49.28 | 85.22 | 65.60 | `63.60 ± 13.16` |
| **Best Combined Model (1h-Ahead Lag + Tuned)** | **62.02** | **36.37** | **31.92** | **73.52** | **49.41** | **`50.65 ± 15.54`** |

### 4.2 Per-Fold MAE (rentals/hr) and $R^2$

| Model | Fold MAE (1–5) | Mean MAE ± SD | Fold $R^2$ (1–5) | Mean $R^2$ ± SD |
| :--- | :--- | :---: | :--- | :---: |
| **Original Gradient Boosting (OHE)** | `[58.91, 36.80, 50.05, 60.61, 47.23]` | `50.72 ± 8.62` | `[0.710, 0.857, 0.570, 0.796, 0.907]` | `0.768 ± 0.119` |
| **Tuned Gradient Boosting** | `[58.96, 33.95, 49.83, 59.47, 44.57]` | `49.36 ± 9.54` | `[0.704, 0.878, 0.572, 0.802, 0.913]` | `0.774 ± 0.124` |
| **Cyclical-Feature Model (Multi-Harmonic)** | `[68.44, 55.97, 49.08, 62.99, 45.72]` | `56.44 ± 8.44` | `[0.600, 0.674, 0.600, 0.779, 0.910]` | `0.713 ± 0.118` |
| **Calendar-Indicator Model** | `[60.01, 37.55, 50.51, 60.04, 45.64]` | `50.75 ± 8.63` | `[0.697, 0.849, 0.561, 0.797, 0.911]` | `0.763 ± 0.123` |
| **Lag-Feature Model (24h-Ahead)** | `[45.04, 31.53, 31.93, 56.14, 46.64]` | `42.26 ± 9.40` | `[0.804, 0.884, 0.825, 0.785, 0.905]` | `0.841 ± 0.046` |
| **Lag-Feature Model (1h-Ahead)** | `[40.04, 22.56, 20.64, 42.91, 33.29]` | `31.89 ± 8.98` | `[0.825, 0.939, 0.926, 0.864, 0.949]` | `0.900 ± 0.048` |
| **Best Combined Model (1h-Ahead Lag + Tuned)** | `[40.66, 22.60, 20.50, 43.35, 32.85]` | **`31.99 ± 9.22`** | `[0.826, 0.939, 0.927, 0.864, 0.950]` | **`0.901 ± 0.048`** |

### 4.3 Fold 3 Generalization Analysis
Because lag features observe the **recent empirical demand level** (`lag_1h`, `lag_24h`, `lag_168h`, `roll_mean_168h`), the **1h-Ahead Lag + Tuned** model adapts automatically to the unseen 2011 → 2012 growth regime during Fold 3:
- **2011-11:** RMSE `29.65` (bias `+1.42`) vs. Original GBR `52.86`
- **2011-12:** RMSE `28.83` (bias `-1.28`) vs. Original GBR `59.95`
- **2012-01:** RMSE **`35.92`** (bias **`+12.78`**) vs. Original GBR `97.86` (bias `+69.2`)
- **2012-02:** RMSE **`33.63`** (bias **`+6.03`**) vs. Original GBR `102.39` (bias `+71.2`)

Crucially, this improvement is **not** isolated to Fold 3: the 1h-ahead lag model beats Original GBR across **all 5 folds** (`-18` to `-45` RMSE per fold), cutting $R^2$ cross-fold SD from `0.119` to `0.048`. In contrast, stateless modifications (tuning, cyclical harmonics, calendar flags) do not resolve Fold 3's structural shift.

---

## 5. Step 4 — Single Evaluation on the Untouched Chronological Holdout (`Sep–Dec 2012`)

Only after locking candidate selection strictly from training-window CV were the winning stateless and lag-enhanced candidates evaluated **once** on the untouched chronological holdout (`2012-09-01` – `2012-12-31`, $n = 2{,}888$):

| Model (Single Holdout Evaluation) | Inference Contract | Holdout MAE | Holdout RMSE | Holdout $R^2$ | Mean Bias (`Act − Pred`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Original Gradient Boosting (OHE)** *(Production)* | Stateless (12 calendar + weather inputs) | 47.58 | 70.87 | 0.8940 | `+23.23` |
| **Tuned GBR (Stateless Candidate)** | Stateless (12 calendar + weather inputs) | 50.95 | 75.01 | 0.8813 | `+29.40` |
| **Combined 24h-Ahead Lag + Tuned** *(Experimental)* | Autoregressive (requires `cnt` up to `t − 24h`) | 41.73 | 63.85 | 0.9140 | `+8.60` |
| **Best Combined Model (1h-Ahead Lag + Tuned)** *(Experimental)* | Autoregressive (requires `cnt` up to `t − 1h`) | **28.79** | **45.07** | **0.9571** | **`+6.47`** |

![Stage 5.1 Controlled Model Improvement Comparison](../visualizations/model_improvement_comparison.png)
*Figure 1: Per-fold TimeSeriesSplit RMSE (highlighting Fold 3), mean 5-fold CV RMSE ± SD, and single-pass untouched Sep–Dec 2012 holdout RMSE and $R^2$.*

**Key Holdout Findings:**
1. **Stateless Tuning Failed to Generalize to the Holdout:** Although `min_samples_leaf=15, lr=0.05, n_estimators=400` edged CV RMSE by `-1.46`, it **degraded holdout RMSE from `70.87` to `75.01`** (`+4.14` worse, bias widened from `+23.23` to `+29.40`) because heavier leaf regularization smoothed away sharp late-2012 peak rush-hour counts. This validates the discipline of keeping the holdout untouched during tuning.
2. **Lag Features Delivered Large, Genuine Holdout Gains:** The **1h-Ahead Lag + Tuned** model cut holdout RMSE by **-36.4%** (`70.87 → 45.07`), MAE by **-39.5%** (`47.58 → 28.79`), boosted **$R^2$ to `0.9571`**, and slashed temporal-drift bias from `+23.23` to **`+6.47`**. Even the **24h-Ahead Lag + Tuned** model reduced holdout RMSE by **-9.9%** (`70.87 → 63.85`, `$R^2 = 0.9140$`).

---

## 6. Step 5 — Saved Experimental Artifacts & Recommendation

### Experimental Artifacts Created (Production Files Untouched)
- `models/experimental/experiment_results.json` — Complete tuning grid, per-fold CV metrics, Fold 3 monthly breakdown, and holdout results.
- `models/experimental/experimental_metadata.json` — Feature schemas, horizons, and deployment requirements for each experimental pipeline.
- `models/experimental/exp_best_stateless_gbr.joblib` — Best CV-selected stateless tuned model.
- `models/experimental/exp_best_lag1h_gbr.joblib` — Best Combined 1h-Ahead Lag + Tuned model (`Holdout RMSE 45.07`, `R² 0.9571`).
- `models/experimental/exp_best_lag24h_gbr.joblib` — Combined 24h-Ahead Lag + Tuned model (`Holdout RMSE 63.85`, `R² 0.9140`).
- `visualizations/model_improvement_comparison.png` — Three-panel CV, Fold 3, and holdout comparison chart.

### Final Recommendation (Awaiting Review)
1. **Retain the Original Production Model (`models/bike_model.joblib`) for the Interactive CycleSense Dashboard:** Because the Demand Prediction page performs **stateless scenario and what-if forecasting** from 12 calendar and weather inputs (without requiring a user to supply prior-hour `cnt` values), and **no stateless experimental candidate reliably outperformed the original model on the untouched holdout** (`70.87` original vs. `75.01` tuned), **retaining the original Gradient Boosting (OHE) production model is the right scientific decision**.
2. **Preserve Lag-Enhanced Models as Experimental Operational Candidates:** If CycleSense is extended in a future phase to support **live rolling operational forecasting** (where actual ridership up to `t-1h` or `t-24h` is fed automatically from a database), promoting the **1h-Ahead (`RMSE 45.07`, `R² 0.9571`)** or **24h-Ahead (`RMSE 63.85`, `R² 0.9140`)** lag pipeline provides a substantial, verified accuracy upgrade and resolves cross-year drift (Fold 3 and late-2012 growth).
