# CycleSense — Bike-Sharing Demand Analysis & Forecasting System

An end-to-end Python data science, statistical analysis, machine learning, and interactive Streamlit dashboard system for analyzing historical bike-sharing demand patterns and forecasting hourly system-wide bike rentals using the official **UCI Bike Sharing Dataset** (Capital Bikeshare, Washington, D.C., 2011–2012).

> **Clone-and-Run Ready (Option A):** Raw datasets, cleaned datasets, serialized production model artifacts, executed notebooks, reports, presentation materials, and visualizations are tracked directly in this repository so reviewers and evaluators can launch the Streamlit dashboard immediately after installing dependencies.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Business Problem & Objectives](#2-business-problem--objectives)
3. [Dataset Description & UCI Attribution](#3-dataset-description--uci-attribution)
4. [Project Architecture & Folder Structure](#4-project-architecture--folder-structure)
5. [Technologies & Libraries](#5-technologies--libraries)
6. [Data Preprocessing Methodology](#6-data-preprocessing-methodology)
7. [Exploratory Data Analysis Highlights](#7-exploratory-data-analysis-highlights)
8. [Statistical Analysis Highlights](#8-statistical-analysis-highlights)
9. [Machine-Learning Methodology](#9-machine-learning-methodology)
10. [Chronological Train/Test Split & Leakage Prevention](#10-chronological-traintest-split--leakage-prevention)
11. [Model Comparison & Evaluation Metrics](#11-model-comparison--evaluation-metrics)
12. [Selected Model Results](#12-selected-model-results)
13. [Dashboard Features & Pages](#13-dashboard-features--pages)
14. [Installation & Setup](#14-installation--setup)
15. [How to Run the Dashboard, Validation & Training](#15-how-to-run-the-dashboard-validation--training)
16. [Reports, Presentation & Notebooks Index](#16-reports-presentation--notebooks-index)
17. [Limitations](#17-limitations)
18. [Future Improvements](#18-future-improvements)
19. [Dataset Citation & License Attribution](#19-dataset-citation--license-attribution)

---

## 1. Project Overview

**CycleSense — Bike-Sharing Demand Analysis & Forecasting System** investigates how calendar cycles, working-day schedules, seasonality, weather conditions, and rider segments shape historical bike rental volume across Washington, D.C. The project spans five disciplined stages:

1. **Data Audit & Non-Destructive Preprocessing** (`src/preprocessing.py`, `src/validate_data.py`)
2. **Exploratory Data Analysis** (`notebooks/03_exploratory_analysis.ipynb`, `reports/eda_report.md`)
3. **Non-Parametric Hypothesis Testing** (`notebooks/04_statistical_analysis.ipynb`, `reports/statistical_analysis_report.md`)
4. **Chronological ML Benchmarking & Serialization** (`notebooks/05_model_training.ipynb`, `src/train_model.py`, `src/prediction.py`)
5. **Interactive 8-Section Streamlit Dashboard** (`app.py`, `src/dashboard_utils.py`)

---

## 2. Business Problem & Objectives

System-wide bike-sharing demand fluctuates dramatically across hours of the day, working days vs. weekends, seasons, and weather shifts. Under-preparing for peak periods hurts rider availability, while scheduling maintenance during high-demand windows disrupts service.

**Core Objectives:**
- Audit and clean historical hourly and daily rental records while preserving anomalies and missing time intervals transparently.
- Quantify temporal, seasonal, weather-related, and customer-segment demand patterns without conflating correlation with causation.
- Formally test whether working-day and seasonal demand differences are statistically and practically significant.
- Train, validate, and compare leak-free regression models using chronological evaluation to forecast hourly total rentals (`cnt`).
- Deliver an interactive dashboard enabling operational exploration, historical scenario forecasting, and weather/temperature what-if analysis.

---

## 3. Dataset Description & UCI Attribution

- **Source:** [UCI Machine Learning Repository — Bike Sharing Dataset (ID: 275)](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
- **System & Geography:** Capital Bikeshare System, Washington, D.C., USA (system-wide aggregates, no station-level coordinates).
- **Historical Coverage:** January 1, 2011 – December 31, 2012 (731 calendar days: 365 in 2011 + 366 in leap year 2012).
- **Raw Files (preserved unmodified in `data/raw/`):**
  - `data/raw/hour.csv` — **17,379 rows × 17 columns** (`165` missing hourly intervals across `76` dates preserved unfilled; `0` NaNs; `0` duplicate rows).
  - `data/raw/day.csv` — **731 rows × 16 columns** (`0` missing days; `0` NaNs; `0` duplicate rows).
- **Aggregate Volume:** **3,292,679** total rentals (`2,672,662` registered [81.17%]; `620,017` casual [18.83%]), with `cnt = casual + registered` verified across 100% of records.

---

## 4. Project Architecture & Folder Structure

```text
CycleSense/
├── .streamlit/
│   └── config.toml                         # Light theme configuration (#0F4C5C Deep Teal)
├── data/
│   ├── raw/
│   │   ├── day.csv                         # Immutable UCI daily dataset (731 × 16)
│   │   └── hour.csv                        # Immutable UCI hourly dataset (17,379 × 17)
│   └── processed/
│       ├── bikes_daily_clean.csv           # Cleaned & enriched daily dataset (731 × 27)
│       └── bikes_hourly_clean.csv          # Cleaned & enriched hourly dataset (17,379 × 30)
├── models/
│   ├── bike_model.joblib                   # Serialized production stateless GBR pipeline (1.06 MB)
│   ├── model_metrics.json                  # Holdout, 5-fold CV, ablation & permutation metrics
│   ├── feature_metadata.json               # Input schema, transformations & scope metadata
│   └── experimental/                       # Stage 5.1 research-only lag models & JSON results (not used by app.py)
├── notebooks/
│   ├── 03_exploratory_analysis.ipynb       # Executed EDA notebook (14 code cells)
│   ├── 04_statistical_analysis.ipynb       # Executed hypothesis testing notebook (8 code cells)
│   └── 05_model_training.ipynb             # Executed ML training & evaluation notebook (10 code cells)
├── reports/
│   ├── CycleSense_Final_Project_Report.md  # Comprehensive final technical project report
│   ├── final_report_validation.md          # Stage 7 final report technical validation log
│   ├── CycleSense_Project_Presentation.pptx# 8-slide widescreen executive PowerPoint deck
│   ├── CycleSense_Presentation_Notes.md    # Slide-by-slide speaking script & evaluator Q&A
│   ├── presentation_validation.md          # Stage 6 presentation QA & visual validation log
│   ├── dataset_overview.md                 # Dataset audit & schema overview
│   ├── preprocessing_report.md             # Cleaning rules, formulas & validation report
│   ├── eda_report.md                       # Exploratory data analysis findings
│   ├── statistical_analysis_report.md      # Hypothesis testing, effect sizes & post-hoc results
│   ├── model_training_report.md            # Core stateless ML benchmarks, error analysis & selection
│   ├── model_improvement_experiment.md     # Stage 5.1 controlled model improvement experiment
│   ├── stage_5_1_final_audit.md            # Independent Stage 5.1 forensic audit (PASS WITH LIMITATIONS)
│   ├── stage_7_1_documentation_validation.md # Cross-document consistency validation report
│   ├── stage_8_github_readiness_audit.md   # Read-only GitHub repository readiness audit
│   └── stage_8_1_pre_git_cleanup_validation.md # Pre-Git cleanup & MIT license validation log
├── scripts/
│   └── create_presentation.py              # Portable script to regenerate the 8-slide PowerPoint deck
├── src/
│   ├── preprocessing.py                    # Modular cleaning, decoding & anomaly-flagging pipeline
│   ├── validate_data.py                    # 9-check automated dataset validation suite
│   ├── train_model.py                      # Reproducible CLI training script mirroring notebook 05
│   ├── prediction.py                       # BikeFeatureEngineer, strict validation & inference API
│   ├── dashboard_utils.py                  # Aggregation helpers, warnings & Plotly chart builders
│   └── test_demand_analytics.py            # 7-scenario Demand Analytics regression test suite
├── visualizations/                         # 20 static analysis PNGs + 8 browser dashboard captures
├── app.py                                  # 8-section interactive Streamlit dashboard
├── LICENSE                                 # MIT License for original CycleSense source code
├── requirements.txt                        # Compatible Python dependency constraints
├── README.md                               # Project documentation
└── .gitignore                              # Repository tracking & exclusion rules
```

> **Production vs. Experimental Separation:** `models/experimental/` holds Stage 5.1 research artifacts (timestamp-aligned rolling lag-feature models and evaluation JSONs) kept strictly isolated from `models/bike_model.joblib`. Experimental lag models require actual historical rental counts (`t−1h`..`t−168h`) and are **not connected to the production Streamlit prediction interface**.

---

## 5. Technologies & Libraries

- **Language:** Python 3.11 / 3.12 (verified on Python 3.11.8)
- **Data Processing & Statistics:** Pandas, NumPy, SciPy
- **Machine Learning & Serialization:** Scikit-learn (`Pipeline`, `ColumnTransformer`, `GradientBoostingRegressor`, `RandomForestRegressor`, `LinearRegression`, `TimeSeriesSplit`), Joblib
- **Visualization:** Plotly (interactive dashboard), Matplotlib & Seaborn (static analysis figures)
- **Web Application:** Streamlit

---

## 6. Data Preprocessing Methodology

Implemented modularly in [src/preprocessing.py](src/preprocessing.py) and verified via [src/validate_data.py](src/validate_data.py) (**9/9 checks passing**):

- **Strict Preservation:** Raw files are never modified; all original columns (including `casual`, `registered`, and normalized weather variables) and all records (`17,379` hourly, `731` daily) are retained.
- **Chronological Timestamps:** Parsed `dteday` (`%Y-%m-%d`) and constructed unique, strictly monotonic hourly `timestamp = dteday + hr`.
- **Categorical Decoding:** Added readable columns (`season_label`: 1=Winter..4=Fall; `year_label`: 2011/2012; `weekday_name`: 0=Sunday..6=Saturday; `weather_label`: 1–4) while keeping numeric codes intact.
- **UCI Weather Denormalization:** Added readable weather columns using the official UCI catalog min-max ranges (`temperature_c = temp * 47 - 8` for −8 °C to +39 °C; `feels_like_c = atemp * 66 - 16` for −16 °C to +50 °C; `humidity_percent = hum * 100`; `windspeed_original_units = windspeed * 67`).
- **Non-Destructive Anomaly Flagging:** Preserved without imputation or deletion:
  - `165` missing hourly intervals (`75` gap boundaries flagged via `flag_preceded_by_gap`; never filled with `cnt = 0`).
  - `22` hourly zero-humidity rows on `2011-03-10` (`flag_zero_humidity`).
  - `2,180` hourly zero-windspeed rows (`flag_zero_windspeed`).
  - `3` hourly observations in rare `weathersit = 4` (`flag_rare_weather`).

---

## 7. Exploratory Data Analysis Highlights

Full analysis in [reports/eda_report.md](reports/eda_report.md) and [notebooks/03_exploratory_analysis.ipynb](notebooks/03_exploratory_analysis.ipynb):

- **Strong 2011 → 2012 Adoption:** Total annual rentals grew **+64.88%** from `1,243,103` (2011) to `2,049,576` (2012).
- **Dual Intraday Regimes:** Working days exhibit bimodal commuter peaks at **08:00** (`477.0`/hr) and **17:00–18:00** (`525.3` and `492.2`/hr); non-working days follow a unimodal midday plateau across **11:00–17:00** (peaking at **13:00**: `372.7`/hr). Lowest demand occurs at **04:00** (`6.4`/hr).
- **Seasonality:** **Summer** averages `5,644.3`/day (`236.0`/hr) vs. **Winter** `2,604.1`/day (`111.1`/hr) — **2.17× higher**. Peak months are **June** (`5,772.4`/day) and **September** (`5,766.5`/day); trough is **January** (`2,176.3`/day).
- **Weather Associations (Non-Causal):** Ambient temperature correlates positively with demand (`r = +0.405` hourly; `+0.628` daily), humidity correlates negatively (`r = -0.323` hourly), and *Light Rain / Snow* averages `111.6`/hr (**-45.5%** vs. *Clear / Few Clouds* at `204.9`/hr). *Heavy Rain / Ice Pellets / Snow & Fog* (`weathersit = 4`) contains only **3 hourly records** (`0` daily) and cannot support strong generalizations.

---

## 8. Statistical Analysis Highlights

Full hypothesis tests in [reports/statistical_analysis_report.md](reports/statistical_analysis_report.md) and [notebooks/04_statistical_analysis.ipynb](notebooks/04_statistical_analysis.ipynb) ($\alpha = 0.05$):

- **Working Days vs. Non-Working Days (Daily `cnt`, two-sided Mann–Whitney U):** $U = 61,893.0$, **$p = 0.1186$**, Cliff's $\delta = +0.0717$ (*negligible*) → **Fail to reject $H_0$**.
- **Aggregation Masking Across Customer Segments:**
  - **Registered riders:** Significantly higher on working days (`3,978.3` vs. `2,959.0`/day; $p = 1.41 \times 10^{-16}$, Cliff's $\delta = +0.3798$, *medium*).
  - **Casual riders:** Significantly higher on non-working days (`1,371.1` vs. `606.6`/day — **2.26×**; $p = 3.79 \times 10^{-29}$, Cliff's $\delta = -0.5151$, *large*).
- **Seasonal Differences (Kruskal–Wallis H + Holm-Bonferroni Post-Hoc):** $H = 250.93$, $p = 4.11 \times 10^{-54}$, $\eta_H^2 = 0.3410$ (*large*). **5 of 6 seasonal pairs** differ significantly after Holm correction; only **Spring vs. Fall** is not significant ($p_{\text{Holm}} = 0.0908$, $\delta = +0.1028$).
- **Autocorrelation Caveat:** Daily `cnt` exhibits lag-1 autocorrelation $r_1 = 0.8486$ (lag-7 $r_7 = 0.7566$), making effect sizes essential alongside p-values.

---

## 9. Machine-Learning Methodology

Implemented in [notebooks/05_model_training.ipynb](notebooks/05_model_training.ipynb), [src/train_model.py](src/train_model.py), and [src/prediction.py](src/prediction.py):

- **Problem Type:** Supervised regression predicting total hourly rentals (`cnt`).
- **Stateless Feature Engineering (`src.prediction.BikeFeatureEngineer`):** Transforms the 12 core predictors (`season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`) row-by-row into cyclical temporal encodings (`hr_sin`/`cos`, `mnth_sin`/`cos`, `weekday_sin`/`cos`) and deterministic calendar indicators (`is_weekend`, `is_commute_window`).
- **Preprocessing Inside `Pipeline` / `ColumnTransformer`:** One-Hot Encoding (`handle_unknown="ignore"`) for nominal categoricals (`season`, `weathersit`, `weekday`) in tree pipelines, and `StandardScaler` + OHE (`drop="first"`) for Linear Regression — all fitted strictly on training folds.
- **Ablations Evaluated:** Compared One-Hot Encoding vs. raw integer codes for both tree ensembles and verified retaining `atemp` alongside `temp` improved holdout RMSE (`70.87` vs. `72.13` for Gradient Boosting).

---

## 10. Chronological Train/Test Split & Leakage Prevention

- **Chronological Split (Cutoff: `2012-09-01 00:00:00`):**
  - **Training set:** `2011-01-01 00:00:00` – `2012-08-31 23:00:00` (`n = 14,491`, `83.38%`).
  - **Holdout test set:** `2012-09-01 00:00:00` – `2012-12-31 23:00:00` (`n = 2,888`, `16.62%`).
- **Expanding-Window Cross-Validation:** 5-fold `TimeSeriesSplit` strictly within the training period so future observations never enter earlier training folds.
- **Strict Leakage Guardrails:** `casual`, `registered`, `instant`, raw `dteday`, raw `timestamp`, and `cnt` are excluded from model features and verified via runtime assertions.

---

## 11. Model Comparison & Evaluation Metrics

> **Important Scope Note:** All metrics below are **historical test-set results from the chronological Sep–Dec 2012 holdout** (`n = 2,888` hours) and 2011–2012 expanding-window CV. They demonstrate historical generalization on this dataset and are **not a guarantee of present-day (2026) forecasting accuracy**.

| Model | Holdout Test MAE | Holdout Test RMSE | Holdout Test $R^2$ | 5-Fold TS-CV RMSE (Mean ± SD) | 5-Fold TS-CV $R^2$ (Mean ± SD) |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **Gradient Boosting (OHE)** *(Selected)* | **47.58** | **70.87** | **0.8940** | **74.11 ± 11.73** | **0.768 ± 0.119** |
| Random Forest (OHE) | 50.48 | 75.72 | 0.8790 | 80.64 ± 17.95 | 0.730 ± 0.127 |
| Linear Regression | 88.30 | 119.10 | 0.7006 | 104.26 ± 15.75 | 0.589 ± 0.090 |
| Baseline (`hr × workingday`) | 94.78 | 138.53 | 0.5950 | 120.22 ± 39.00 | 0.470 ± 0.239 |

*(Full 8-variant ablation table including Integer-Cat and No-`atemp` configurations is stored in [models/model_metrics.json](models/model_metrics.json) and documented in [reports/model_training_report.md](reports/model_training_report.md).)*

---

## 12. Selected Model Results

- **Selected Model:** **Gradient Boosting Regressor with One-Hot Encoding** (`n_estimators=250`, `learning_rate=0.08`, `max_depth=5`, `min_samples_leaf=5`, `subsample=0.85`, `random_state=42`), serialized as a complete Scikit-learn pipeline at `models/bike_model.joblib`.
- **Holdout Test Performance (Sep–Dec 2012):**
  - **MAE:** `47.58` rentals/hr (**49.8% reduction** vs. Baseline `94.78`)
  - **RMSE:** `70.87` rentals/hr (**48.8% reduction** vs. Baseline `138.53`)
  - **$R^2$:** `0.8940` (vs. Baseline `0.5950`)
- **Cross-Validation Stability:** Achieved the lowest mean 5-fold `TimeSeriesSplit` CV RMSE (**`74.11 ± 11.73`**, CV $R^2$ **`0.768 ± 0.119`**), outperforming Random Forest and Linear Regression across all five folds and outperforming the `hr × workingday` baseline in **four of five folds** (Folds 1, 2, 4, and 5), reaching `R² = 0.907` (`RMSE = 67.14`) in Fold 5 once both a full seasonal cycle and the 2011→2012 regime shift were observed. On **Fold 3** (`Nov 2011 – Feb 2012`), the baseline recorded a lower RMSE (`63.15` vs. `77.44` for Gradient Boosting) because Fold 3 training data contained only 2011 observations (`yr = 0`) while validation extended into early 2012 (`yr = 1`), and the season-blind baseline benefited from accidental error cancellation between omitted winter seasonality and omitted 2012 growth—not evidence that it is the better overall model.
- **Controlled Experimental Research Note (Stage 5.1):** Separate follow-up experiments ([reports/model_improvement_experiment.md](reports/model_improvement_experiment.md), independently audited in [reports/stage_5_1_final_audit.md](reports/stage_5_1_final_audit.md) with verdict `PASS WITH LIMITATIONS`) confirmed that stateless tuning did not generalize to holdout (`RMSE 75.01` vs. `70.87`), justifying retention of `models/bike_model.joblib`. Experimental rolling lag models in `models/experimental/` (requiring actual prior `cnt` observations, reaching holdout `RMSE = 45.07`, `R² = 0.9571` for rolling 1-hour-ahead) are **research artifacts only** under a different inference contract (not an apples-to-apples comparison to the stateless model) and are **not connected to the production Streamlit dashboard**.
- **Top Held-Out Permutation Predictors (RMSE increase when shuffled):** `hr` (`+185.7`), `workingday` (`+49.3`), `temp` (`+23.3`), `weekday` (`+17.4`), and `hum` (`+10.2`). *(Reflects predictive contribution, not causation.)*

---

## 13. Dashboard Features & Pages

Built in [app.py](app.py) and [src/dashboard_utils.py](src/dashboard_utils.py) with `.streamlit/config.toml` theming, Plotly interactive visuals, and cached resource/data loading:

1. **Executive Overview:** Dataset-computed KPI cards, daily demand trajectory, customer mix donut, monthly/seasonal comparisons, and working-day vs. non-working-day hourly curves.
2. **Demand Analytics:** Interactive filters (Year, Season, Month, Weekday, Working Day, Weather Condition, and Hour Range `0–23`) with automatic data-driven switching between **Complete-Day Mode** and **Filtered-Hour Mode** (ensuring partial days are never shown as complete daily totals).
3. **Customer Insights:** Registered commuter vs. casual leisure rider behavior across hours, weekdays, day types, and seasons.
4. **Weather Impact:** Temperature, humidity (highlighting the `2011-03-10` 0% humidity anomaly), windspeed, and weather-category plots with non-causality and `weathersit = 4` (`n = 3`) notices.
5. **Demand Prediction:** On-demand stateless scenario forecasting via `src/prediction.py` and `models/bike_model.joblib` (no live weather API integration or real-time telemetry), non-destructive calendar/season/weather consistency warnings, training-quartile Demand Tier badges, and interactive model-based Weather & Temperature What-If sensitivity charts.
6. **Model Performance:** Saved holdout metrics from `models/model_metrics.json`, 5-fold TS-CV comparison, Actual vs. Predicted, Residuals vs. Predicted, and Held-Out Permutation Importance.
7. **Business Recommendations:** Evidence-based system-wide operational recommendations clearly separating observed findings from suggested actions.
8. **About the Project:** Methodology, UCI attribution, architecture overview, and transparent scope limitations.

---

## 14. Installation & Setup

**Supported Python Versions:** Python **3.11** or **3.12** (verified on Python 3.11.8).

```bash
# 1. Clone the repository and enter the project directory
git clone https://github.com/Shabdh-05/CycleSense
cd CycleSense

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install required dependencies
pip install -r requirements.txt
```

Because raw data, cleaned data, and the trained model are tracked directly in the repository (Option A), no separate download or training step is required before launching the dashboard.

---

## 15. How to Run the Dashboard, Validation & Training

### Launch the Interactive Streamlit Dashboard
```bash
streamlit run app.py
```

### Run Data Validation, Prediction & Regression Checks
```bash
# Verify raw and cleaned dataset integrity (9/9 checks)
python -m src.validate_data

# Run standalone prediction smoke test using models/bike_model.joblib
python -m src.prediction

# Run the 7-scenario Demand Analytics aggregation regression suite
python -m src.test_demand_analytics
```

### Reproduce Preprocessing or Model Training from Scratch
```bash
# Re-run non-destructive preprocessing (reads data/raw/, writes data/processed/)
python -m src.preprocessing

# Reproduce exact chronological model training, 5-fold CV, and model artifacts
python -m src.train_model

# Optional: run training into a separate output directory without overwriting models/
python -m src.train_model --output-dir tmp/repro_check
```

### Regenerate the 8-Slide PowerPoint Presentation (Optional)
The finished PowerPoint deck is already tracked at `reports/CycleSense_Project_Presentation.pptx`. To regenerate it from scratch using portable project-relative paths, install the optional presentation dependencies listed in `requirements.txt` and run the generator from the CycleSense project root:

```bash
# Install optional presentation-generation dependencies
pip install "python-pptx>=1.0.0,<2.0.0" "Pillow>=10.0.0,<12.0.0"

# Regenerate reports/CycleSense_Project_Presentation.pptx from existing project charts and screenshots
python scripts/create_presentation.py
```

---

## 16. Reports, Presentation & Notebooks Index

- **Final Technical Report & Executive Presentation:**
  - [CycleSense Final Technical Project Report](reports/CycleSense_Final_Project_Report.md) ([Validation Log](reports/final_report_validation.md))
  - [CycleSense Executive Presentation (8-Slide PowerPoint)](reports/CycleSense_Project_Presentation.pptx) ([Speaker Notes & Q&A](reports/CycleSense_Presentation_Notes.md) · [Validation Report](reports/presentation_validation.md) · [Generator Script](scripts/create_presentation.py))
- **Stage Reports & Independent Audits:**
  - [Dataset Overview & Audit](reports/dataset_overview.md)
  - [Data Cleaning & Preprocessing Report](reports/preprocessing_report.md)
  - [Exploratory Data Analysis Report](reports/eda_report.md)
  - [Statistical Hypothesis Testing Report](reports/statistical_analysis_report.md)
  - [Model Training & Evaluation Report](reports/model_training_report.md)
  - [Stage 5.1 Controlled Model Improvement Experiment](reports/model_improvement_experiment.md) *(research artifacts stored separately in `models/experimental/`; not connected to `app.py`)*
  - [Stage 5.1 Final Independent Technical Audit](reports/stage_5_1_final_audit.md)
  - [Stage 7.1 Cross-Document Consistency Validation](reports/stage_7_1_documentation_validation.md)
  - [Stage 8 GitHub Repository Readiness Audit](reports/stage_8_github_readiness_audit.md)
  - [Stage 8.1 Pre-Git Cleanup Validation](reports/stage_8_1_pre_git_cleanup_validation.md)
- **Executed Notebooks:**
  - [03_exploratory_analysis.ipynb](notebooks/03_exploratory_analysis.ipynb)
  - [04_statistical_analysis.ipynb](notebooks/04_statistical_analysis.ipynb)
  - [05_model_training.ipynb](notebooks/05_model_training.ipynb)

---

## 17. Limitations

- **Historical Scope Only (2011–2012):** Trained exclusively on 2011–2012 Capital Bikeshare logs (`yr ∈ {0, 1}`). Results reflect historical 2012 holdout performance and **cannot be assumed to forecast present-day (2026) demand** without retraining on contemporary data.
- **No Station-Level or Geographic Information:** The dataset contains only city-wide Washington, D.C. aggregate counts; the system **cannot** forecast individual dock inventory, station stockouts, or station-to-station rebalancing routes.
- **Preserved Missing Intervals & Anomalies:** `165` missing hourly timestamps (including Hurricane Sandy's 36-hour outage) are preserved without zero imputation; `22` zero-humidity records on `2011-03-10` and `2,180` zero-windspeed records are preserved with quality flags; Weather Category 4 contains only `3` hourly records (`0` daily).
- **Unmodeled Quasi-Holidays & External Disruptions:** Largest test residuals occurred on unmarked holiday eves (Christmas Eve, Day after Thanksgiving), partially observed federal holidays (Veterans Day), and post-storm recovery days (Hurricane Sandy).
- **No Live Weather Integration or Real-Time Deployment:** The dashboard runs locally on historical 2011–2012 data and the stateless production model (`models/bike_model.joblib`). What-If charts are model-based scenarios rather than live weather API forecasts. Experimental rolling lag models in `models/experimental/` require observed recent demand (`168` hours for 1h-ahead) and are not connected to the dashboard; moreover, because multiple Stage 5.1 candidates were scored on Sep–Dec 2012, that holdout is no longer an untouched blind test set for further model selection.
- **Observational Relationships Only:** Correlations, rank tests, and permutation importances reflect statistical associations and predictive utility, not causal proof.

---

## 18. Future Improvements

- **Station-Level Spatial Forecasting:** Ingest modern dock-level trip logs and station coordinates to support neighborhood demand forecasting and dock-availability monitoring.
- **Exogenous Calendar & Event Features:** Incorporate quasi-holiday indicators (Christmas Eve, Black Friday, federal vs. private holiday distinction), local event calendars, and severe weather advisory flags.
- **Operationalizing Rolling Autoregressive Forecasting (Building on Stage 5.1):** Package the experimentally audited timestamp-aligned lag pipeline (`models/experimental/`) into a dedicated repository training/inference API with hour-conditional gap fallback, causality unit tests, and a separate rolling-forecast UI mode backed by a 7-day demand store.
- **Probabilistic Prediction Intervals:** Extend point forecasts with quantile gradient boosting or conformal prediction intervals to quantify rush-hour uncertainty.
- **Automated Retraining & Drift Monitoring:** Add scheduled data-drift checks and periodic retraining workflows for production deployment on live ridership feeds.

---

## 19. Dataset Citation & License Attribution

### Official UCI Dataset Citation
> Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894

**Associated Publication:**
> Fanaee-T, Hadi, and Gama, Joao (2013). *Event labeling combining ensemble detectors and background knowledge*. Progress in Artificial Intelligence, pp. 1–15, Springer Berlin Heidelberg. https://doi.org/10.1007/s13748-013-0040-3

### License Distinction
- **Project Source Code License (MIT License):** Original CycleSense source code, notebooks, dashboard, scripts, and documentation are licensed under the **MIT License** — see [LICENSE](LICENSE).
- **UCI Dataset License (CC BY 4.0 — Separate):** The UCI Bike Sharing Dataset (`data/raw/hour.csv`, `data/raw/day.csv`, and derived cleaned files in `data/processed/`) is distributed separately under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license ([https://creativecommons.org/licenses/by/4.0/](https://creativecommons.org/licenses/by/4.0/)). Original trip logs originate from Capital Bikeshare (Washington, D.C.) with weather from Freemeteo.
- **No Override of Dataset Attribution:** The code license and dataset license are strictly separate. The MIT License applies solely to CycleSense's original code and project files and does **not** override or replace the UCI dataset's CC BY 4.0 attribution requirements.
