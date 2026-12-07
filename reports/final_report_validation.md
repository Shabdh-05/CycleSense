# CycleSense — Stage 7 Final Report Validation & Corrections Log

**Review Date:** 2026-12-07

**Reviewed Document:** `reports/CycleSense_Final_Project_Report.md` (`46,566` bytes, `340` lines)

**Overall Validation Verdict:** **PASS** — All technical corrections, Stage 5.1 experimental/audit disclosures, presentation parity checks, numerical audits, figure checks, and scope guardrails passed; all protected repository artifacts remain untouched.

---

## 1. Authoritative Source Artifacts Inspected

Every number, methodological claim, and scope statement in `reports/CycleSense_Final_Project_Report.md` was cross-checked directly against:

- `models/model_metrics.json` (production holdout, 5-fold `TimeSeriesSplit` CV, ablations, permutation importance)
- `models/experimental/experiment_results.json` and `models/experimental/experimental_metadata.json` (Stage 5.1 experiments)
- `reports/dataset_overview.md` and `reports/preprocessing_report.md`
- `reports/eda_report.md` and `reports/statistical_analysis_report.md`
- `reports/model_training_report.md`
- `reports/model_improvement_experiment.md` and `reports/stage_5_1_final_audit.md`
- `reports/CycleSense_Project_Presentation.pptx` and `reports/presentation_validation.md`
- `README.md`
- Live Python `3.11.8` runtime environment library versions

---

## 2. Sections Reviewed

All **19 top-level sections** of `reports/CycleSense_Final_Project_Report.md` were reviewed line by line:

| Section | Title | Review Outcome | Action Taken |
| :---: | :--- | :--- | :--- |
| 1 | Title Page | Accurate | Verified unchanged against `models/model_metrics.json` |
| 2 | Executive Summary | **2 issues found** (Fold 3 overclaim; missing Stage 5.1 summary; ambiguous `"live"` wording) | Corrected CV Fold 3 accuracy, added concise Stage 5.1 experimental + audit summary, replaced `"live Chrome QA"` with `"real-browser Chrome QA"` + explicit no-live-weather disclaimer |
| 3 | Introduction and Business Problem | Accurate | Verified consistent with EDA findings |
| 4 | Project Objectives and Scope | Accurate | Verified system-wide & 2011–2012 historical scope boundaries |
| 5 | Dataset Description and Source | Accurate | Verified schema, row/column counts, and file sizes |
| 6 | Data Understanding and Quality Assessment | **1 minor wording nuance** (Line 81 implied all 165 missing hours were zero-rental) | Clarified omitted hours reflect zero recorded rentals **or** service/logging interruptions (consistent with Hurricane Sandy 36-hour outage and Section 7) |
| 7 | Data Cleaning and Preprocessing | Accurate | Verified `temp * 47 - 8`, `atemp * 66 - 16`, `hum * 100`, `windspeed * 67`, `9/9` checks, and non-zero-fill policy |
| 8 | Exploratory Data Analysis | Accurate | Verified all YoY, intraday, seasonal, segment, and correlation figures + Figures 1–5 |
| 9 | Statistical Analysis and Hypothesis Testing | **1 sign-clarity improvement** (Line 155) | Clarified pairwise direction (`Summer vs. Fall: δ = +0.3153`; `Spring vs. Summer: δ = -0.2095`) alongside Holm-adjusted $p$-values |
| 10 | Machine Learning Methodology | **1 alignment update** (Line 174) | Clarified stateless omission of lags applies to the core production pipeline, cross-referencing Section 11.3 |
| 11 | Model Comparison and Evaluation | **2 critical issues found** (Fold 3 overclaim in 11.2; missing Stage 5.1 experimental/audit coverage) | Corrected Section 11.2 with accurate Fold 3 month-by-month explanation; added **Section 11.3** covering Stage 5.1 experiments, independent audit (`PASS WITH LIMITATIONS`), Figure 9, inference-contract non-comparability, and holdout disclosure |
| 12 | Model Diagnostics and Feature Importance | Accurate | Updated figure sequence cleanly (Figures 10–12) |
| 13 | Streamlit Dashboard Architecture and Features | **Ambiguous `"live"` wording** on KPIs/predictions/What-If | Clarified local-only historical operation (no live weather APIs or operational dispatch), changed `"live KPIs"` → `"dynamically computed historical KPIs"`, `"live inference"` → `"on-demand stateless inference"`, and explicitly framed What-If charts as **model-based scenarios**; updated Figures 13–15 |
| 14 | Key Business Findings and Recommendations | **Framing strengthened** | Explicitly framed all five recommendations as **proposed system-wide operational planning actions** inferred from historical patterns (not field-tested or proven operational gains); clarified future-deployment wording in Recommendation #4 |
| 15 | Technical Architecture and Tools Used | **Updated for Stages 5.1 & 6** | Added `models/experimental/*`, `scripts/create_presentation.py`, `reports/CycleSense_Project_Presentation.pptx`, `python-pptx 1.0.2`, and `Pillow 11.3.0`; verified all 10 runtime library versions directly in Python `3.11.8` |
| 16 | Limitations and Risks | **1 critical addition** | Added Limitation #6 detailing Stage 5.1 lag-history requirements (`168h`/`191h`), rolling vs. recursive evaluation, global median lag fallback (`~135.5`/hr), and holdout multi-candidate governance caveat |
| 17 | Future Enhancements | **1 alignment update** | Updated item #2 to build explicitly on verified Stage 5.1 experimental lag results (`src/train_rolling_model.py`, `src/rolling_prediction.py`, hour-conditional gap fallback, causality tests, separate rolling UI mode) |
| 18 | Conclusion | **Aligned & refined** | Replaced `"proved"` with `"demonstrated"`, updated 5-fold CV summary accurately (4 of 5 folds vs. Baseline; all 5 vs. RF/LR), and added accurately scoped Stage 5.1 summary |
| 19 | References | Accurate + refined | Confirmed UCI DOI `10.24432/C5W894`, Springer reference, and explicit **CC BY 4.0** data license vs. unassigned project code license distinction |

---

## 3. Summary of Key Technical Corrections Made

1. **Removed Overstated 5-Fold CV Claim (`Sections 2, 11.2, 18`):** Eliminated inaccurate statements that Gradient Boosting "won every fold" / "won all five folds." Replaced with the verified finding from `models/model_metrics.json` and `reports/model_improvement_experiment.md`: Gradient Boosting achieved the lowest mean CV RMSE (`74.11 ± 11.73`) and lowest variance, outperformed Random Forest and Linear Regression across all 5 folds, and outperformed the `hr × workingday` Baseline on 4 of 5 folds (Folds 1, 2, 4, and 5), while trailing the Baseline on Fold 3 (`77.44` vs. `63.15`) due to `yr = 0`-only training in Fold 3 paired with accidental error cancellation in the season-blind Baseline.
2. **Added Controlled Stage 5.1 Experiment & Forensic Audit (`Sections 2, 11.3, 15, 16, 17, 18`):**
   - Clearly separated the **stateless production model** (`models/bike_model.joblib`: holdout `MAE 47.58`, `RMSE 70.87`, `R² 0.8940`) from the **experimental rolling lag models** (`models/experimental/exp_best_lag1h_gbr.joblib`: holdout `MAE 28.79`, `RMSE 45.07`, `R² 0.9571`, 5-fold CV `50.65 ± 15.54`, Fold 3 `31.92`; `exp_best_lag24h_gbr.joblib`: holdout `RMSE 63.85`, `R² 0.9140`; rejected stateless tuned candidate: holdout `RMSE 75.01`).
   - Explicitly stated that `exp_best_lag1h_gbr.joblib` requires observed historical rentals (`168` hours / 7 full days for full-fidelity inference), that the `36.4%` holdout RMSE difference (`70.87 → 45.07`) is **not** an apples-to-apples comparison across identical inputs (nor a recursive multi-step forecast), and that evaluating three experimental candidates on Sep–Dec 2012 means **the holdout is no longer an untouched blind test set** for further model selection.
   - Incorporated the independent Stage 5.1 audit verdict (`PASS WITH LIMITATIONS`) and embedded Figure 9 (`../visualizations/model_improvement_comparison.png`).
3. **Eliminated Ambiguous Real-Time / Live-Feed Phrasing (`Sections 2, 13, 14, 15`):** Replaced `"live KPIs"` and `"live bike_model.joblib inference"` with `"dynamically computed historical KPIs"` and `"on-demand stateless inference"`, explicitly described What-If charts as model-based scenarios (not live weather forecasts), and framed all five business recommendations explicitly as proposed system-wide planning actions rather than field-proven operational gains.
4. **Resolved Minor Precision & Sign Ambiguities (`Sections 6, 9, 18`):** Clarified missing-hour omission causes on Line 81, clarified `Spring vs. Summer` Cliff's $\delta$ sign direction on Line 155, and replaced `"proved"` with `"demonstrated"` in Section 18.

---

## 4. Programmatic Numerical, Parity & Guardrail Validation

Executed via automated Python verification against repository artifacts:

| Check | Result | Details |
| :--- | :---: | :--- |
| **Numerical & Fact Consistency** | **PASS (`71 / 71`)** | All dataset counts, EDA stats, Mann–Whitney/Kruskal–Wallis/Holm values, production holdout & 5-fold CV metrics, Stage 5.1 experimental metrics, UCI DOI `10.24432/C5W894`, and `CC BY 4.0` license tokens verified verbatim against JSON and source reports. |
| **Report vs. 8-Slide Presentation Parity** | **PASS (`22 / 22`)** | All shared headline metrics, dataset counts, statistical values, production ML metrics, experimental lag metrics, and license attributions match `reports/CycleSense_Project_Presentation.pptx` with `0` contradictions. |
| **Overclaim Guardrail Audit** | **PASS** | `0` hits for `"won every fold"`, `"won all five folds"`, `"every single cv fold"`, `"live kpi"`, and `"proved"`. Every occurrence of `"live weather"` (`3`), `"real-time"` (`4`), `"station-level"` (`5`), `"blind test set"` (`3`), and `"apples-to-apples"` (`2`) was verified to appear exclusively inside explicit scope disclaimers, audit caveats, or future enhancements. |
| **Runtime Library Versions** | **PASS (`10 / 10`)** | Verified directly in Python `3.11.8`: Pandas `2.3.2`, NumPy `2.3.3`, SciPy `1.16.2`, Scikit-learn `1.7.2`, Joblib `1.5.2`, Matplotlib `3.10.6`, Seaborn `0.13.2`, Plotly `7.2.0`, Streamlit `1.68.0`, plus `python-pptx 1.0.2` and `Pillow 11.3.0`. |

---

## 5. Word Count & Figure-Reference Validation

- **Document Size:** `46,566` bytes (`340` lines, `19` numbered sections).
- **Word Count:** `6,034` whitespace-delimited markdown tokens (`6,231` rendered alphanumeric word tokens across prose, tables, and captions).
- **Figure Reference & Sequential Numbering Check:** **15 / 15** embedded Markdown image links resolve cleanly to existing PNG files (`0` missing images), numbered sequentially `Figure 1` through `Figure 15`:

| Fig # | Relative Path in Report | Exists? | File Size (bytes) |
| :---: | :--- | :---: | ---: |
| 1 | `../visualizations/overall_demand_yoy.png` | Yes | `335,462` |
| 2 | `../visualizations/hourly_demand.png` | Yes | `378,731` |
| 3 | `../visualizations/customer_type_analysis.png` | Yes | `322,063` |
| 4 | `../visualizations/temperature_demand.png` | Yes | `799,759` |
| 5 | `../visualizations/weather_demand.png` | Yes | `179,540` |
| 6 | `../visualizations/stat_customer_segments_workingday.png` | Yes | `374,309` |
| 7 | `../visualizations/stat_seasonal_posthoc.png` | Yes | `285,968` |
| 8 | `../visualizations/model_comparison.png` | Yes | `150,828` |
| 9 | `../visualizations/model_improvement_comparison.png` | Yes | `296,948` |
| 10 | `../visualizations/actual_vs_predicted.png` | Yes | `633,903` |
| 11 | `../visualizations/residual_analysis.png` | Yes | `386,582` |
| 12 | `../visualizations/feature_importance.png` | Yes | `187,644` |
| 13 | `../visualizations/dashboard_screenshots/01_executive_overview.png` | Yes | `438,937` |
| 14 | `../visualizations/dashboard_screenshots/05_demand_prediction.png` | Yes | `254,389` |
| 15 | `../visualizations/dashboard_screenshots/06_model_performance.png` | Yes | `839,807` |

---

## 6. Unresolved Cross-Repository Discrepancies (Out of Stage 7 Scope)

Per Stage 7 project protection rules, no files outside `reports/CycleSense_Final_Project_Report.md` and `reports/final_report_validation.md` were modified. Consequently, the following pre-Stage-5.1 files retain earlier narrative phrasing and remain candidates for a future pre-publication documentation cleanup if desired:

1. `reports/model_training_report.md` (lines 132 & 190) and `README.md` (line 206): still state that Gradient Boosting outperformed all candidates across "every single CV fold" / "all 5 time-series CV folds" without noting Fold 3's Baseline RMSE (`63.15` vs. `77.44`).
2. `README.md` (Sections 4, 16): does not yet index the post-Stage-2 deliverables (`models/experimental/*`, `reports/CycleSense_Final_Project_Report.md`, `reports/model_improvement_experiment.md`, `reports/stage_5_1_final_audit.md`, `scripts/create_presentation.py`, `reports/CycleSense_Project_Presentation.pptx`).
3. `reports/CycleSense_Final_Project_Report.md` itself has **zero unresolved discrepancies**.

---

## 7. Project Protection Verification

Confirmed via file size and modification timestamp audit that **zero protected files were altered**:

| Protected Artifact | Size (bytes) | Last Modified | Status |
| :--- | ---: | :---: | :---: |
| `data/raw/hour.csv` | `1,156,736` | `2013-12-20 12:10:44` | Untouched |
| `data/raw/day.csv` | `57,569` | `2013-12-20 12:10:44` | Untouched |
| `data/processed/bikes_hourly_clean.csv` | `3,341,518` | `2026-12-05 16:56:22` | Untouched |
| `data/processed/bikes_daily_clean.csv` | `135,426` | `2026-12-05 16:56:22` | Untouched |
| `models/bike_model.joblib` | `1,114,197` | `2026-12-05 20:45:28` | Untouched |
| `models/model_metrics.json` | `9,009` | `2026-12-05 20:45:28` | Untouched |
| `models/feature_metadata.json` | `2,832` | `2026-12-05 20:45:28` | Untouched |
| `models/experimental/exp_best_lag1h_gbr.joblib` | `1,421,606` | `2026-12-07 16:21:45` | Untouched |
| `models/experimental/exp_best_lag24h_gbr.joblib` | `1,516,310` | `2026-12-07 16:21:45` | Untouched |
| `models/experimental/exp_best_stateless_gbr.joblib` | `1,613,958` | `2026-12-07 16:21:45` | Untouched |
| `models/experimental/experiment_results.json` | `21,964` | `2026-12-07 16:22:13` | Untouched |
| `models/experimental/experimental_metadata.json` | `2,981` | `2026-12-07 16:22:13` | Untouched |
| `app.py` | `88,654` | `2026-12-07 15:22:00` | Untouched |
| `scripts/create_presentation.py` | `49,742` | `2026-12-07 17:12:56` | Untouched |
| `reports/CycleSense_Project_Presentation.pptx` | `3,147,459` | `2026-12-07 17:13:15` | Untouched |
| `reports/model_training_report.md` | `17,841` | `2026-12-05 20:46:34` | Untouched |
| `reports/model_improvement_experiment.md` | `17,202` | `2026-12-07 16:24:43` | Untouched |
| `reports/stage_5_1_final_audit.md` | `17,908` | `2026-12-07 16:36:34` | Untouched |
