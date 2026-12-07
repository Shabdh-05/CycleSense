# CycleSense — Stage 7.1 Cross-Document Consistency Validation Report

**Validation Date:** 2026-12-07

**Scope:** Cross-document consistency cleanup across `README.md` and `reports/model_training_report.md`, aligned against the approved `reports/CycleSense_Final_Project_Report.md`, `reports/model_improvement_experiment.md`, and `models/model_metrics.json`.

**Overall Validation Status:** **PASS** — All obsolete Fold 3 claims eliminated, all completed project deliverables indexed in `README.md`, technical consistency verified across documents, and all protected artifacts confirmed untouched.

---

## 1. Files Reviewed and Modified

| File | Action | Purpose |
| :--- | :---: | :--- |
| `README.md` | **Modified** | Corrected Fold 3 / 5-fold CV interpretation; added completed deliverables & folder structure entries; clarified experimental lag isolation and no-live-weather / stateless dashboard operation |
| `reports/model_training_report.md` | **Modified** | Corrected Fold 3 / 5-fold CV interpretation in Sections 9 and 13; added research-only cross-reference in Section 12 |
| `reports/CycleSense_Final_Project_Report.md` | **Reviewed only (Untouched)** | Authoritative approved technical reference (`46,566` bytes, last modified `2026-12-07 17:53:52`) |
| `reports/model_improvement_experiment.md` | **Reviewed only (Untouched)** | Authoritative Fold 3 month-by-month audit & Stage 5.1 experimental reference |
| `models/model_metrics.json` | **Reviewed only (Untouched)** | Authoritative ground-truth production holdout and 5-fold CV metrics |
| `reports/stage_7_1_documentation_validation.md` | **Created** | This validation report |

---

## 2. Exact Outdated Claims Corrected

| File & Location | Previous Outdated Claim | Corrected Technically Accurate Statement |
| :--- | :--- | :--- |
| `reports/model_training_report.md` — Section 9 (line 132) | `"Gradient Boosting outperforms Random Forest, Linear Regression, and Baseline across every single CV fold with substantially lower cross-fold variance"` | Gradient Boosting achieved the lowest mean 5-fold CV RMSE (`74.11 ± 11.73`) and lowest variance, outperformed Random Forest and Linear Regression across all five folds, and outperformed the `hr × workingday` baseline in **four of five folds** (Folds 1, 2, 4, and 5). On **Fold 3**, the baseline achieved `RMSE 63.15` vs. `77.44` for Gradient Boosting due to the `2011 → 2012` year-regime shift (`yr = 0` only in Fold 3 training) paired with accidental error cancellation in the season-blind baseline—not evidence that the baseline is a stronger overall model. |
| `reports/model_training_report.md` — Section 13 (line 190) | `"Lowest mean 5-fold TimeSeriesSplit RMSE (74.11 ± 11.73) and highest mean CV R² (0.768 ± 0.119), winning every single CV fold."` | Replaced `"winning every single CV fold"` with `"outperforming Random Forest and Linear Regression across all five folds and outperforming the hr × workingday baseline in four of five folds (with the baseline's lower Fold 3 RMSE of 63.15 vs. 77.44 resulting from the unseen 2011 → 2012 year-regime shift and accidental error cancellation rather than superior overall performance)."` |
| `README.md` — Section 12 (line 206) | `"Outperformed every other candidate across all 5 time-series CV folds, reaching R² = 0.907 (RMSE = 67.14) in Fold 5..."` | Updated to report lowest mean CV RMSE (`74.11 ± 11.73`, CV $R^2$ `0.768 ± 0.119`), outperforming RF and LR across all 5 folds and the baseline in 4 of 5 folds, explicitly explaining Fold 3 (`63.15` baseline vs. `77.44` GBR; 2011-only training vs. early-2012 validation + accidental error cancellation) and adding a concise Stage 5.1 experimental research note clarifying that `models/experimental/` lag models are not connected to `app.py`. |
| `README.md` — Section 13 (line 219) | `"Live hourly forecasting via src/prediction.py and models/bike_model.joblib..."` | Clarified to `"On-demand stateless scenario forecasting via src/prediction.py and models/bike_model.joblib (no live weather API integration or real-time telemetry)"` and `"interactive model-based Weather & Temperature What-If sensitivity charts."` |
| `README.md` — Top Note (line 5) | Hardcoded outdated `"~11 MB total"` estimate | Removed stale size estimate and noted inclusion of presentation materials alongside datasets, models, notebooks, reports, and visualizations. |

---

## 3. Completed Deliverables Indexed in `README.md`

Verified present in `README.md` (Section 4 Folder Structure and Section 16 Index, with all `32/32` local Markdown links resolving cleanly):

| Deliverable | Indexed in `README.md`? | Location |
| :--- | :---: | :--- |
| `reports/CycleSense_Final_Project_Report.md` | Yes | Section 4 & Section 16 |
| `reports/final_report_validation.md` | Yes | Section 4 & Section 16 |
| `reports/model_improvement_experiment.md` | Yes | Section 4 & Section 16 |
| `reports/stage_5_1_final_audit.md` | Yes | Section 4 & Section 16 |
| `reports/CycleSense_Project_Presentation.pptx` | Yes | Section 4 & Section 16 |
| `scripts/create_presentation.py` | Yes | Section 4 & Section 16 |
| `models/experimental/` | Yes | Section 4, Section 12, Section 16, Section 17 & Section 18 |

*Additionally indexed:* `reports/CycleSense_Presentation_Notes.md`, `reports/presentation_validation.md`, and `reports/stage_7_1_documentation_validation.md`.

*Experimental isolation callout verified:* Sections 4, 12, 16, and 17 of `README.md` (and Section 12 of `reports/model_training_report.md`) explicitly state that `models/experimental/` contains Stage 5.1 research artifacts operating under a rolling autoregressive contract that are **not connected to the production Streamlit prediction interface**.

---

## 4. Automated Search Results for Obsolete Claims & Technical Consistency

### 4.1 Obsolete Claim Scan

Regex scan executed across `README.md`, `reports/model_training_report.md`, and `reports/CycleSense_Final_Project_Report.md` for `every single cv fold`, `won every fold`, `won all five folds`, `winning every single cv fold`, `all 5 time-series cv folds`, and `live hourly forecasting`:

| Document | Obsolete Matches Found | Status |
| :--- | :---: | :---: |
| `README.md` | **0** | PASS |
| `reports/model_training_report.md` | **0** | PASS |
| `reports/CycleSense_Final_Project_Report.md` | **0** | PASS |

*(Historical audit records in `reports/model_improvement_experiment.md`, `reports/stage_5_1_final_audit.md`, and `reports/final_report_validation.md` quote the earlier phrasing strictly in past tense as audit findings and were intentionally left untouched.)*

### 4.2 Cross-Document Metric & Scope Parity

All `13/13` core shared numerical tokens (`47.58`, `70.87`, `0.8940`, `94.78`, `138.53`, `0.5950`, `74.11 ± 11.73`, `0.768 ± 0.119`, `63.15`, `77.44`, `2012-09-01`, `14,491`, `2,888`) verified identically across:
- `README.md` (`13/13`)
- `reports/model_training_report.md` (`13/13`)
- `reports/CycleSense_Final_Project_Report.md` (`13/13`)

Verified zero contradictions across all three documents regarding production holdout metrics, 5-fold CV Fold 3 interpretation, `2012-09-01` chronological split, stateless vs. rolling lag inference contracts, 2011–2012 historical scope, no station-level forecasting, and no live weather API integration.

---

## 5. Confirmation of Unmodified Approved Report & Protected Artifacts

Verified via byte size and last-modified timestamp inspection that the approved final report and every protected repository artifact remain completely unchanged:

| Protected Artifact | Size (bytes) | Last Modified | Status |
| :--- | ---: | :---: | :---: |
| `reports/CycleSense_Final_Project_Report.md` | `46,566` | `2026-12-07 17:53:52` | **Unchanged** |
| `data/raw/hour.csv` | `1,156,736` | `2013-12-20 12:10:44` | **Unchanged** |
| `data/raw/day.csv` | `57,569` | `2013-12-20 12:10:44` | **Unchanged** |
| `data/processed/bikes_hourly_clean.csv` | `3,341,518` | `2026-12-05 16:56:22` | **Unchanged** |
| `data/processed/bikes_daily_clean.csv` | `135,426` | `2026-12-05 16:56:22` | **Unchanged** |
| `models/bike_model.joblib` | `1,114,197` | `2026-12-05 20:45:28` | **Unchanged** |
| `models/model_metrics.json` | `9,009` | `2026-12-05 20:45:28` | **Unchanged** |
| `models/feature_metadata.json` | `2,832` | `2026-12-05 20:45:28` | **Unchanged** |
| `models/experimental/exp_best_lag1h_gbr.joblib` | `1,421,606` | `2026-12-07 16:21:45` | **Unchanged** |
| `models/experimental/experiment_results.json` | `21,964` | `2026-12-07 16:22:13` | **Unchanged** |
| `notebooks/03_exploratory_analysis.ipynb` | `70,962` | `2026-12-05 19:04:35` | **Unchanged** |
| `notebooks/04_statistical_analysis.ipynb` | `39,392` | `2026-12-05 20:32:27` | **Unchanged** |
| `notebooks/05_model_training.ipynb` | `51,145` | `2026-12-05 20:45:28` | **Unchanged** |
| `src/preprocessing.py` | `14,036` | `2026-12-05 16:56:05` | **Unchanged** |
| `src/train_model.py` | `20,405` | `2026-12-07 11:52:59` | **Unchanged** |
| `src/prediction.py` | `9,687` | `2026-12-05 20:36:39` | **Unchanged** |
| `app.py` | `88,654` | `2026-12-07 15:22:00` | **Unchanged** |
| `scripts/create_presentation.py` | `49,742` | `2026-12-07 17:12:56` | **Unchanged** |
| `reports/CycleSense_Project_Presentation.pptx` | `3,147,459` | `2026-12-07 17:13:15` | **Unchanged** |
