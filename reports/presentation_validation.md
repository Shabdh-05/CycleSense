# CycleSense — Stage 6 Presentation Validation Report

**Validation Date:** 2026-12-07

**Project:** CycleSense — Bike-Sharing Demand Analysis & Forecasting

**Validated Deliverables:**
- `scripts/create_presentation.py` (portable, project-root-relative PowerPoint generator script)
- `reports/CycleSense_Project_Presentation.pptx` (`3,147,459` bytes)
- `reports/CycleSense_Presentation_Notes.md` (`22,372` bytes)
- `reports/presentation_validation.md` (this report)

**Overall Validation Status:** **PASS** — `scripts/create_presentation.py` executed cleanly from the CycleSense project root (`exit code 0`), all automated structural, image, numerical, scope-guardrail, and native PowerPoint visual rendering checks passed, and all existing project datasets, models, notebooks, source code, visualizations, and prior reports remain untouched.

---

## 1. File Existence, Slide Count & Geometry Check

Verified programmatically with `python-pptx 1.0.2`:

| Check | Requirement | Observed Result | Status |
| :--- | :--- | :--- | :---: |
| Portable generator script | `scripts/create_presentation.py` with relative paths | Exists, uses `Path(__file__).resolve().parent.parent` + `tempfile.TemporaryDirectory()`, ran from project root (`exit code 0`) | PASS |
| Dependencies verified | `python-pptx`, `Pillow`, `matplotlib`, `pandas`, `numpy` | `python-pptx 1.0.2`, `Pillow 11.3.0`, `matplotlib 3.10.6`, `pandas 2.3.2`, `numpy 2.3.3` | PASS |
| Presentation file exists | `reports/CycleSense_Project_Presentation.pptx` | Exists (`3,147,459` bytes, editable `.pptx`) | PASS |
| Speaker notes file exists | `reports/CycleSense_Presentation_Notes.md` | Exists (`22,372` bytes) | PASS |
| Slide count | Exactly 8 slides | **8 slides** | PASS |
| Slide dimensions | 16:9 widescreen | **`13.333" × 7.500"`** (aspect ratio `1.7777`) | PASS |
| Bounding-box overflow | Zero shapes outside `0..13.333" × 0..7.500"` | **0 out-of-bounds shapes** across all 8 slides | PASS |
| Consistent brand palette | Deep Teal `#0F4C5C`, `#F8FAFC` / `#EEF3F6` surfaces, `#0F172A` text | Applied uniformly across all 8 slides | PASS |

### Per-Slide Structural Inventory

| Slide | Title | Shapes | Words | Embedded Pictures | Tables | Out-of-Bounds Shapes |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | Title and Project Introduction | 45 | 95 | 0 (vector motif) | 0 | 0 |
| 2 | Business Problem and Objectives | 33 | 296 | 0 | 0 | 0 |
| 3 | Dataset and Data Engineering | 62 | 329 | 0 (5-stage vector pipeline) | 0 | 0 |
| 4 | Exploratory Data Analysis: Discovering Demand Patterns | 35 | 199 | 2 | 0 | 0 |
| 5 | Statistical Analysis | 22 | 297 | 2 | 1 | 0 |
| 6 | Machine Learning and Model Evaluation | 40 | 249 | 2 | 1 | 0 |
| 7 | CycleSense Interactive Dashboard | 28 | 211 | 4 | 0 | 0 |
| 8 | Conclusions, Recommendations and Future Scope | 29 | 398 | 0 | 0 | 0 |

---

## 2. Image & Chart Availability and Aspect-Ratio Verification

All 10 embedded visuals come directly from real CycleSense analysis outputs (`visualizations/`) and real Chrome browser captures (`visualizations/dashboard_screenshots/`). Every image was placed with exact aspect-ratio preservation (`0.0%` distortion):

| Slide | Source Artifact Path | Source Status | Source Dimensions | Embedded Dimensions | Placed Size (in) | Aspect-Ratio Error |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 4 | `visualizations/hourly_demand.png` | Exists | `3066 × 1066` | `3066 × 1066` | `6.16" × 2.14"` | `0.0%` |
| 4 | `visualizations/temperature_demand.png` | Exists | `3066 × 1067` | `3066 × 1067` | `5.86" × 2.04"` | `0.0%` |
| 5 | `visualizations/stat_customer_segments_workingday.png` | Exists | `2966 × 1167` | `2966 × 1167` | `5.87" × 2.31"` | `0.0%` |
| 5 | `visualizations/stat_seasonal_posthoc.png` | Exists | `3035 × 1224` | `3035 × 1224` | `5.87" × 2.37"` | `0.0%` |
| 6 | `visualizations/model_comparison.png` | Exists | `3149 × 1001` | `3149 × 1001` | `5.98" × 1.90"` | `0.0%` |
| 6 | `visualizations/actual_vs_predicted.png` | Exists | `3066 × 1086` | `3066 × 1086` | `5.42" × 1.92"` | `0.0%` |
| 7 | `visualizations/dashboard_screenshots/01_executive_overview.png` | Exists | `1440 × 2806` | `1440 × 1020` (viewport crop) | `3.50" × 2.48"` | `0.0%` |
| 7 | `visualizations/dashboard_screenshots/02_demand_analytics.png` | Exists | `1440 × 2646` | `1440 × 1020` (viewport crop) | `3.50" × 2.48"` | `0.0%` |
| 7 | `visualizations/dashboard_screenshots/05_demand_prediction.png` | Exists | `1440 × 2073` | `1185 × 785` (viewport crop) | `3.74" × 2.48"` | `0.0%` |
| 7 | `visualizations/dashboard_screenshots/06_model_performance.png` | Exists | `1440 × 5299` | `1185 × 840` (viewport crop) | `3.50" × 2.48"` | `0.0%` |

*Note on Slide 7 viewport crops:* Because the full-page Chrome captures are tall vertical scroll images (`1440 × 2073` up to `1440 × 5299`), clean unstretched desktop viewport crops were generated in the scratch directory strictly for slide legibility without modifying any original PNG inside `visualizations/dashboard_screenshots/`.

---

## 3. Native PowerPoint Visual Inspection Log (`1920 × 1080` PNG Export)

All 8 slides were exported directly to `1920 × 1080` PNG images using Microsoft PowerPoint (`Office16/POWERPNT.EXE` via COM automation) and visually inspected image-by-image:

| Slide | Visual Inspection Outcome | Visual Refinements Applied & Re-Verified |
| :---: | :--- | :--- |
| 1 | **PASS** — Crisp cover hierarchy, bicycle/mobility vector emblem, 4 aligned KPI cards, legible footer attribution box. | Tightened dark attribution box height (`0.92"` → `0.72"`) and centered vertically for balanced bottom whitespace. |
| 2 | **PASS** — Clear two-column problem/objectives balance and prominent amber system-wide scope banner with zero clipping. | Verified clean on first render. |
| 3 | **PASS** — Clean 5-stage horizontal data pipeline, crisp dataset summary card, and clear 165-missing-hour rationale card. | Verified clean on first render. |
| 4 | **PASS** — Four top KPI cards, structured left findings, and two full-width EDA charts with sharp labels and legends. | Verified clean on first render. |
| 5 | **PASS** — Clean non-parametric explanation box, 5-row test table, practical interpretation card, and two statistical plots. | Shortened right-column chart captions so both fit cleanly on a single centered line with generous bottom padding. |
| 6 | **PASS** — Four top KPI cards (holdout + separate 5-fold TS-CV), 4-model comparison table with highlighted GBR row, and two ML plots. | Verified clean on first render. |
| 7 | **PASS** — Clean 8-page menu, teal QA Verified card, and symmetrical 2×2 grid of 4 real browser screenshots. | Upgraded from 3 screenshots to a balanced 2×2 grid of 4 real captures; trimmed `crop_pred` bottom (`1225` → `1175` px) to remove a 3px edge peek of the next heading; standardized all 4 captions to crisp single-line labels; re-exported and re-inspected `Slide7.PNG`. |
| 8 | **PASS** — Balanced 3-column layout separating operational planning, honest limitations, and Stage 5.1 experimental research, anchored by a dark-teal closing banner. | Verified clean on first render. |

---

## 4. Numerical & Factual Consistency Verification

All `37/37` programmatic metric and citation tokens extracted from `CycleSense_Project_Presentation.pptx` matched the repository source-of-truth files (`models/model_metrics.json`, `models/experimental/experiment_results.json`, `reports/CycleSense_Final_Project_Report.md`, `reports/statistical_analysis_report.md`, and `reports/stage_5_1_final_audit.md`) with **0 discrepancies**:

| Category | Verified Ground-Truth Values Checked in Slides | Source of Truth | Status |
| :--- | :--- | :--- | :---: |
| Dataset Scope | `17,379` hourly, `731` daily, `3,292,679` total rentals, `165` missing hours, `9/9` QA checks | `reports/dataset_overview.md`, `reports/preprocessing_report.md` | PASS |
| EDA Findings | `+64.88%` YoY growth, `81.17%` Registered / `18.83%` Casual, Summer `5,644`/day vs. Winter `2,604`/day, `-45.5%` rain/snow drop | `reports/eda_report.md` | PASS |
| Statistical Tests | Daily `cnt` `p = 0.1186` ($\delta = +0.072$), Registered `p = 1.41e-16` ($\delta = +0.380$), Casual `p = 3.79e-29` ($\delta = -0.515$), Seasonal `H = 250.93` (`p = 4.11e-54`, $\eta_H^2 = 0.341$), Spring vs. Fall `p_Holm = 0.0908`, lag-1 autocorrelation `r = 0.849` | `reports/statistical_analysis_report.md` | PASS |
| Production Holdout (`>= 2012-09-01`, `n = 2,888`) | **GBR (OHE):** `MAE 47.58`, `RMSE 70.87`, `R² 0.8940` \| **RF (OHE):** `50.48` / `75.72` / `0.8790` \| **LR:** `88.30` / `119.10` / `0.7006` \| **Baseline:** `94.78` / `138.53` / `0.5950` (`Train n = 14,491`) | `models/model_metrics.json` | PASS |
| Separate 5-Fold `TimeSeriesSplit` CV | **GBR (OHE):** `RMSE 74.11 ± 11.73`, `R² 0.768 ± 0.119` \| **RF:** `80.64 ± 17.9` / `0.730` \| **LR:** `104.26 ± 15.8` / `0.589` \| **Baseline:** `120.22 ± 39.0` / `0.470` | `models/model_metrics.json` | PASS |
| Stage 5.1 Experimental Lag Model | **Experimental 1h-Ahead GBR:** Holdout `RMSE 45.07`, `MAE 28.79`, `R² 0.9571`; strictly flagged as experimental rolling 1h-ahead (not production) and multi-candidate holdout (not untouched blind test) | `models/experimental/experiment_results.json`, `reports/stage_5_1_final_audit.md` | PASS |
| Dataset Attribution & Licensing | UCI Bike Sharing Dataset DOI `10.24432/C5W894`; **CC BY 4.0** data license explicitly distinguished from project source code license | `README.md`, `reports/CycleSense_Final_Project_Report.md` | PASS |

---

## 5. Scientific Honesty & Scope Guardrails Check

| Guardrail | Verification Result | Status |
| :--- | :--- | :---: |
| System-wide vs. station-level scope | Slides 2, 7, and 8 explicitly state that data is system-wide Capital Bikeshare aggregate demand (no station IDs or GPS rebalancing). | PASS |
| No unsupported real-time / deployment claims | Framed accurately as a historical 2011–2012 analytics & forecasting prototype; no claims of live telemetry or operational deployment. | PASS |
| Correlation & significance ≠ causation | Slide 5 and Speaker Notes explicitly state that statistical significance and correlation do not establish causation and disclose serial autocorrelation (`r = 0.849`). | PASS |
| Implemented vs. future scope separation | Implemented 8-page dashboard & production GBR model are cleanly separated from Stage 5.1 experimental research and future roadmap items on Slide 8. | PASS |
| Experimental lag-model disclaimer | Slide 8 and Q&A #6 explicitly distinguish the rolling 1h-ahead contract (`t-1h`..`t-168h` realized `cnt`) from the stateless production dashboard model and warn that Sep–Dec 2012 was used to compare multiple experimental candidates. | PASS |

---

## 6. Speaker Notes Validation

- **Spoken Script Length:** `1,435` words across 8 slides (`~9.0–9.6` minutes at `150–160` wpm) — squarely inside the `7–10 minute` target presentation slot.
- **Total Document Length:** `3,144` words including delivery timing table, visual callout cues per slide, and **10 Evaluator Q&A** defenses covering chronological splitting, un-imputed 165 missing hours, workday segment cancellation, serial autocorrelation, Fold 3 baseline comparison, Stage 5.1 experimental lag isolation, `yr` permutation importance, station-level scope, dashboard partial-day safeguard, and CC BY 4.0 vs. code licensing.

---

## 7. Unmodified Pre-Existing Project Artifacts Check

Verified file sizes and last-modified timestamps confirm **zero modifications** to any pre-existing dataset, model, notebook, dashboard module, visualization, or prior report:

| Artifact | Size (bytes) | Last Modified | Status |
| :--- | :---: | :---: | :---: |
| `data/raw/hour.csv` | `1,156,736` | `2013-12-20 12:10:44` | Unchanged |
| `data/raw/day.csv` | `57,569` | `2013-12-20 12:10:44` | Unchanged |
| `data/processed/bikes_hourly_clean.csv` | `3,341,518` | `2026-12-05 16:56:22` | Unchanged |
| `data/processed/bikes_daily_clean.csv` | `135,426` | `2026-12-05 16:56:22` | Unchanged |
| `models/bike_model.joblib` | `1,114,197` | `2026-12-05 20:45:28` | Unchanged |
| `models/model_metrics.json` | `9,009` | `2026-12-05 20:45:28` | Unchanged |
| `models/feature_metadata.json` | `2,832` | `2026-12-05 20:45:28` | Unchanged |
| `models/experimental/exp_best_lag1h_gbr.joblib` | `1,421,606` | `2026-12-07 16:21:45` | Unchanged |
| `models/experimental/experiment_results.json` | `21,964` | `2026-12-07 16:22:13` | Unchanged |
| `app.py` | `88,654` | `2026-12-07 15:22:00` | Unchanged |
| `reports/CycleSense_Final_Project_Report.md` | `36,201` | `2026-12-07 15:40:19` | Unchanged |
| `reports/stage_5_1_final_audit.md` | `17,908` | `2026-12-07 16:36:34` | Unchanged |

---

## 8. Limitations of Validation

- Visual rendering was verified via Microsoft PowerPoint (`Office16`) desktop PNG export on Windows using `Segoe UI`. Opening the `.pptx` on macOS/Linux without `Segoe UI` installed may trigger standard font substitution (e.g., Liberation Sans / Helvetica Neue), though generous vertical padding was built into every text container to absorb minor cross-platform metric differences cleanly.
