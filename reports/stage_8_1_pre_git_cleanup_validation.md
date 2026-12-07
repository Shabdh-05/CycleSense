# CycleSense — Stage 8.1 Pre-Git Cleanup & MIT License Validation Report

**Validation Date:** 2026-12-07

**Project Directory:** `C:\bike sharing\CycleSense`

**Overall Validation Status:** **PASS** — All approved pre-Git cleanup tasks completed and verified via automated validation, regression, and 8-page Streamlit `AppTest` checks. No Git repository was initialized and zero protected artifacts were modified.

---

## 1. Files Created and Modified

| File | Action | Summary of Change |
| :--- | :---: | :--- |
| `LICENSE` | **Created** | Added standard, complete MIT License text (`1,080` bytes) with explicit placeholder `Copyright (c) 2026 [COPYRIGHT HOLDER NAME]`. |
| `app.py` | **Modified** | Updated Model Performance page insight (lines `1515–1520`) to replace `"won all 5 expanding-window CV folds"` with accurate 4-of-5-folds & Fold 3 (`63.15` baseline vs. `77.44` GBR) wording. |
| `requirements.txt` | **Modified** | Added a clearly labelled optional presentation-generation dependency section (`python-pptx>=1.0.0,<2.0.0`, `Pillow>=10.0.0,<12.0.0`) without altering any existing runtime constraint. |
| `README.md` | **Modified** | Updated Section 19 license distinction (MIT for original code vs. separate UCI CC BY 4.0 data license, explicitly noting MIT does not override dataset attribution); added optional presentation-generation command (`python scripts/create_presentation.py`) to Section 15; indexed `LICENSE`, Stage 8, and Stage 8.1 docs in Sections 4 and 16. |
| `.gitignore` | **Modified** | Hardened with `.streamlit/cache/`, `*.pem`, `*.key`, `~$*.pptx`, `~$*.docx`, and `~$*.xlsx` while preserving all existing rules and updating header comments. |
| `notebooks/03_exploratory_analysis.ipynb` | **Modified** | Sanitized 1 local Windows workspace path string in Cell 1 stdout output (`c:\bike sharing\CycleSense\visualizations` → `visualizations/`). Code cells and all analytical outputs preserved verbatim. |
| `notebooks/05_model_training.ipynb` | **Modified** | Sanitized 3 local Windows workspace path strings in Cell 15 stdout output (`c:\bike sharing\CycleSense\models\...` → `models/...`). Code cells, smoke-test table, and all analytical outputs preserved verbatim. |
| `reports/stage_8_1_pre_git_cleanup_validation.md` | **Created** | This validation report. |

---

## 2. MIT License Creation & Required Placeholder Action

- **Created File:** `LICENSE` (`1,080` bytes, repository root).
- **License Text Verified:** Contains the complete standard MIT License text (`Permission is hereby granted, free of charge...` through `THE SOFTWARE IS PROVIDED "AS IS"...`).
- **Required Pre-Publication Edit:** The copyright line currently uses the explicit placeholder:
  ```text
  Copyright (c) 2026 [COPYRIGHT HOLDER NAME]
  ```
  **The author must replace `[COPYRIGHT HOLDER NAME]` with their real legal name (or preferred attribution name) before publishing to GitHub.**
- **Separate Dataset Licensing (`README.md` Section 19):** Explicitly states that original CycleSense code is licensed under MIT, the UCI Bike Sharing dataset (`data/raw/`, `data/processed/`) remains governed separately by **CC BY 4.0**, and the MIT license does **not** override the dataset's attribution requirements. No license file was added inside `data/`.

---

## 3. Dashboard CV Wording Correction (`app.py`)

- **Location:** `app.py`, lines `1515–1520` (Page 6: `Model Performance`).
- **Previous Wording:** `"won all 5 expanding-window CV folds"`
- **Updated Wording:** Accurately reports that Gradient Boosting (OHE) achieved the lowest mean 5-fold expanding-window CV error (`74.11 ± 11.73`), outperforming Random Forest and Linear Regression in all 5 folds and the `hr × workingday` baseline in 4 of 5 folds, while noting that the baseline achieved a lower Fold 3 RMSE (`63.15` vs. `77.44`) due to the `2011→2012` year-regime shift and accidental error cancellation.
- **No Logic Changed:** Zero modifications to model loading, evaluation calculations, metrics, or charts.

---

## 4. Presentation Dependencies & Reproducibility Verification

- **Inspected `scripts/create_presentation.py`:** Confirmed external third-party dependencies are strictly **`python-pptx`** (`pptx`) and **`Pillow`** (`PIL`), alongside Python standard library modules (`math`, `tempfile`, `pathlib`, `typing`). Confirmed portable project-root-relative paths (`ROOT = Path(__file__).resolve().parent.parent`, `OUT_PPTX = ROOT / "reports" / "CycleSense_Project_Presentation.pptx"`).
- **`requirements.txt`:** Added optional presentation section (`# python-pptx>=1.0.0,<2.0.0`, `# Pillow>=10.0.0,<12.0.0`); all 9 runtime constraints remain untouched.
- **`README.md` Section 15:** Added a dedicated optional subsection documenting `pip install "python-pptx>=1.0.0,<2.0.0" "Pillow>=10.0.0,<12.0.0"` followed by `python scripts/create_presentation.py`.
- **Existing Presentation Untouched:** `reports/CycleSense_Project_Presentation.pptx` was not regenerated or overwritten (`3,147,459` bytes, `2026-12-07 17:13:15`).

---

## 5. `.gitignore` Hardening Verification

- **Added Patterns:** `.streamlit/cache/`, `*.pem`, `*.key`, `~$*.pptx`, `~$*.docx`, `~$*.xlsx`.
- **Simulated Exclusion Check (`9/9` PASS):** Confirmed `__pycache__/*.pyc`, `.venv/`, `.env`, `.streamlit/secrets.toml`, `.streamlit/cache/*`, `~$*.pptx`, `~$*.docx`, `*.pem`, and `*.key` are ignored.
- **Simulated Trackability Check (`17/17` PASS):** Confirmed `LICENSE`, `data/raw/`, `data/processed/`, `models/bike_model.joblib`, `models/model_metrics.json`, `models/feature_metadata.json`, `models/experimental/`, `reports/`, `scripts/create_presentation.py`, `visualizations/` (including `dashboard_screenshots/`), and `notebooks/` all remain trackable.

---

## 6. Notebook Local-Path Cleanup Details

Inspection confirmed that all executable code cells in all three notebooks already used portable `Path.cwd()`-based root resolution; all 4 local Windows workspace paths existed **only** inside executed `stdout` output streams:

| Notebook | Cell | Change Made | Valid JSON? | Code Cells Changed? | Outputs Preserved | Remaining Local Paths |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `notebooks/03_exploratory_analysis.ipynb` | Cell 1 (output) | Replaced `c:\bike sharing\CycleSense\visualizations` with `visualizations/` | **Yes** | No | `14` code outputs (`25` cells) | **0** |
| `notebooks/04_statistical_analysis.ipynb` | — | No edits needed | **Yes** | No | `8` code outputs (`16` cells) | **0** |
| `notebooks/05_model_training.ipynb` | Cell 15 (output) | Replaced 3 `c:\bike sharing\CycleSense\models\...` lines with `models/...` | **Yes** | No | `10` code outputs (`16` cells) | **0** |

---

## 7. Automated Regression, AppTest & Consistency Results

All nine Stage 8.1 checks executed cleanly with exit code `0`:

| # | Verification Check | Result | Observed Evidence |
| :---: | :--- | :---: | :--- |
| 1 | Data validation (`python -m src.validate_data`) | **PASS** | `9/9` checks passed (`17,379` hourly, `731` daily, `165` missing hours preserved). |
| 2 | Prediction smoke test (`python -m src.prediction`) | **PASS** | Sample predictions returned cleanly (`655`, `847`, `0` rentals/hr). |
| 3 | Demand Analytics regression (`python -m src.test_demand_analytics`) | **PASS** | `7/7` unit scenarios + `7/7` Streamlit UI scenarios passed (`22s`). |
| 4 | Full 8-page Streamlit `AppTest` | **PASS** | All `8/8` pages rendered with `0` exceptions in `14.2s`; confirmed Model Performance page renders corrected Fold 3 text (`63.15` vs. `77.44`, `4 of 5 folds`). |
| 5 | Production model metrics unchanged | **PASS** | `models/model_metrics.json` verified: `MAE = 47.58`, `RMSE = 70.87`, `R² = 0.8940`. |
| 6 | Cross-artifact Fold 3 wording check | **PASS** | `0` obsolete hits and accurate Fold 3 wording verified across `app.py`, `README.md`, `reports/model_training_report.md`, and `reports/CycleSense_Final_Project_Report.md`. |
| 7 | `README.md` local Markdown links | **PASS** | All `35/35` local links resolve cleanly (including `LICENSE` and Stage 8/8.1 reports). |
| 8 | `.gitignore` exclusion & trackability simulation | **PASS** | `9/9` cache/secret/lock/key patterns ignored; `17/17` required Option A assets trackable. |
| 9 | MIT `LICENSE` text & placeholder verification | **PASS** | Complete standard MIT text (`1,080` B) with `Copyright (c) 2026 [COPYRIGHT HOLDER NAME]`. |

---

## 8. Protected Artifacts & Non-Publication Verification

Confirmed `Test-Path ".git"` is **`False`** (Git not initialized) and all protected project files remain completely unmodified:

| Protected Artifact | Size (bytes) | Last Modified | Status |
| :--- | ---: | :---: | :---: |
| `data/raw/hour.csv` | `1,156,736` | `2013-12-20 12:10:44` | **Unchanged** |
| `data/raw/day.csv` | `57,569` | `2013-12-20 12:10:44` | **Unchanged** |
| `data/processed/bikes_hourly_clean.csv` | `3,341,518` | `2026-12-05 16:56:22` | **Unchanged** |
| `data/processed/bikes_daily_clean.csv` | `135,426` | `2026-12-05 16:56:22` | **Unchanged** |
| `models/bike_model.joblib` | `1,114,197` | `2026-12-05 20:45:28` | **Unchanged** |
| `models/model_metrics.json` | `9,009` | `2026-12-05 20:45:28` | **Unchanged** |
| `models/feature_metadata.json` | `2,832` | `2026-12-05 20:45:28` | **Unchanged** |
| `models/experimental/exp_best_lag1h_gbr.joblib` | `1,421,606` | `2026-12-07 16:21:45` | **Unchanged** |
| `models/experimental/experiment_results.json` | `21,964` | `2026-12-07 16:22:13` | **Unchanged** |
| `reports/CycleSense_Final_Project_Report.md` | `46,566` | `2026-12-07 17:53:52` | **Unchanged** |
| `reports/CycleSense_Project_Presentation.pptx` | `3,147,459` | `2026-12-07 17:13:15` | **Unchanged** |
| `scripts/create_presentation.py` | `49,742` | `2026-12-07 17:12:56` | **Unchanged** |

---

## 9. Remaining Actions Before Git Initialization & Publication

1. **Replace Copyright Holder Placeholder in `LICENSE`:** Update `[COPYRIGHT HOLDER NAME]` on line 3 of `LICENSE` with your real name before making the initial commit.
2. **Optional Final-Report Licensing Note Sync (Post-Approval, If Desired):** `reports/CycleSense_Final_Project_Report.md` (Section 19, left untouched per Stage 8.1 rules) still states that no separate software license file has been assigned yet; you may optionally update that single parenthetical note to reference the MIT `LICENSE` file before publication.
3. **Initialize Git & Publish (Next Approved Stage):** Run `git init`, verify `git status` excludes `src/__pycache__/` and stages all Option A deliverables cleanly, commit, add the GitHub remote, update `<repository-url>` in `README.md` Section 14, and push.
