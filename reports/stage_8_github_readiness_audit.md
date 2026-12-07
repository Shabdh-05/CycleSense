# CycleSense — Stage 8 GitHub Repository Readiness Audit

**Audit Date:** 2026-12-07

**Audited Project Root:** `C:\bike sharing\CycleSense`

**Audit Mode:** Strictly Read-Only (no Git initialization, no commits, no file modifications, no license creation, no notebook edits)

**Repository Strategy:** Option A — Track raw datasets, processed datasets, production & experimental model artifacts, notebooks, reports, presentation materials, and visualizations directly so a fresh clone runs immediately without external downloads or retraining.

---

## 1. Executive Verdict

**VERDICT: `READY WITH ACTIONS`**

The CycleSense project has a strong, well-structured technical foundation for public GitHub publication under Option A:
- **Zero credentials, secrets, API keys, private keys, email addresses, or OS usernames** were detected anywhere in the repository.
- **Total trackable repository size is only `23.35 MB`** (`68` files; largest file `3.19 MB`), well below GitHub's `50 MB` soft warning and `100 MB` hard limit — **Git LFS is not required**.
- **All Python modules (`app.py`, `src/*.py`, `scripts/create_presentation.py`) use portable `Path(__file__).resolve()` paths**, and a fresh clone can immediately launch the Streamlit dashboard and run validation/training commands.
- **All core Markdown reports (`README.md`, `CycleSense_Final_Project_Report.md`, `model_training_report.md`) are mutually consistent** on production metrics, Fold 3 interpretation, stateless vs. rolling lag contracts, and scope boundaries.

The verdict is **`READY WITH ACTIONS`** rather than unconditional `READY` because **one unresolved user decision** (selecting a code license) and **four targeted pre-publication cleanup items** remain before running `git init` and publishing:
1. **Unresolved Decision (Required):** Decide on a project code license (e.g., MIT, Apache 2.0, or deliberate All Rights Reserved) and add a root `LICENSE` file if open-sourcing.
2. **Dashboard UI Consistency Fix (High Priority):** Update a single remaining outdated Fold 3 phrase in `app.py` (line `1517`: `"won all 5 expanding-window CV folds"`).
3. **Presentation Reproducibility Gap (Medium Priority):** Add `python-pptx` (and explicit `Pillow`) to `requirements.txt` (e.g., as optional presentation dependencies) and add `python scripts/create_presentation.py` to `README.md` Section 15.
4. **Hygiene Polish (Low Priority):** Harden `.gitignore` with Office lock files (`~$*.pptx`), `.streamlit/cache/`, and key-file patterns (`*.pem`, `*.key`), and optionally remove 4 local Windows workspace paths (`c:\bike sharing\CycleSense\...`) printed in two executed notebook output cells (`03_exploratory_analysis.ipynb` Cell 1; `05_model_training.ipynb` Cell 15).

---

## 2. Repository Inventory and Size Summary

*Verified finding:* `C:\bike sharing\CycleSense` currently contains **77 files** across **13 directories** totaling **`24,722,106` bytes (`23.58 MB`)** on disk. No `.git/` directory exists.

| Category | Paths Included | File Count | Total Bytes | Size (MB) | Git Trackability (Current `.gitignore`) |
| :--- | :--- | :---: | ---: | ---: | :---: |
| **Source Code** | `app.py`, `src/*.py` (6 modules) | 7 | 196,813 | 0.19 | Trackable |
| **Notebooks** | `notebooks/03..05_*.ipynb` | 3 | 161,499 | 0.15 | Trackable |
| **Raw Datasets** | `data/raw/hour.csv`, `day.csv` | 2 | 1,214,305 | 1.16 | Trackable |
| **Processed Datasets** | `data/processed/bikes_hourly_clean.csv`, `bikes_daily_clean.csv` | 2 | 3,476,944 | 3.32 | Trackable |
| **Production Models & Metadata** | `models/bike_model.joblib`, `model_metrics.json`, `feature_metadata.json` | 3 | 1,126,038 | 1.07 | Trackable |
| **Experimental Models & Metadata** | `models/experimental/*` (3 `.joblib` + 2 `.json`) | 5 | 4,576,819 | 4.36 | Trackable |
| **Reports & Validation Logs** | `reports/*.md` (10 analysis/audit/validation reports) | 10 | 185,775 | 0.18 | Trackable |
| **Presentation & Generator Script** | `scripts/create_presentation.py`, `reports/CycleSense_Project_Presentation.pptx`, `CycleSense_Presentation_Notes.md`, `presentation_validation.md` | 4 | 3,232,802 | 3.08 | Trackable |
| **Static Visualizations** | `visualizations/*.png` | 20 | 6,932,004 | 6.61 | Trackable |
| **Dashboard Screenshots** | `visualizations/dashboard_screenshots/*.png` | 8 | 3,352,924 | 3.20 | Trackable |
| **Config, Dependencies & README** | `.gitignore`, `.streamlit/config.toml`, `requirements.txt`, `README.md` | 4 | 30,656 | 0.03 | Trackable |
| **Python Cache Artifacts** | `src/__pycache__/*.pyc` (CPython 3.11 & 3.13 bytecode) | 9 | 235,527 | 0.22 | **Ignored** |
| **Trackable Subtotal** | All Option A deliverables | **68** | **24,486,579** | **23.35** | **Tracked** |
| **Total on Disk** | Trackable + Ignored caches *(before writing this report)* | **77** | **24,722,106** | **23.58** | — |

*(Directory inventory: `.streamlit/`, `data/`, `data/raw/`, `data/processed/`, `models/`, `models/experimental/`, `notebooks/`, `reports/`, `scripts/`, `src/`, `src/__pycache__/`, `visualizations/`, `visualizations/dashboard_screenshots/`.)*

---

## 3. `.gitignore` Assessment

### 3.1 Verified Coverage (Read-Only Simulation Without `git init`)
Direct inspection of `.gitignore` (`62` lines) and programmatic pattern simulation across all `77` existing files verified:

| Exclusion Category | Covered in `.gitignore`? | Patterns Present |
| :--- | :---: | :--- |
| Python bytecode & caches | **Yes** | `__pycache__/`, `*.py[cod]`, `*$py.class` |
| Virtual environments | **Yes** | `.venv/`, `venv/`, `env/`, `ENV/` |
| Jupyter checkpoints | **Yes** | `.ipynb_checkpoints/`, `*.ipynb_checkpoints` |
| Test / lint / coverage caches | **Yes** | `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`, `.coverage`, `htmlcov/` |
| Secrets & environment files | **Yes** | `.env`, `.env.*`, `!.env.example`, `.streamlit/secrets.toml` |
| Logs & temporary files | **Yes** | `*.log`, `*.tmp`, `*.bak`, `logs/`, `tmp/`, `temp/` |
| IDE & OS artifacts | **Yes** | `.vscode/`, `.idea/`, `*.swp`, `*.swo`, `*~`, `.DS_Store`, `Thumbs.db`, `desktop.ini` |
| Streamlit cache directories | **Partial** | `.streamlit/secrets.toml` ignored; `.streamlit/cache/` not explicitly listed |
| Office temporary lock files | **No** | `~$*.pptx` / `~$*.docx` not listed |
| Private key extensions | **No** | `*.pem`, `*.key` not explicitly listed |

- **Files Excluded by Current Rules (`9` files, `235,527 B`):** All 9 bytecode files in `src/__pycache__/` (`dashboard_utils`, `prediction`, `preprocessing`, `test_demand_analytics`, `train_model`, `validate_data` `.pyc` files) are properly excluded.
- **Required Option A Assets Confirmed Trackable (`100%`):** `data/raw/`, `data/processed/`, `models/bike_model.joblib`, `models/model_metrics.json`, `models/feature_metadata.json`, `models/experimental/`, `reports/`, `scripts/create_presentation.py`, `visualizations/` (including `dashboard_screenshots/`), and `notebooks/` are all trackable with **0 unintended exclusions**.

### 3.2 Recommendations for `.gitignore` (Future Pre-Git Stage)
- Add `~$*.pptx`, `~$*.docx`, `~$*.xlsx` to prevent Microsoft Office lock files from accidentally being staged when viewing `CycleSense_Project_Presentation.pptx`.
- Add `.streamlit/cache/` and `*.pem` / `*.key` as defense-in-depth.
- Update the header comments (lines 3–7) to list `models/experimental/`, `scripts/create_presentation.py`, `reports/*.pptx`, and `visualizations/dashboard_screenshots/*.png`.

---

## 4. Secret, Privacy & Local-Path Scan Findings

A read-only pattern scan was executed across all non-binary source, notebook, config, JSON, and Markdown files (checking AWS keys, private key headers, GitHub/API/Bearer tokens, password/secret assignments, database URIs, email addresses, OS usernames, and local Windows drive paths). **No actual secret values exist or are printed.**

### 4.1 Verified Security Results
- **API Keys, Access Tokens, Passwords, Private Keys, DB Credentials:** **0 findings** (`CLEAN`).
- **Personal Information (Emails, Usernames such as OS profile folder names):** **0 findings** (`CLEAN`).
- **Hardcoded Secrets / `.env` / `.streamlit/secrets.toml` files:** **0 files present** (`CLEAN`).

### 4.2 Low-Severity Informational / Local-Path Findings

| File | Location | Risk Category | Assessment |
| :--- | :--- | :--- | :--- |
| `notebooks/03_exploratory_analysis.ipynb` | Cell 1 output (JSON line 35) | Local Windows workspace path | Prints local folder path (`<drive>:\bike sharing\CycleSense\visualizations`); contains **no username or PII**. Low privacy risk; optional cosmetic cleanup recommended. |
| `notebooks/05_model_training.ipynb` | Cell 15 output (JSON lines 793–795) | Local Windows workspace path | Prints local saved artifact paths (`<drive>:\bike sharing\CycleSense\models\...`); contains **no username or PII**. Low privacy risk; optional cosmetic cleanup recommended. |
| `reports/CycleSense_Final_Project_Report.md` | Line 235 | Internal `scratch/` mention | Transparently discloses that the Stage 5.1 experimental training script resided in an external scratch directory rather than inside the repository. Not a secret or PII. |
| `reports/stage_5_1_final_audit.md` | Lines 11, 27, 136 | Internal `scratch/` mention | Same transparent audit governance note documenting the Stage 5.1 reproducibility gap. Not a secret or PII. |

---

## 5. Notebook Portability Audit

All three executed notebooks in `notebooks/` were inspected cell-by-cell without modifying them:

| Notebook | File Size | Cells (Code / MD) | Output Size | Kernel Metadata | Code Portability | Output Findings |
| :--- | ---: | :---: | ---: | :--- | :--- | :--- |
| `notebooks/03_exploratory_analysis.ipynb` | `70,962 B` | `25` (`14` / `11`) | `6,992 B` | `python3` (`3.11`) | **Portable** (`Path.cwd()` root check; `0` hardcoded paths; `0` `os.chdir`; `0` `!pip`) | Cell 1 output prints local Windows workspace path; `0` base64 PNG bloat; `0` errors |
| `notebooks/04_statistical_analysis.ipynb` | `39,392 B` | `16` (`8` / `8`) | `4,364 B` | `python3` (`3.11`) | **Portable** (`Path.cwd()` root check; `0` hardcoded paths; `0` `os.chdir`; `0` `!pip`) | **Clean** (`0` local paths; `0` base64 PNG bloat; `0` errors) |
| `notebooks/05_model_training.ipynb` | `51,145 B` | `16` (`10` / `6`) | `6,255 B` | `python3` (`3.11`) | **Portable** (`Path.cwd()` root check; `0` hardcoded paths; `0` `os.chdir`; `0` `!pip`) | Cell 15 output prints 3 local Windows workspace paths; `0` base64 PNG bloat; `0` errors |

*(Note: No base64 PNG images are embedded in any notebook because figures are exported directly to `visualizations/`, keeping all three notebooks exceptionally compact at `161 KB` combined.)*

### Safe Cleanup Recommendation (For a Later Pre-Commit Stage)
- **Do not strip all notebook outputs**, because preserved tabular stdout outputs make GitHub notebook previews immediately informative for reviewers.
- Instead, update only `03_exploratory_analysis.ipynb` Cell 1 and `05_model_training.ipynb` Cell 15 to print relative paths (e.g., `VIZ_DIR.relative_to(PROJECT_ROOT)` and `model_path.relative_to(PROJECT_ROOT)`), or sanitize only those 4 stdout lines so outputs remain reproducible and machine-neutral.

---

## 6. Reproducibility and Setup Audit

Cross-checked `README.md`, `requirements.txt`, `.streamlit/config.toml`, `src/*.py`, `app.py`, and `scripts/create_presentation.py`:

| Check | Status | Verified Finding |
| :--- | :---: | :--- |
| **Python Version Consistency** | **PASS** | `README.md`, `requirements.txt`, and notebooks consistently specify Python **3.11 / 3.12** (verified on `3.11.8`), with `scikit-learn>=1.7.0,<1.8.0` pinned to preserve direct `models/bike_model.joblib` (`1.7.2`) deserialization compatibility. |
| **Portable Data & Model Paths** | **PASS** | `app.py`, all 6 modules in `src/`, and `scripts/create_presentation.py` resolve paths via `Path(__file__).resolve()` — zero hardcoded machine paths in any Python file. |
| **Fresh-Clone Dashboard Launch** | **PASS** | Following `README.md` (`pip install -r requirements.txt` → `streamlit run app.py`) has all required data (`data/processed/*.csv`), model artifacts (`models/*`), theme (`.streamlit/config.toml`), and dependencies (`streamlit>=1.50.0` supporting `width="stretch"`). |
| **Validation & Retraining Commands** | **PASS** | `python -m src.validate_data`, `python -m src.prediction`, `python -m src.test_demand_analytics`, `python -m src.preprocessing`, `python -m src.train_model`, and `python -m src.train_model --output-dir tmp/repro_check` match actual module entrypoints and CLI flags accurately. |
| **Windows PowerShell Instructions** | **PASS (Minor Note)** | `.venv\Scripts\Activate.ps1` is accurate for PowerShell; optionally add a one-line note that restricted PowerShell hosts may require `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` or calling `.venv\Scripts\python.exe` directly. |
| **Presentation Generation Setup** | **ACTION NEEDED** | `scripts/create_presentation.py` imports `python-pptx` and `Pillow`, but **`requirements.txt` does not list `python-pptx`** (even as an optional dependency), and **`README.md` Section 15 (`How to Run`) does not include the `python scripts/create_presentation.py` command**. A fresh clone running that script would raise `ModuleNotFoundError: No module named 'pptx'`. |
| **Clone URL Placeholder** | **EXPECTED** | `README.md` line 232 uses `git clone <repository-url>` — expected pre-publication placeholder to update once the GitHub repository URL is created. |

---

## 7. Documentation and Code Consistency Audit

### 7.1 Verified Consistent Across Markdown Reports & `README.md`
- **UCI Dataset & DOI:** Official citation and DOI `10.24432/C5W894` verified in `README.md`, `CycleSense_Final_Project_Report.md`, `CycleSense_Project_Presentation.pptx`, and `CycleSense_Presentation_Notes.md`.
- **License Distinction:** UCI dataset **CC BY 4.0** license is explicitly distinguished from CycleSense's separate (currently unassigned) source code license across `README.md`, `CycleSense_Final_Project_Report.md`, and the presentation.
- **Production Metrics & Fold 3:** `README.md`, `CycleSense_Final_Project_Report.md`, and `reports/model_training_report.md` consistently report production `Gradient Boosting (OHE)` holdout (`MAE 47.58`, `RMSE 70.87`, `R² 0.8940` vs. Baseline `MAE 94.78`, `RMSE 138.53`, `R² 0.5950`), separate 5-fold TS-CV (`74.11 ± 11.73`, `R² 0.768`), and accurate Fold 3 interpretation (`63.15` Baseline vs. `77.44` GBR).
- **Stateless vs. Rolling Lag Distinction:** All updated documentation clearly separates stateless `models/bike_model.joblib` from research-only `models/experimental/` rolling lag models (`RMSE 45.07`, `R² 0.9571`) and discloses that Sep–Dec 2012 is no longer an untouched blind test set.
- **Scope Guardrails & Recommendations:** No Markdown document claims station-level predictions, live weather integration, real-time telemetry, or deployed operational results; business recommendations are framed as proposed actions based on historical 2011–2012 findings.

### 7.2 Remaining Discrepancies Found in Code & Slide Shorthand (Actionable)

| File & Line | Observed Text | Issue & Recommendation |
| :--- | :--- | :--- |
| **`app.py:1517`** *(Model Performance page)* | `"won all 5 expanding-window CV folds"` | **High-priority technical discrepancy:** Contradicts the corrected Fold 3 interpretation (`63.15` Baseline vs. `77.44` GBR) in `README.md`, `model_training_report.md`, and `CycleSense_Final_Project_Report.md`. **Recommend updating** to `"achieved the lowest mean 5-fold CV RMSE, outperforming Random Forest and Linear Regression in all 5 folds and the baseline in 4 of 5 folds"` before publication. |
| **`scripts/create_presentation.py:846, 864`** *(Slide 7)* | `"Live KPIs, trends..."` and `"Live weather & ±3/±6 °C sensitivity bars"` | **Low-priority terminology polish:** Used as shorthand for interactive Streamlit UI updates (and accompanied by the 2011–2012 historical scope notice), but `"Live weather"` could be misread as a live weather API. **Optional polish** if the deck is regenerated: change to `"Dynamic KPIs..."` and `"Model-based weather & ±3/±6 °C sensitivity bars"`. |

---

## 8. File-Size and GitHub Practicality Assessment

### 8.1 Largest Trackable Files (Top 10)

| Rank | File Path | Size (Bytes) | Size (MB) | GitHub Status |
| :---: | :--- | ---: | ---: | :---: |
| 1 | `data/processed/bikes_hourly_clean.csv` | 3,341,518 | 3.19 MB | Well under limits |
| 2 | `reports/CycleSense_Project_Presentation.pptx` | 3,147,459 | 3.00 MB | Well under limits |
| 3 | `models/experimental/exp_best_stateless_gbr.joblib` | 1,613,958 | 1.54 MB | Well under limits |
| 4 | `models/experimental/exp_best_lag24h_gbr.joblib` | 1,516,310 | 1.45 MB | Well under limits |
| 5 | `models/experimental/exp_best_lag1h_gbr.joblib` | 1,421,606 | 1.36 MB | Well under limits |
| 6 | `data/raw/hour.csv` | 1,156,736 | 1.10 MB | Well under limits |
| 7 | `models/bike_model.joblib` | 1,114,197 | 1.06 MB | Well under limits |
| 8 | `visualizations/humidity_windspeed_demand.png` | 1,050,026 | 1.00 MB | Well under limits |
| 9 | `visualizations/dashboard_screenshots/06_model_performance.png` | 839,807 | 0.80 MB | Well under limits |
| 10 | `visualizations/temperature_demand.png` | 799,759 | 0.76 MB | Well under limits |

### 8.2 GitHub Limits & Git LFS Verdict
- **Total Trackable Repository Size:** **`23.35 MB`** (`24.49M` bytes; ~`23.37 MB` including this audit report).
- **Files exceeding GitHub's `50 MB` soft warning:** **`0`** (largest file is `3.19 MB`, **< 6.4%** of the 50 MB threshold).
- **Files exceeding GitHub's `100 MB` hard limit:** **`0`** (largest file is **< 3.2%** of the 100 MB block limit).
- **Option A Practicality Without Git LFS:** **Fully practical and recommended without Git LFS.** Tracking the `23.35 MB` snapshot directly in standard Git provides fast clones, zero LFS bandwidth quota surprises for reviewers, and reliable out-of-the-box execution of `streamlit run app.py`. *(Note: Avoid repeatedly committing regenerated multi-megabyte `.joblib` or `.pptx` binaries in future commits to keep Git history lean.)*

---

## 9. Code Licensing Options and Decision Required

### 9.1 Critical Legal Distinction (Dataset vs. Original Code)
- The **UCI Bike Sharing Dataset** (`data/raw/` and derived cleaned datasets in `data/processed/`) is licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)** (`https://doi.org/10.24432/C5W894`).
- **CC BY 4.0 applies only to the dataset — it does NOT automatically license your original Python source code, Streamlit dashboard, notebooks, or documentation**, and Creative Commons itself advises against using CC licenses for software.
- **Unresolved Decision:** Because no `LICENSE` file currently exists in `C:\bike sharing\CycleSense`, the repository author must choose a code license before publication.

### 9.2 Comparison of Code Licensing Options

| Option | Legal Permissions & Protections | Practical Portfolio Impact |
| :--- | :--- | :--- |
| **MIT License** | Short, permissive open-source license allowing anyone to use, copy, modify, merge, publish, and distribute your code with attribution and an "AS IS" warranty disclaimer. | Most widely recognized and friction-free license for Python data science portfolios; encourages employers and peers to inspect and run the code freely. |
| **Apache License 2.0** | Permissive open-source license similar to MIT, plus an **explicit patent grant**, explicit rules for stating significant changes, and preservation of `NOTICE` attribution files. | Preferred in enterprise / larger engineering projects where explicit patent protection and formal attribution notices matter; slightly longer boilerplate than MIT. |
| **No License (All Rights Reserved by Default)** | Under default copyright law, GitHub's Terms of Service allow others to view and fork a public repo, **but nobody may legally copy, modify, redistribute, or reuse your code** without written permission. | Protects maximum copyright exclusivity, but discourages open-source reuse and can appear like an accidental oversight on a public portfolio repository unless explicitly stated. |

### 9.3 Licensing Recommendation (Decision Remains With Author)
- **Recommended for a public data science portfolio:** **MIT License** (simple, standard, low-friction, and cleanly paired with an explicit `README.md` / `LICENSE` note stating that the MIT License covers the original CycleSense code and documentation while `data/raw/` and `data/processed/` remain governed by the UCI dataset's **CC BY 4.0** license).
- **Alternative if enterprise patent clarity is desired:** **Apache License 2.0** (with UCI attribution also recorded in a `NOTICE` file).
- *No license file has been created in this audit stage.*

---

## 10. Prioritized Pre-Publication Action Checklist

Distinguishing **Mandatory Decisions**, **High-Priority Fixes**, and **Recommended Hygiene Polish** to complete *before* running `git init` and pushing to GitHub:

### Priority 1 — Required Decision (Before Public Push)
- [ ] **Decide on Code License:** Choose MIT License, Apache License 2.0, or deliberate All Rights Reserved. If choosing MIT or Apache 2.0, add a root `LICENSE` file and update the "no separate software license file has been assigned yet" sentences in `README.md` (Section 19) and `reports/CycleSense_Final_Project_Report.md` (Section 19).

### Priority 2 — High-Priority Technical Consistency & Reproducibility Fixes
- [ ] **Fix Stale Fold 3 Text in `app.py` (line `1517`):** Replace `"won all 5 expanding-window CV folds"` on the Model Performance page with the accurate 4-of-5-folds / Fold 3 wording so the live dashboard matches `README.md` and the reports, then re-run `python -m src.test_demand_analytics`.
- [ ] **Document Presentation Dependencies & Command:** Add `python-pptx>=1.0.0,<2.0.0` and `Pillow>=10.0.0,<12.0.0` as an optional presentation-generation section in `requirements.txt` (or active dependencies if preferred), and add `python scripts/create_presentation.py` to `README.md` Section 15 (`How to Run`).

### Priority 3 — Recommended Repository Hygiene Polish (Before `git init`)
- [ ] **Harden `.gitignore`:** Add `~$*.pptx`, `~$*.docx`, `~$*.xlsx`, `.streamlit/cache/`, `*.pem`, and `*.key`, and refresh the header comment block to list `models/experimental/`, `scripts/`, and `visualizations/dashboard_screenshots/`.
- [ ] **Sanitize Local Workspace Paths in 2 Notebook Outputs (Optional):** Replace the 4 local `c:\bike sharing\CycleSense\...` printed paths in `notebooks/03_exploratory_analysis.ipynb` (Cell 1 output) and `notebooks/05_model_training.ipynb` (Cell 15 output) with relative paths while preserving executed result tables.
- [ ] **Optional Slide 7 Wording Alignment:** If regenerating the `.pptx` later, optionally refine `"Live KPIs"` / `"Live weather & ±3/±6 °C sensitivity bars"` in `scripts/create_presentation.py` (lines `846`, `864`) to `"Dynamic KPIs"` / `"Model-based weather & ±3/±6 °C sensitivity bars"`.

### Priority 4 — At GitHub Publication Time (Later Stage)
- [ ] **Initialize Git & Verify `git status`:** Run `git init`, verify `src/__pycache__/` and any temp files are ignored, verify all Option A files are staged cleanly, make the initial commit, create the GitHub remote, and replace `<repository-url>` in `README.md` Section 14 with the live repository URL.
