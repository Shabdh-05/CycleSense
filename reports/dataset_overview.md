# CycleSense — Dataset Overview & Quality Audit

## 1. Dataset Source and Citation

- **Dataset Name:** Bike Sharing Dataset (Capital Bikeshare System, Washington, D.C., USA — 2011–2012)
- **Repository:** UCI Machine Learning Repository (Dataset ID: 275)
- **Source URL:** https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
- **Original Data Sources:**
  - Rental logs: Capital Bikeshare System (`http://capitalbikeshare.com/system-data`)
  - Weather data: Freemeteo (`http://www.freemeteo.com`)
  - Official holiday schedule: D.C. Department of Human Resources (`http://dchr.dc.gov/page/holiday-schedule`)
- **Required Citation:**
  > Fanaee-T, Hadi, and Gama, Joao (2013). *Event labeling combining ensemble detectors and background knowledge*. Progress in Artificial Intelligence, pp. 1–15, Springer Berlin Heidelberg. DOI: `10.1007/s13748-013-0040-3`.

```bibtex
@article{fanaee2013event,
  author    = {Fanaee-T, Hadi and Gama, Joao},
  title     = {Event labeling combining ensemble detectors and background knowledge},
  journal   = {Progress in Artificial Intelligence},
  year      = {2013},
  pages     = {1--15},
  publisher = {Springer Berlin Heidelberg},
  issn      = {2192-6352},
  doi       = {10.1007/s13748-013-0040-3},
  url       = {http://dx.doi.org/10.1007/s13748-013-0040-3}
}
```

---

## 2. Dataset Dimensions & Schema Summary

Both raw CSV files are stored unmodified in `data/raw/`.

| Metric | `data/raw/hour.csv` | `data/raw/day.csv` |
| :--- | :---: | :---: |
| **Rows (Records)** | 17,379 | 731 |
| **Columns (Fields)** | 17 | 16 |
| **Date Range (`dteday`)** | `2011-01-01` to `2012-12-31` | `2011-01-01` to `2012-12-31` |
| **Unique Dates** | 731 (365 in 2011 + 366 in leap year 2012) | 731 (365 in 2011 + 366 in leap year 2012) |
| **Missing Values (`NaN`/Null)** | 0 | 0 |
| **Duplicate Rows (Full & Excl. `instant`)** | 0 | 0 |
| **File Size** | 1,156,736 bytes (~1.10 MB) | 57,569 bytes (~56.2 KB) |

### Column Data Types (as loaded by Pandas)

- **`object` (1 column):** `dteday`
- **`int64` (12 columns in `hour.csv`; 11 in `day.csv`):** `instant`, `season`, `yr`, `mnth`, `hr` *(hourly only)*, `holiday`, `weekday`, `workingday`, `weathersit`, `casual`, `registered`, `cnt`
- **`float64` (4 columns):** `temp`, `atemp`, `hum`, `windspeed`

---

## 3. Column Descriptions

Both `hour.csv` and `day.csv` share the same schema, except `hr` is present only in `hour.csv`.

| Column | Type | Valid Values / Range | Description |
| :--- | :--- | :--- | :--- |
| `instant` | `int64` | `1–17379` (hour), `1–731` (day) | Sequential record index identifier. |
| `dteday` | `object` | `2011-01-01` to `2012-12-31` | Calendar date in ISO format (`YYYY-MM-DD`). |
| `season` | `int64` | `1, 2, 3, 4` | Meteorological/astronomical season: **1 = Winter**, **2 = Spring**, **3 = Summer**, **4 = Fall** *(see Section 5 note regarding UCI Readme typo)*. |
| `yr` | `int64` | `0, 1` | Year indicator: **0 = 2011**, **1 = 2012**. |
| `mnth` | `int64` | `1–12` | Calendar month of the year (`1` = January through `12` = December). |
| `hr` | `int64` | `0–23` *(hour.csv only)* | Hour of the day (`0` = 00:00–00:59 through `23` = 23:00–23:59). |
| `holiday` | `int64` | `0, 1` | Official Washington, D.C. holiday flag: `1` = holiday, `0` = non-holiday. |
| `weekday` | `int64` | `0–6` | Day of the week: **0 = Sunday**, 1 = Monday, 2 = Tuesday, 3 = Wednesday, 4 = Thursday, 5 = Friday, **6 = Saturday**. |
| `workingday` | `int64` | `0, 1` | Working day indicator: `1` if the day is Monday–Friday and **not** a holiday; `0` if weekend or holiday. |
| `weathersit` | `int64` | `1–4` (hour), `1–3` (day) | Categorical weather condition code:<br>• **1:** Clear, Few clouds, Partly cloudy<br>• **2:** Mist + Cloudy, Mist + Broken clouds, Mist + Few clouds, Mist<br>• **3:** Light Snow, Light Rain + Thunderstorm + Scattered clouds, Light Rain + Scattered clouds<br>• **4:** Heavy Rain + Ice Pellets + Thunderstorm + Mist, Snow + Fog *(3 records in `hour.csv`; 0 in `day.csv`)*. |
| `temp` | `float64` | `[0.02, 1.00]` (hour)<br>`[0.0591, 0.8617]` (day) | Normalized ambient temperature in Celsius via min-max scaling $(t - t_{\min}) / (t_{\max} - t_{\min})$ with $t_{\min} = -8\text{ °C}$, $t_{\max} = +39\text{ °C}$ (official UCI catalog specification; inverse: `temperature_c = temp * 47 - 8`). *(Note: the bundled `Readme.txt` briefly states `divided to 41`, a known archive documentation typo.)* |
| `atemp` | `float64` | `[0.00, 1.00]` (hour)<br>`[0.0791, 0.8409]` (day) | Normalized "feels-like" (apparent) temperature in Celsius via min-max scaling with $t_{\min} = -16\text{ °C}$, $t_{\max} = +50\text{ °C}$ (official UCI catalog specification; inverse: `feels_like_c = atemp * 66 - 16`). *(Note: the bundled `Readme.txt` briefly states `divided to 50`.)* |
| `hum` | `float64` | `[0.00, 1.00]` (hour)<br>`[0.0000, 0.9725]` (day) | Normalized relative humidity (values divided by 100 max). |
| `windspeed` | `float64` | `[0.00, 0.8507]` (hour)<br>`[0.0224, 0.5075]` (day) | Normalized wind speed (values divided by 67 max). |
| `casual` | `int64` | `0–367` (hour), `2–3410` (day) | Count of rentals by unregistered / walk-up (casual) users. |
| `registered` | `int64` | `0–886` (hour), `20–6946` (day) | Count of rentals by registered members. |
| `cnt` | `int64` | `1–977` (hour), `22–8714` (day) | **Target variable:** Total bike rentals (`cnt = casual + registered`). |

---

## 4. Basic Statistical Summary

### 4.1 Hourly Dataset (`hour.csv`, $N = 17,379$)

| Column | Mean | Std Dev | Min | 25% | 50% (Median) | 75% | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `temp` | 0.4970 | 0.1926 | 0.0200 | 0.3400 | 0.5000 | 0.6600 | 1.0000 |
| `atemp` | 0.4758 | 0.1719 | 0.0000 | 0.3333 | 0.4848 | 0.6212 | 1.0000 |
| `hum` | 0.6272 | 0.1929 | 0.0000 | 0.4800 | 0.6300 | 0.7800 | 1.0000 |
| `windspeed` | 0.1901 | 0.1223 | 0.0000 | 0.1045 | 0.1940 | 0.2537 | 0.8507 |
| `casual` | 35.68 | 49.31 | 0 | 4 | 17 | 48 | 367 |
| `registered` | 153.79 | 151.36 | 0 | 34 | 115 | 220 | 886 |
| `cnt` | 189.46 | 181.39 | 1 | 40 | 142 | 281 | 977 |

### 4.2 Daily Dataset (`day.csv`, $N = 731$)

| Column | Mean | Std Dev | Min | 25% | 50% (Median) | 75% | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `temp` | 0.4954 | 0.1831 | 0.0591 | 0.3371 | 0.4983 | 0.6554 | 0.8617 |
| `atemp` | 0.4744 | 0.1630 | 0.0791 | 0.3378 | 0.4867 | 0.6086 | 0.8409 |
| `hum` | 0.6279 | 0.1424 | 0.0000 | 0.5200 | 0.6267 | 0.7302 | 0.9725 |
| `windspeed` | 0.1905 | 0.0775 | 0.0224 | 0.1350 | 0.1810 | 0.2332 | 0.5075 |
| `casual` | 848.18 | 686.62 | 2 | 315.5 | 713 | 1,096 | 3,410 |
| `registered` | 3,656.17 | 1,560.26 | 20 | 2,497 | 3,662 | 4,776.5 | 6,946 |
| `cnt` | 4,504.35 | 1,937.21 | 22 | 3,152 | 4,548 | 5,956 | 8,714 |

---

## 5. Data Quality Findings

### 5.1 Target Arithmetic & Cross-File Integrity (`cnt = casual + registered`)
- **`hour.csv`:** Verified **0 mismatches** across all 17,379 rows (`cnt == casual + registered` holds for 100% of records).
- **`day.csv`:** Verified **0 mismatches** across all 731 rows (`cnt == casual + registered` holds for 100% of records).
- **Hourly-to-Daily Reconciliation:** Grouping `hour.csv` by `dteday` and summing `casual`, `registered`, and `cnt` matches `day.csv` with **0 mismatches** across all 731 days.

### 5.2 Missing Time Intervals
- **`day.csv`:** Completely continuous — all **731 consecutive calendar days** from `2011-01-01` through `2012-12-31` are present (0 missing days).
- **`hour.csv`:** Contains **165 missing hourly intervals** (0.94%) out of the expected `731 × 24 = 17,544` hourly slots (`17,544 - 17,379 = 165`), affecting **76 unique dates** (655 days have all 24 hours; 76 days have fewer than 24 hours).
  - **Overnight sparsity:** Hours `03:00` (34 missing), `04:00` (34 missing), `02:00` (16 missing), and `05:00` (14 missing) account for **98 of the 165 missing hours (59.4%)**. Because `min(cnt) == 1` in `hour.csv`, hours with zero rentals were omitted during aggregation rather than recorded as `cnt = 0`.
  - **Major multi-hour gaps (extreme weather / service disruptions):**
    - `2012-10-29` (23 hours missing; only hour 0 recorded) and `2012-10-30` (13 hours missing; hours 0–12): **36 consecutive missing hours** during Hurricane Sandy (`day.csv` records `cnt = 22` on `2012-10-29`, the lowest daily demand in the dataset).
    - `2011-01-26` (8 hours missing) and `2011-01-27` (16 hours missing): Winter snowstorm disruption.
    - `2011-01-18` (12 hours missing; hours 0–11): Winter weather disruption.
    - `2011-08-27` (6 hours missing; hours 18–23) and `2011-08-28` (7 hours missing; hours 0–6): **13 consecutive missing hours** during Hurricane Irene.
    - `2011-02-22` (6 hours missing; hours 0–5): Winter weather disruption.

### 5.3 Datetime Construction & Ordering
- Combining `dteday` and `hr` via `pd.to_datetime(dteday, format="%Y-%m-%d") + pd.to_timedelta(hr, unit="h")` succeeds with **zero parsing errors**, **zero duplicate timestamps**, and **strict monotonic chronological ordering** from `2011-01-01 00:00:00` to `2012-12-31 23:00:00`.
- `day.csv` also parses cleanly via `pd.to_datetime(dteday, format="%Y-%m-%d")` with **zero duplicates** and **strict monotonic ordering**.

### 5.4 Categorical Encoding & Calendar Consistency
- All categorical and calendar variables (`season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`) are stored as **`int64` numeric codes**, not human-readable strings or Pandas `category` dtypes.
- **Calendar validation (0 mismatches across all checks):**
  - `yr` exactly matches `calendar_year - 2011` (`0 = 2011`, `1 = 2012`).
  - `mnth` exactly matches calendar month (`1–12`).
  - `weekday` exactly matches `0 = Sunday` through `6 = Saturday`.
  - `workingday` exactly equals `1` when Monday–Friday and `holiday == 0`, and `0` otherwise.

### 5.5 Sensor / Domain Anomalies Detected
- **Zero humidity (`hum == 0.0`):** Observed for all **22 recorded hours on `2011-03-10`** in `hour.csv` (and the corresponding single record in `day.csv`). Relative humidity of 0% is physically unrealistic for Washington, D.C. and indicates a weather feed/sensor failure on that date.
- **Zero windspeed (`windspeed == 0.0`):** Appears in **2,180 rows (12.54%)** of `hour.csv` (and `0` rows in `day.csv`), reflecting either calm winds below anemometer threshold or missing wind readings coded as zero.
- **Rare weather class (`weathersit == 4`):** Only **3 records (0.017%)** in `hour.csv` (`2011-01-26 16:00`, `2012-01-09 18:00`, `2012-01-21 01:00`) and **0 records** in `day.csv`.

---

## 6. Important Observations

1. **Season Label Discrepancy in Official UCI `Readme.txt`:**
   While the bundled UCI `Readme.txt` prints `1:springer, 2:summer, 3:fall, 4:winter`, empirical inspection of the actual dates and mean temperatures confirms the true Northern Hemisphere seasons:
   - `season = 1` (**Winter**): Dec 21 – Mar 20 | Mean normalized `temp` = `0.2977` (`5.99 °C` via UCI min-max formula `temp * 47 - 8`) | Mean daily `cnt` = `2,604.1`
   - `season = 2` (**Spring**): Mar 21 – Jun 20 | Mean normalized `temp` = `0.5444` (`17.59 °C` via `temp * 47 - 8`) | Mean daily `cnt` = `4,992.3`
   - `season = 3` (**Summer**): Jun 21 – Sep 22 | Mean normalized `temp` = `0.7063` (`25.20 °C` via `temp * 47 - 8`) | Mean daily `cnt` = `5,644.3`
   - `season = 4` (**Fall**): Sep 23 – Dec 20 | Mean normalized `temp` = `0.4229` (`11.88 °C` via `temp * 47 - 8`) | Mean daily `cnt` = `4,728.2`
   *(Temperature conversion convention: CycleSense standardizes on the official UCI Machine Learning Repository catalog min-max specification — `temperature_c = temp * 47 - 8` and `feels_like_c = atemp * 66 - 16` — implemented consistently in `src/preprocessing.py`, `reports/preprocessing_report.md`, `reports/eda_report.md`, `models/feature_metadata.json`, and `app.py`. Raw normalized columns remain unmodified.)*
2. **User Segment Composition:** Registered riders drive the vast majority of demand (~81.2% of average hourly rentals: `mean = 153.79` vs. `35.68` casual), suggesting distinct commuting vs. recreational demand patterns worth exploring in EDA.
3. **Right-Skewed Hourly Demand:** Hourly `cnt` has a mean of `189.46`, median of `142.00`, standard deviation of `181.39`, and maximum of `977`, indicating positive skew and wide dispersion across hours of the day.
4. **Target Leakage Guardrail:** Because `cnt = casual + registered` identically, `casual` and `registered` **must never be used as input features** when predicting total hourly demand `cnt`. Likewise, `instant` is purely a row index and should not be used as a predictive feature.

---

## 7. Potential Preprocessing Requirements (For Future Phases)

- **Datetime Indexing:** Construct a proper `datetime` column (`dteday + hr`) in `hour.csv` (and parsed `datetime` in `day.csv`) to support chronological train/validation/test splitting without data leakage.
- **Handling Missing Hourly Intervals:** Decide during preprocessing whether to reindex onto a complete hourly grid (`17,544` timestamps) before engineering lag/rolling time-series features (ensuring lag features align to true elapsed hours rather than shifted row positions, while distinguishing zero-demand overnight hours from severe storm shutdowns).
- **Categorical & Cyclical Feature Engineering:**
  - Map integer codes (`season`, `weathersit`, `weekday`) to interpretable labels for EDA and dashboard displays.
  - Apply appropriate encoding for ML models (one-hot encoding for nominal categories such as `season` and `weathersit`; cyclical sine/cosine encodings for `hr`, `mnth`, and `weekday` where appropriate).
  - Handle ultra-rare `weathersit == 4` (3 hourly rows) safely (e.g., grouping with `weathersit == 3` or using unknown-safe encoders).
- **Anomaly Treatment:** Evaluate imputation or flagging for `hum == 0.0` on `2011-03-10` (22 hourly rows) and inspect `windspeed == 0.0` (2,180 hourly rows) before finalizing feature pipelines.
- **Feature Scaling & Multicollinearity:** Weather variables are already normalized to `[0, 1]`, though `temp` and `atemp` measure closely related thermal quantities; check collinearity during EDA and consider model-appropriate feature selection or regularization.
- **Preservation Policy:** Keep `data/raw/hour.csv` and `data/raw/day.csv` strictly read-only; write all cleaned and engineered datasets to `data/processed/`.
