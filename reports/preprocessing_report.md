# CycleSense — Data Cleaning & Preprocessing Report

## 1. Overview

This report documents the non-destructive cleaning, enrichment, and validation pipeline implemented in `src/preprocessing.py` and verified by `src/validate_data.py`. All preprocessing strictly preserves the original UCI Bike Sharing raw files (`data/raw/hour.csv` and `data/raw/day.csv`), retains every original record and column (including `casual` and `registered`), and introduces zero synthetic observations.

---

## 2. Before-and-After Dataset Dimensions

| Dataset | Raw Input | Raw Shape | Cleaned Output | Cleaned Shape | Columns Added |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **Hourly** | `data/raw/hour.csv` | `17,379 × 17` | `data/processed/bikes_hourly_clean.csv` | `17,379 × 30` | `+13` |
| **Daily** | `data/raw/day.csv` | `731 × 16` | `data/processed/bikes_daily_clean.csv` | `731 × 27` | `+11` |

- **Rows removed:** `0` (hourly), `0` (daily)
- **Synthetic rows added:** `0` (hourly), `0` (daily)
- **Original columns dropped or overwritten:** `0`

---

## 3. Cleaning Operations Performed

Executed modularly via `src/preprocessing.py`:

1. **Schema Verification & Loading (`load_hourly_data`, `load_daily_data`):** Verified presence of all 17 expected hourly columns and 16 expected daily columns without altering raw files.
2. **Datetime Parsing & Chronological Sorting (`parse_dates_and_timestamps`):**
   - Parsed `dteday` strictly using `%Y-%m-%d` ISO format into `datetime64[ns]`.
   - Constructed `timestamp = dteday + pd.to_timedelta(hr, unit="h")` for hourly records.
   - Sorted hourly records chronologically by `timestamp` and daily records by `dteday`, resetting indices cleanly.
3. **Integrity & Calendar Checks (`check_missing_and_duplicates`, `check_duplicate_timestamps`, `validate_rental_totals`, `validate_calendar_and_codes`):**
   - Confirmed `0` missing (`NaN`) values and `0` duplicate rows (both full-row and excluding `instant`) across both datasets.
   - Confirmed `0` duplicate timestamps in `bikes_hourly_clean.csv` and `0` duplicate dates in `bikes_daily_clean.csv`.
   - Confirmed `cnt == casual + registered` holds for 100% of records (`0` mismatches in 17,379 hourly and 731 daily rows).
   - Confirmed `0` mismatches across calendar consistency checks (`yr`, `mnth`, `weekday`, `workingday`) and valid categorical code domains (`season`, `yr`, `holiday`, `workingday`, `weathersit`, `hr`).
4. **Categorical Decoding (`decode_categorical_variables`):** Mapped integer-coded categorical fields to human-readable label columns while preserving all original numeric codes.
5. **Weather Denormalization (`add_converted_weather_columns`):** Derived interpretable meteorological columns alongside the original normalized features.
6. **Non-Destructive Anomaly Flagging (`add_data_quality_flags`):** Added explicit boolean flags for every audited anomaly and hourly gap boundary.

---

## 4. New Columns Created

### 4.1 Datetime Column *(Hourly only)*

| Column | Type | Description |
| :--- | :--- | :--- |
| `timestamp` | `datetime` | Full hourly timestamp combining `dteday` and `hr` (`2011-01-01 00:00:00` to `2012-12-31 23:00:00`). |

### 4.2 Decoded Categorical Columns *(Hourly & Daily)*

| New Column | Source Column | Mapping |
| :--- | :--- | :--- |
| `season_label` | `season` | `1` → `Winter`, `2` → `Spring`, `3` → `Summer`, `4` → `Fall` |
| `year_label` | `yr` | `0` → `2011`, `1` → `2012` |
| `weekday_name` | `weekday` | `0` → `Sunday`, `1` → `Monday`, `2` → `Tuesday`, `3` → `Wednesday`, `4` → `Thursday`, `5` → `Friday`, `6` → `Saturday` |
| `weather_label` | `weathersit` | `1` → `Clear / Few Clouds`, `2` → `Mist / Cloudy`, `3` → `Light Rain / Snow`, `4` → `Heavy Rain / Ice Pellets / Snow and Fog` |

### 4.3 Converted Weather Columns *(Hourly & Daily)*

| New Column | Formula | Hourly Range (`min` .. `max`, `mean`) | Daily Range (`min` .. `max`, `mean`) |
| :--- | :--- | :--- | :--- |
| `temperature_c` | `temp * 47 - 8` | `-7.06 °C` .. `39.00 °C` (`15.36 °C`) | `-5.22 °C` .. `32.50 °C` (`15.28 °C`) |
| `feels_like_c` | `atemp * 66 - 16` | `-16.00 °C` .. `50.00 °C` (`15.40 °C`) | `-10.78 °C` .. `39.50 °C` (`15.31 °C`) |
| `humidity_percent` | `hum * 100` | `0.00%` .. `100.00%` (`62.72%`) | `0.00%` .. `97.25%` (`62.79%`) |
| `windspeed_original_units` | `windspeed * 67` | `0.00` .. `57.00` (`12.74`) | `1.50` .. `34.00` (`12.76`) |

#### Transformation Assumptions & Documentation Note
- **Temperature & Apparent Temperature:** The UCI Bike Sharing web documentation defines `temp` as normalized via $(t - t_{\min}) / (t_{\max} - t_{\min})$ with $t_{\min} = -8\text{ °C}$, $t_{\max} = +39\text{ °C}$ (span = `47`), and `atemp` with $t_{\min} = -16\text{ °C}$, $t_{\max} = +50\text{ °C}$ (span = `66`). Applying the inverse linear formulas produces realistic Washington, D.C. winter freezing lows (`-7.06 °C`) and summer highs (`39.00 °C`). Note that the bundled UCI `Readme.txt` briefly states `divided to 41` and `divided to 50` (a known documentation inconsistency in the archive), whereas the min-max bounds from the UCI catalog page produce physically consistent temperatures. Because original `temp` and `atemp` are preserved, downstream models remain unaffected by linear scaling choice.
- **Humidity & Windspeed:** `hum` is scaled by `100` to obtain relative humidity percentage (`0–100%`), and `windspeed` is scaled by `67` to restore its original Freemeteo units (typically km/h; exact unit metadata is not explicitly labeled in the UCI archive, so the column is named `windspeed_original_units` to avoid unverified unit claims).

### 4.4 Data-Quality Flag Columns

| Column | Applies To | Rule | True Count |
| :--- | :--- | :--- | :---: |
| `flag_zero_humidity` | Hourly & Daily | `hum == 0.0` | `22` (hourly), `1` (daily) |
| `flag_zero_windspeed` | Hourly & Daily | `windspeed == 0.0` | `2,180` (hourly), `0` (daily) |
| `flag_rare_weather` | Hourly & Daily | `weathersit == 4` | `3` (hourly), `0` (daily) |
| `flag_preceded_by_gap` | Hourly only | `timestamp.diff() > 1 hour` | `75` (hourly) |

---

## 5. Anomalies Identified & Handling Decisions

| Audited Anomaly | Observed Scope | Handling Policy Applied | Rationale |
| :--- | :--- | :--- | :--- |
| **Missing hourly intervals** | `165` missing slots across `76` dates (`75` contiguous gap boundaries) in `hour.csv`; `0` missing days in `day.csv` | **Preserved without filling;** marked gap-entry rows with `flag_preceded_by_gap` | Inserting synthetic `cnt = 0` rows would conflate zero-demand overnight hours with extreme weather shutdowns (e.g., Hurricane Sandy) and fabricate unobserved weather readings. |
| **Zero humidity (`hum = 0.0`)** | `22` hourly records and `1` daily record (all on `2011-03-10`) | **Preserved;** flagged via `flag_zero_humidity` | Avoids silent data deletion while allowing EDA and feature engineering stages to inspect, exclude, or impute `2011-03-10` explicitly. |
| **Zero windspeed (`windspeed = 0.0`)** | `2,180` hourly records (`12.54%`); `0` daily records | **Preserved;** flagged via `flag_zero_windspeed` | Without external anemometer metadata, zero readings cannot be proven to be missing values rather than calm-wind conditions below sensor threshold. |
| **Rare weather category (`weathersit = 4`)** | `3` hourly records (`0.017%`); `0` daily records | **Preserved;** flagged via `flag_rare_weather` | Retains true extreme-weather observations (`Heavy Rain / Ice Pellets / Snow and Fog`) so modeling pipelines can handle rare categories explicitly (e.g., unknown-safe encoding or controlled grouping). |

---

## 6. Validation Results (`src/validate_data.py`)

Executed against `data/raw/` and `data/processed/` after running `src/preprocessing.py`:

| # | Validation Check | Status | Actual Result |
| :---: | :--- | :---: | :--- |
| 1 | Row counts preserved | **PASS** | Hourly = `17,379` rows, Daily = `731` rows (100% preserved) |
| 2 | Original columns retained unmodified | **PASS** | All `17` hourly and `16` daily original columns retained with exact values |
| 3 | No records removed or synthesized | **PASS** | Exact 1-to-1 key match (`(dteday, hr)` / `dteday`) between raw and cleaned files |
| 4 | Target identity (`cnt = casual + registered`) | **PASS** | `0` mismatches across `17,379` hourly and `731` daily records |
| 5 | Hourly timestamps unique & chronological | **PASS** | Unique, non-null, strictly increasing (`2011-01-01 00:00:00` to `2012-12-31 23:00:00`) |
| 6 | Weather transformations accuracy | **PASS** | All 4 formulas verified within `1e-9` tolerance in both datasets |
| 7 | Categorical & calendar label mappings | **PASS** | `season_label`, `year_label`, `weekday_name`, `weather_label` 100% accurate with `0` nulls |
| 8 | Anomaly preservation & quality flags | **PASS** | `zero_hum=22h/1d`, `zero_wind=2180h/0d`, `rare_weather4=3h/0d`, `gap_boundaries=75h` |
| 9 | Missing hourly intervals reported, not filled | **PASS** | `165` missing hourly intervals across `76` dates explicitly preserved (`0` rows with `cnt == 0`) |

**Overall Validation Outcome:** **9/9 checks passed (exit code `0`)**.

---

## 7. Remaining Data-Quality Limitations for Downstream Phases

1. **Irregular Hourly Time Grid for Lag/Rolling Features:** Because the `165` missing hourly timestamps remain unfilled, naive row-shift lags (`df["cnt"].shift(k)`) would jump across gaps at the `75` flagged gap boundaries (`flag_preceded_by_gap == True`). Future time-series feature engineering must align lags by calendar timestamp rather than row index.
2. **Weather Feed Anomaly on `2011-03-10`:** All `22` hourly observations on `2011-03-10` retain `humidity_percent = 0.0`; modeling experiments should test whether imputing or flagging this day affects model error.
3. **Windspeed Zero-Inflation:** `12.54%` of hourly rows have `windspeed = 0.0`, which should be examined during EDA to assess whether windspeed has meaningful predictive power or exhibits sensor floor clustering.
4. **Extreme Class Sparsity for `weathersit = 4`:** With only `3` hourly observations across two years, train/test splits will almost certainly encounter `weathersit = 4` in only one split; encoders must be configured accordingly.
5. **Target Leakage Prevention:** `casual`, `registered`, and `instant` are intentionally retained in the cleaned datasets for EDA and auditing, but **must be excluded** from feature matrices when training total demand (`cnt`) forecasting models.
