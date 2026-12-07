# CycleSense — Exploratory Data Analysis (EDA) Report

## 1. Introduction

This report presents a comprehensive Exploratory Data Analysis (EDA) of the cleaned UCI Bike Sharing Dataset (Capital Bikeshare System, Washington, D.C., 2011–2012) for the **CycleSense** demand analysis and forecasting system. The analysis examines aggregate demand dynamics, temporal cycles, meteorological relationships, user-segment behavior (registered vs. casual), and data-quality limitations to inform both operational decision-making and downstream machine learning feature engineering.

All figures and statistics were produced directly by executing `notebooks/03_exploratory_analysis.ipynb` against the read-only cleaned datasets.

---

## 2. Dataset Overview

| Dataset | Path | Dimensions | Date Range | Missing Values (`NaN`) | Missing Time Intervals |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **Hourly** | `data/processed/bikes_hourly_clean.csv` | `17,379 × 30` | `2011-01-01 00:00` – `2012-12-31 23:00` | `0` | `165` hourly slots across `76` dates (preserved, not filled) |
| **Daily** | `data/processed/bikes_daily_clean.csv` | `731 × 27` | `2011-01-01` – `2012-12-31` | `0` | `0` days (365 in 2011 + 366 in leap year 2012) |

- Target identity `cnt = casual + registered` holds across 100% of records in both files.
- All documented anomalies (`22` hourly zero-humidity rows on `2011-03-10`, `2,180` hourly zero-windspeed rows, `3` hourly `weathersit = 4` rows, and `75` hourly gap boundaries) remain preserved and flagged rather than silently altered.

---

## 3. Overall Demand Analysis

Across the two-year period, Capital Bikeshare recorded **3,292,679** total rentals.

| Metric | Hourly (`n = 17,379` hrs) | Daily (`n = 731` days) |
| :--- | ---: | ---: |
| **Total Rentals (`cnt`)** | 3,292,679 | 3,292,679 |
| **Mean Rentals** | 189.46 | 4,504.35 |
| **Median Rentals** | 142.00 | 4,548.00 |
| **Std. Deviation** | 181.39 | 1,937.21 |
| **Minimum** | 1 *(158 hours)* | 22 *(2012-10-29, Hurricane Sandy)* |
| **Maximum** | 977 *(2012-09-12 18:00)* | 8,714 *(2012-09-15, Saturday)* |
| **Registered Share** | 2,672,662 (**81.17%**) | 2,672,662 (**81.17%**) |
| **Casual Share** | 620,017 (**18.83%**) | 620,017 (**18.83%**) |

### Year-over-Year Expansion (2011 vs. 2012)

| Year | Observed Hours | Days | Total Rentals | Mean Hourly | Median Hourly | Mean Daily | Median Daily | Registered Total | Casual Total |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2011** | 8,645 | 365 | 1,243,103 | 143.79 | 109.0 | 3,405.76 | 3,740.0 | 995,851 | 247,252 |
| **2012** | 8,734 | 366 | 2,049,576 | 234.67 | 191.0 | 5,599.93 | 5,927.0 | 1,676,811 | 372,765 |
| **YoY Change** | `+1.03%` | `+1 day` | **+64.88%** | **+63.20%** | **+75.23%** | **+64.43%** | **+58.48%** | **+68.38%** | **+50.76%** |

- **Key observation:** Total volume increased by **+806,473 rentals (+64.88%)** from 2011 to 2012. Registered rentals grew faster (**+68.38%**) than casual rentals (**+50.76%**), increasing the registered share slightly from `80.11%` in 2011 to `81.81%` in 2012.
- **Distribution shape:** Hourly demand is strongly right-skewed (`mean = 189.46` vs. `median = 142.00`), driven by sharp rush-hour spikes up to `977` rentals/hour, whereas daily totals are nearly symmetric (`mean = 4,504.35` vs. `median = 4,548.00`).

---

## 4. Time-Based Demand Patterns

### 4.1 Hourly Demand (00:00–23:00) & Day-Type Contrast

- **Overall peak hours:** **17:00** (`461.45` mean, `475.0` median), **18:00** (`425.51` mean), and **08:00** (`359.01` mean).
- **Overall lowest hours:** **04:00** (`6.35` mean, `6.0` median) and **03:00** (`11.73` mean, `6.0` median).
- **Working days (`workingday = 1`, `n = 11,865` hrs):** Sharp **bimodal commuter curve** peaking at **08:00** (`477.01` avg/hr) and **17:00–18:00** (`525.29` and `492.23` avg/hr), separated by a midday dip to `135.37` at `10:00`. Late-night demand drops to `4.94–5.43`/hr at `03:00–04:00`.
- **Non-working days (`workingday = 0`, `n = 5,514` hrs):** Smooth **unimodal leisure curve** rising gradually after `09:00` to a sustained midday plateau from **11:00–17:00** (`315.32–372.73` avg/hr), peaking at **13:00** (`372.73`), plus notably higher late-night usage at `00:00–02:00` (`53.17–90.80` vs. `8.68–36.79` on working days).

### 4.2 Monthly Demand Patterns

| Month | Observed Hours | Total Rentals | Mean Hourly | Median Hourly | Mean Daily | Median Daily |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Jan (1)** | 1,429 | 134,933 | 94.42 | 66.0 | 2,176.34 | 1,939.0 |
| **Feb (2)** | 1,341 | 151,352 | 112.87 | 82.0 | 2,655.30 | 2,402.0 |
| **Mar (3)** | 1,473 | 228,920 | 155.41 | 104.0 | 3,692.26 | 3,216.5 |
| **Apr (4)** | 1,437 | 269,094 | 187.26 | 136.0 | 4,484.90 | 4,293.5 |
| **May (5)** | 1,488 | 331,686 | 222.91 | 188.5 | 5,349.77 | 4,890.5 |
| **Jun (6)** | 1,440 | 346,342 | 240.52 | 203.0 | **5,772.37** | 5,308.5 |
| **Jul (7)** | 1,488 | 344,948 | 231.82 | 202.0 | 5,563.68 | **5,446.5** |
| **Aug (8)** | 1,475 | **351,194** | 238.10 | **204.0** | 5,664.42 | 5,229.5 |
| **Sep (9)** | 1,437 | 345,991 | **240.77** | 190.0 | 5,766.52 | 5,384.0 |
| **Oct (10)** | 1,451 | 322,352 | 222.16 | 174.0 | 5,199.23 | 5,013.0 |
| **Nov (11)** | 1,437 | 254,831 | 177.34 | 145.0 | 4,247.18 | 4,081.0 |
| **Dec (12)** | 1,483 | 211,036 | 142.30 | 106.0 | 3,403.81 | 3,444.0 |

- Peak average daily volume occurs in **June** (`5,772.37`/day) and **September** (`5,766.52`/day), with a broad high-demand plateau from **May through October** (`>5,199`/day). **January** is the lowest month (`2,176.34`/day — **2.65×** lower than June).

### 4.3 Seasonal Demand Patterns

| Season | Hours | Days | Total Rentals | Mean Hourly | Median Hourly | Mean Daily | Mean Temp (°C) | Casual Share |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Winter** | 4,242 | 181 | 471,348 | 111.11 | 76.0 | 2,604.13 | 6.06 | 12.86% |
| **Spring** | 4,409 | 184 | 918,589 | 208.34 | 165.0 | 4,992.33 | 17.60 | 22.16% |
| **Summer** | 4,496 | 188 | **1,061,129** | **236.02** | **199.0** | **5,644.30** | 25.20 | 21.31% |
| **Fall** | 4,232 | 178 | 841,613 | 198.87 | 155.5 | 4,728.16 | 11.89 | 15.42% |

- **Summer** produces the highest demand (`5,644.30`/day, `32.2%` of total 2-year volume), **2.17×** higher than **Winter** (`2,604.13`/day). Spring (`4,992.33`/day) and Fall (`4,728.16`/day) remain strong shoulder seasons.

### 4.4 Weekday, Weekend & Working-Day Patterns

| Day of Week | Hours | Days | Mean Hourly | Median Hourly | Mean Daily | Mean Hourly Registered | Mean Hourly Casual | Casual Share |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Monday** | 2,479 | 105 | 183.74 | 139.0 | 4,338.12 | 155.19 | 28.55 | 15.54% |
| **Tuesday** | 2,453 | 104 | 191.24 | 147.0 | 4,510.66 | 167.66 | 23.58 | 12.33% |
| **Wednesday** | 2,475 | 104 | 191.13 | 143.0 | 4,548.54 | 167.97 | 23.16 | 12.12% |
| **Thursday** | 2,471 | 104 | **196.44** | 154.0 | 4,667.26 | **171.56** | 24.87 | 12.66% |
| **Friday** | 2,487 | 104 | 196.14 | **165.0** | **4,690.29** | 164.68 | 31.46 | 16.04% |
| **Saturday** | 2,512 | 105 | 190.21 | 129.0 | 4,550.54 | 128.96 | **61.25** | **32.20%** |
| **Sunday** | 2,502 | 105 | 177.47 | 116.0 | 4,228.83 | 121.31 | 56.16 | 31.65% |

- **Working days vs. Non-working days:** Working days average `193.21`/hr (`4,584.82`/day) vs. `181.41`/hr (`4,330.17`/day) on non-working days (`+6.5%` higher mean hourly). Holidays (`n = 500` hrs across `21` days) average lower overall demand (`156.87`/hr) with elevated casual riding (`44.72`/hr vs. `25.56`/hr on working days).

---

## 5. Weather and Environmental Analysis

> **Statistical Note:** All reported correlations measure observational association only and do **not** prove causation; weather variables co-vary with time of day and season.

### 5.1 Correlation Summary

| Feature | Hourly Pearson `r` (`cnt`) | Hourly Spearman `ρ` (`cnt`) | Hourly `r` (`casual`) | Hourly `r` (`registered`) | Daily Pearson `r` (`cnt`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `temperature_c` | **+0.4048** | **+0.4233** | +0.4596 | +0.3354 | **+0.6275** |
| `feels_like_c` | **+0.4009** | **+0.4233** | +0.4541 | +0.3326 | **+0.6311** |
| `humidity_percent` | **-0.3229** | **-0.3596** | -0.3470 | -0.2739 | -0.1007 |
| `windspeed_original_units` | +0.0932 | +0.1266 | +0.0903 | +0.0823 | -0.2345 |
| `weathersit` (1–4) | -0.1424 | -0.1263 | -0.1526 | -0.1210 | -0.2974 |

- **Temperature & Feels-Like Temperature:** Strongest positive weather correlates with demand (`r = +0.405` hourly; `r = +0.628` daily). Mean hourly rentals climb monotonically across temperature bands: `<0 °C` (`57.2`), `0–10 °C` (`113.1`), `10–20 °C` (`187.7`), `20–30 °C` (`256.2`), and `>30 °C` (`326.3`). Because `temperature_c` and `feels_like_c` are nearly collinear (`r = 0.9877`), linear models should avoid redundant multicollinearity.
- **Relative Humidity:** Moderately negative hourly association (`r = -0.3229`; `-0.3290` when excluding the flagged `2011-03-10` zero-humidity day). Mean hourly rentals drop steadily from `288.0` (`1–40%` humidity) to `221.7` (`41–60%`), `172.9` (`61–80%`), and `107.2` (`81–100%`). Note that humidity is also naturally higher overnight and during rain, contributing to the hourly association.
- **Zero-Humidity Anomaly (`2011-03-10`, `n = 22` hours):** All `22` observed hours carry `humidity_percent = 0.0%` yet `20` of `22` hours are classified as `Light Rain / Snow` and `2` as `Mist / Cloudy`. Mean hourly demand on `2011-03-10` was only `28.32` (total `623`) vs. `89.58`/hr across all other March 2011 days—confirming this day was a rainy low-demand day with a humidity sensor/feed dropout rather than dry weather. Records and `flag_zero_humidity` are preserved.
- **Windspeed:** Exhibits a weak positive correlation hourly (`r = +0.0932`)—likely reflecting diurnal afternoon winds coinciding with active daytime hours—while daily aggregation shows a modest negative association (`r = -0.2345`). Hours with `flag_zero_windspeed = True` (`n = 2,180`, `12.54%`) average `160.64`/hr (median `107.0`) vs. `193.60`/hr (median `147.0`) when `windspeed > 0`.

### 5.2 Weather Category Comparison

| Code | Weather Condition | Hourly `n` (% share) | Hourly Mean | Hourly Median | Hourly Mean Casual | Hourly Mean Registered | Daily `n` | Daily Mean |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | Clear / Few Clouds | 11,413 (65.67%) | **204.87** | **159.0** | 40.55 | 164.32 | 463 | **4,876.79** |
| **2** | Mist / Cloudy | 4,544 (26.15%) | 175.17 | 133.0 | 29.60 | 145.57 | 247 | 4,035.86 |
| **3** | Light Rain / Snow | 1,419 (8.17%) | 111.58 | 63.0 | 16.06 | 95.52 | 21 | 1,803.29 |
| **4** | Heavy Rain / Ice Pellets / Snow & Fog | **3** (0.02%)* | 74.33* | 36.0* | 2.67* | 71.67* | **0** | N/A |

*\*Caution on Category 4:* Only **3 hourly observations** exist across the entire two-year dataset (`2011-01-26 16:00` `cnt=36`; `2012-01-09 18:00` `cnt=164`; `2012-01-21 01:00` `cnt=23`), spanning both an evening commute hour and an overnight hour. No statistically reliable generalizations should be made from `n = 3`.

- Moving from **Clear / Few Clouds** to **Light Rain / Snow** is associated with a **-45.5%** reduction in mean hourly demand (`204.87` → `111.58`) and a **-63.0%** drop in mean daily demand (`4,876.79` → `1,803.29`).

---

## 6. Customer Behavior Analysis (Registered vs. Casual)

| Behavioral Dimension | Registered Riders (`81.17%`) | Casual Riders (`18.83%`) |
| :--- | :--- | :--- |
| **Primary Usage Profile** | Habitual weekday commuting | Discretionary weekend/holiday leisure & tourism |
| **Working Day Peak Hours** | **08:00** (`454.7`/hr) and **17:00** (`468.4`/hr) | Mild afternoon rise peaking at **17:00** (`56.9`/hr) |
| **Non-Working Day Peak Hours** | Broad midday plateau peaking at **12:00** (`240.0`/hr) | Strong midday peak at **14:00** (`139.6`/hr) |
| **Working Day vs. Non-Working Day (Daily)** | `3,978.3`/day vs. `2,959.0`/day (**1.34× higher on working days**) | `606.6`/day vs. `1,371.1`/day (**2.26× higher on non-working days**) |
| **Daily `workingday` Correlation (`r`)** | **+0.3039** | **-0.5180** |
| **Winter → Summer Hourly Multiplier** | `96.8` → `185.7`/hr (**1.92×**) | `14.3` → `50.3`/hr (**3.52×**) |
| **Hourly Temperature Association (`r` / `ρ`)** | `+0.3354` / `+0.3732` | `+0.4596` / `+0.5710` |
| **Share of Light Rain/Snow Volume** | **85.61%** (`95.52` of `111.58`/hr) | **14.39%** (`16.06` of `111.58`/hr) |

- **Key behavioral insight:** Registered members form the resilient backbone of the network—sustaining weekday rush-hour peaks and remaining far more likely to ride in winter and light precipitation. Casual riders amplify midday weekend and warm-season peaks, making total demand on sunny summer Saturdays (`max daily cnt = 8,714` on Saturday, `2012-09-15`) rival or exceed weekday totals.

---

## 7. Important Charts & Structured Business Observations

All 11 high-resolution figures are saved in `visualizations/`:

| Visualization File | What It Shows | Key Numerical Observation | What It Means | How the Company Can Use It |
| :--- | :--- | :--- | :--- | :--- |
| `overall_demand_yoy.png` | Two-year daily trajectory (with 14-day rolling mean) and annual user-type volume. | `3,292,679` total rentals; **+64.88%** YoY growth (`1.24M` → `2.05M`); registered `81.17%`. | Rapid adoption alongside strong seasonal swings and storm shocks (`cnt = 22` on Hurricane Sandy). | Plan annual fleet expansion around registered core growth while budgeting weather-contingency reserves. |
| `hourly_demand.png` | Overall hourly mean/median/IQR and Working Day vs. Non-Working Day hourly curves. | Workday peaks at `08:00` (`477.0`) and `17:00` (`525.3`); non-workday peaks at `13:00` (`372.7`); trough at `04:00` (`6.4`). | Intraday load profiles flip completely between weekdays and weekends. | Run overnight maintenance `01:00–05:00`; ensure maximum system-wide active fleet availability before `07:00` and `16:00` Mon–Fri, and before `11:00` Sat–Sun. |
| `monthly_demand.png` | Monthly average daily rentals comparing 2011, 2012, and combined means. | Peak months: **June** (`5,772`/day) and **September** (`5,767`/day); trough: **January** (`2,176`/day). | Demand stays elevated from May through October (`>5,199`/day) and more than doubles winter demand. | Concentrate major fleet overhauls in Dec–Feb and maximize active bicycle availability May–Oct. |
| `seasonal_demand.png` | Daily demand boxplots and hourly user-mix stacked bars by season. | Summer averages `5,644`/day (`236.0`/hr) vs. Winter `2,604`/day (`111.1`/hr); casual share peaks in Spring (`22.2%`) and Summer (`21.3%`). | Warm seasons bring both higher total volume and a larger casual/visitor mix. | Align seasonal staffing, customer support, and casual-pass marketing with Spring–Summer ramp-up. |
| `weekday_demand.png` | Daily rentals by day of week (Mon–Sun) and Working Day vs. Weekend vs. Holiday comparison. | Friday (`4,690`/day) and Thursday (`4,667`/day) lead; Sunday (`4,229`/day) is lowest; casual share jumps from `12–16%` Mon–Fri to `32%` Sat–Sun. | Similar daily totals across weekdays and Saturdays mask very different customer compositions. | Avoid one-size-fits-all daily schedules; tailor weekend operations to leisure ridership despite similar total daily counts. |
| `hourly_heatmap.png` | Hour × Day-of-Week and Hour × Day-Type demand intensity matrices. | Hottest cells cluster Mon–Fri `08:00` (`455–505`) and `17:00–18:00` (`490–550`), and Sat–Sun `12:00–16:00` (`340–410`). | Operational pressure is highly concentrated into narrow, predictable time windows. | Use heatmap windows directly to schedule system-wide operational shifts and customer-support staffing. |
| `temperature_demand.png` | Hourly scatter + binned mean curve and daily scatter by year vs. `temperature_c`. | Hourly `r = +0.405`, daily `r = +0.628`; hourly mean rises from `57.2` (`<0 °C`) to `326.3` (`>30 °C`). | Warmer weather strongly coincides with higher ridership across both 2011 and 2012. | Integrate next-day temperature forecasts into short-term hourly demand forecasting and fleet readiness. |
| `humidity_windspeed_demand.png` | Hourly scatter + binned means for humidity and windspeed with flagged anomalies highlighted. | Humidity `r = -0.323` (`288.0`/hr at `1–40%` vs. `107.2`/hr at `81–100%`); `22` flagged `0%` humidity hours (`2011-03-10`) averaged `28.3`/hr; windspeed hourly `r = +0.093` (daily `-0.235`). | High humidity coincides with lower demand; sensor anomalies are visually separable and must not distort insights. | Monitor weather-feed quality in production pipelines and weight humidity/precipitation higher than raw windspeed in hourly dispatch alerts. |
| `weather_demand.png` | Hourly boxplots (Cat. 1–4) and daily means (Cat. 1–3) with explicit sample sizes. | Clear (`204.9`/hr) > Mist (`175.2`/hr) > Light Rain/Snow (`111.6`/hr, `-45.5%`); Cat. 4 has `n = 3` only (`74.3`/hr). | Rain/snow sharply depresses ridership, though registered commuters still generate `85.6%` of wet-weather rides. | Scale down discretionary operational staffing during rain forecasts while maintaining baseline system-wide commuter availability; treat Cat. 4 as an edge case. |
| `correlation_heatmap.png` | Lower-triangle Pearson correlation matrix across weather, time, and target variables. | `temp`–`atemp` `r = 0.988`; `registered`–`cnt` `r = 0.972`; `workingday` correlates `+0.134` with registered vs. `-0.301` with casual (hourly). | Confirms strong feature collinearity (`temp`/`atemp`), target dominance by registered users, and opposing working-day effects by segment. | Use for feature selection in modeling (e.g., avoid redundant thermal terms in linear models, and consider interaction terms like `hr × workingday`). |
| `customer_type_analysis.png` | 2×2 panel comparing registered vs. casual across workday hours, non-workday hours, weekdays, and months. | Casual demand is `2.26×` higher on non-working days and `3.52×` higher in Summer vs. Winter; registered demand peaks sharply at `08:00` and `17:00` Mon–Fri. | The network serves two fundamentally distinct use cases: commuter transit and weekend recreation. | Design separate commuter retention initiatives (weekday reliability) and weekend casual-to-member conversion campaigns (Apr–Sep). |

---

## 8. Key Business Insights Summary

1. **Prioritize Two Distinct Peak Regimes for System-Wide Fleet Availability:**
   - **Working days:** Maximize active system-wide fleet readiness ahead of **07:00–09:00** (peak `08:00`: `477.0`/hr) and **16:00–19:00** (peak `17:00`: `525.3`/hr).
   - **Weekends & Holidays:** Shift peak operational readiness to **11:00–17:00** (peak `13:00`: `372.7`/hr).
2. **Exploit Low-Demand Maintenance Windows:** The **01:00–05:00** window (trough `04:00`: `6.4` avg/hr) and the **Winter season (Dec–Feb)** (`2,176–3,404`/day) offer the lowest customer disruption for scheduled fleet servicing and overhauls.
3. **Differentiate Segment Strategy:** Registered members (`81.2%` of volume, `+68.4%` YoY growth) anchor predictable weekday commuting and show lower weather elasticity; casual riders (`18.8%`) drive weekend afternoon surges (`31.9%` of weekend volume) and respond strongly to warm temperatures (`3.52×` Summer/Winter ratio).
4. **Weather-Aware Operations:** Temperature (`+0.405` hourly / `+0.628` daily), humidity (`-0.323` hourly), and precipitation (`-45.5%` hourly drop in Light Rain/Snow) strongly associate with demand shifts and should inform daily operational planning—without treating observed correlations as standalone causal guarantees.
5. **Modeling Implications (For Next Phase):** Strong non-linear intraday shapes (`hr × workingday` interaction), annual trend (`yr`), seasonality (`mnth`/`season`), and meteorological associations (`temperature_c`, `humidity_percent`, `weathersit`) point toward strong predictive signal for tree-based ensembles and interaction-aware regression models.

---

## 9. Limitations & Analytical Caveats

1. **Two-Year Historical Horizon (2011–2012 Only):** The `+64.9%` YoY jump reflects early system growth and cannot be assumed to continue linearly in mature years.
2. **165 Missing Hourly Intervals (`0.94%`):** Missing timestamps (concentrated at `02:00–05:00` and during major storms such as Hurricane Sandy's 36-hour outage) were intentionally **not** filled with zeros; all hourly averages represent observed hours only.
3. **Zero-Humidity Sensor Dropout (`2011-03-10`):** All `22` observed hours report `0.0%` humidity despite `Light Rain / Snow` conditions (`flag_zero_humidity = True`); preserved for transparency.
4. **Zero-Windspeed Clustering (`2,180` Hours):** `12.54%` of hourly rows record `0.0` windspeed (`flag_zero_windspeed = True`), which may mix genuinely calm air with sensor floor readings.
5. **Severe Weather Sparsity (`weathersit = 4`):** Only `3` hourly observations (`0` daily) exist, precluding statistically reliable inference for extreme storm category 4.
6. **No Station-Level or Geographic Data:** System-wide totals cannot identify dock-level stockouts, directional commuter flows, or neighborhood hotspots; station-level rebalancing requires station-granular trip logs.

---

## 10. Conclusion

Exploratory analysis confirms that Capital Bikeshare demand follows highly structured, interpretable patterns shaped by **time of day × working-day status**, **seasonal/temperature cycles**, **year-over-year adoption**, **precipitation and humidity**, and the stark behavioral split between **registered commuters** and **casual leisure riders**. With all anomalies documented and preserved and `11` visualizations verified, the project is ready for feature engineering and machine learning modeling in the next phase.
