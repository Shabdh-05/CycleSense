# CycleSense — Statistical Analysis & Hypothesis Testing Report

## 1. Objective

The objective of this statistical analysis is to formally test whether bike-sharing rental demand differs significantly between **working days** (`workingday = 1`) and **non-working days** (`workingday = 0`), determine whether **registered** and **casual** customer segments exhibit distinct working-day demand behaviors, and evaluate whether daily rental demand differs across the **four seasons** (Winter, Spring, Summer, Fall).

All calculations were executed programmatically against the read-only cleaned datasets (`data/processed/bikes_daily_clean.csv`, `731 × 27`; `data/processed/bikes_hourly_clean.csv`, `17,379 × 30`) in `notebooks/04_statistical_analysis.ipynb`.

---

## 2. Hypotheses

All tests were conducted at significance level **$\alpha = 0.05$**.

### 2.1 Main Hypothesis — Total Daily Demand (`cnt`)
- **$H_0$:** There is no statistically significant difference in daily bike rental demand (`cnt`) between working days (`workingday = 1`) and non-working days (`workingday = 0`).
- **$H_1$:** There is a statistically significant difference in daily bike rental demand (`cnt`) between working days and non-working days.

### 2.2 Customer Segment Hypotheses — Daily `registered` and `casual` Demand
- **Registered Riders:**
  - **$H_0$:** No statistically significant difference in daily `registered` rentals between working days and non-working days.
  - **$H_1$:** Statistically significant difference in daily `registered` rentals between working days and non-working days.
- **Casual Riders:**
  - **$H_0$:** No statistically significant difference in daily `casual` rentals between working days and non-working days.
  - **$H_1$:** Statistically significant difference in daily `casual` rentals between working days and non-working days.

### 2.3 Seasonal Hypothesis — Daily `cnt` Across Four Seasons
- **$H_0$:** Daily bike rental demand (`cnt`) follows the same distribution across Winter, Spring, Summer, and Fall.
- **$H_1$:** At least one season differs significantly in daily bike rental demand.

---

## 3. Statistical Methods

### 3.1 Assumption Diagnostics (Normality & Independence)
Before selecting hypothesis tests, daily distributions were evaluated using the **Shapiro–Wilk normality test** and **lag autocorrelation**:

| Daily Variable | Skewness | Shapiro–Wilk $W$ | Shapiro–Wilk $p$-value | Lag-1 Autocorrelation ($r_1$) | Lag-7 Autocorrelation ($r_7$) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cnt` | `-0.047` | `0.9801` | `2.08 × 10⁻⁸` | `0.8486` | `0.7566` |
| `registered` | `+0.044` | `0.9843` | `4.62 × 10⁻⁷` | `0.8322` | `0.7643` |
| `casual` | `+1.267` | `0.8850` | `7.27 × 10⁻²³` | `0.6370` | `0.7322` |

- Normality is rejected across all three daily metrics (and within both working-day and non-working-day subgroups, all $p \le 0.0035$), with strong right skew in `casual` rentals (`skew = +1.267`).
- Consequently, **non-parametric rank-based tests** were selected because they do not require normally distributed data and are robust to skewness and extreme storm outliers (e.g., `cnt = 22` on Hurricane Sandy).

### 3.2 Selected Tests & Effect Size Measures
- **Two-Group Comparisons (Working Day vs. Non-Working Day):** Two-sided **Mann–Whitney U test**, accompanied by **rank-biserial correlation** $r_{rb} = \frac{2U}{n_1 n_2} - 1$, which is mathematically identical to **Cliff's $\delta$**. Positive values indicate higher demand on working days; negative values indicate higher demand on non-working days. Magnitude thresholds follow Romano et al. (2006): $|\delta| < 0.147$ (*negligible*), $0.147 \le |\delta| < 0.33$ (*small*), $0.33 \le |\delta| < 0.474$ (*medium*), $|\delta| \ge 0.474$ (*large*).
- **Multi-Group Seasonal Comparison (4 Seasons):** **Kruskal–Wallis H test**, accompanied by the omnibus rank-based effect size $\eta_H^2 = \frac{H - k + 1}{N - k}$ (and Tomczak & Tomczak's $\varepsilon^2 = \frac{H}{(N^2 - 1)/(N + 1)}$).
- **Post-Hoc Pairwise Comparisons:** All $\binom{4}{2} = 6$ pairwise two-sided Mann–Whitney U tests adjusted via **Holm–Bonferroni step-down correction** to control the family-wise error rate at $\alpha = 0.05$, with pairwise Cliff's $\delta$ reported for every pair.

---

## 4. Descriptive Statistics

### 4.1 Working Days vs. Non-Working Days (Daily, $N = 731$)

| Metric | Group | $n$ | Mean | Median | Std. Dev. | IQR ($Q_{75} - Q_{25}$) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Total (`cnt`)** | Working Day (`1`) | 500 | 4,584.82 | 4,582.0 | 1,878.42 | 2,643.25 |
| **Total (`cnt`)** | Non-Working Day (`0`) | 231 | 4,330.17 | 4,459.0 | 2,052.14 | 3,197.00 |
| **Registered** | Working Day (`1`) | 500 | 3,978.25 | 3,866.0 | 1,568.69 | 2,076.25 |
| **Registered** | Non-Working Day (`0`) | 231 | 2,959.03 | 2,928.0 | 1,293.87 | 1,844.00 |
| **Casual** | Working Day (`1`) | 500 | 606.57 | 616.5 | 391.50 | 621.25 |
| **Casual** | Non-Working Day (`0`) | 231 | 1,371.13 | 1,338.0 | 873.06 | 1,526.00 |

### 4.2 Seasonal Demand (Daily `cnt`, $N = 731$)

| Season | $n$ (Days) | Mean | Median | Std. Dev. | IQR | Min | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Winter** | 181 | 2,604.13 | 2,209.0 | 1,399.94 | 1,918.00 | 431 | 7,836 |
| **Spring** | 184 | 4,992.33 | 4,941.5 | 1,695.98 | 2,374.00 | 795 | 8,362 |
| **Summer** | 188 | 5,644.30 | 5,353.5 | 1,459.80 | 2,342.75 | 1,115 | 8,714 |
| **Fall** | 178 | 4,728.16 | 4,634.5 | 1,699.62 | 2,009.00 | 22 | 8,555 |

---

## 5. Hypothesis Test Results

### 5.1 Working Days vs. Non-Working Days (Two-Sided Mann–Whitney U, $\alpha = 0.05$)

| Dataset & Target | Mean Diff (`Work − NonWork`) | Median Diff (`Work − NonWork`) | Mann–Whitney $U$ | Two-Sided $p$-value | Decision ($\alpha = 0.05$) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Daily `cnt` (Main Test)** | `+254.65` | `+123.0` | `61,893.0` | **`0.1186`** | **Fail to Reject $H_0$** |
| **Daily `registered`** | `+1,019.22` | `+938.0` | `79,685.0` | **`1.41 × 10⁻¹⁶`** | **Reject $H_0$** |
| **Daily `casual`** | `-764.56` | `-721.5` | `28,004.0` | **`3.79 × 10⁻²⁹`** | **Reject $H_0$** |
| *Supplementary: Hourly `cnt`* | `+11.80` | `+32.0` | `33,565,313.0` | `0.00556` | *Reject $H_0$ (negligible effect)* |

### 5.2 Seasonal Demand Omnibus Test (Kruskal–Wallis H, $\alpha = 0.05$)

| Test | Statistic | Degrees of Freedom | $p$-value | Decision ($\alpha = 0.05$) |
| :--- | ---: | :---: | ---: | :---: |
| **Kruskal–Wallis H (Daily `cnt` across 4 Seasons)** | **`250.9335`** | `3` | **`4.11 × 10⁻⁵⁴`** | **Reject $H_0$** |

---

## 6. Effect Sizes

| Analysis | Effect Size Metric | Value | Magnitude | Direction / Meaning |
| :--- | :--- | ---: | :---: | :--- |
| **Daily `cnt`: Work vs. Non-Work** | Rank-biserial $r_{rb}$ / Cliff's $\delta$ | **`+0.0717`** | **Negligible** | Virtually complete overlap in daily total distributions. |
| **Daily `registered`: Work vs. Non-Work** | Rank-biserial $r_{rb}$ / Cliff's $\delta$ | **`+0.3798`** | **Medium** | Working days substantially exceed non-working days (`+1,019`/day mean). |
| **Daily `casual`: Work vs. Non-Work** | Rank-biserial $r_{rb}$ / Cliff's $\delta$ | **`-0.5151`** | **Large** | Non-working days strongly exceed working days (`2.26×` higher mean). |
| *Supplementary Hourly `cnt`* | Cliff's $\delta$ | `+0.0261` | **Negligible** | Statistically significant only due to $N = 17,379$; practically tiny. |
| **Seasonal Daily `cnt` (Omnibus)** | $\eta_H^2$ (Tomczak $\varepsilon^2$) | **`0.3410`** (`0.3437`) | **Large** | ~34% of rank variance in daily demand is associated with season. |

---

## 7. Post-Hoc Results (Seasonal Pairwise Comparisons, Holm-Corrected)

Because the Kruskal–Wallis test was highly significant ($p = 4.11 \times 10^{-54}$), all 6 pairwise two-sided Mann–Whitney U tests were performed with **Holm–Bonferroni** step-down correction:

| Seasonal Pair (`s1 vs. s2`) | Mean Diff (`s1 − s2`) | Median Diff (`s1 − s2`) | Mann–Whitney $U$ | Raw $p$-value | Holm-Adjusted $p$-value | Cliff's $\delta$ | Magnitude | Significant ($\alpha = 0.05$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **Winter vs. Summer** | `-3,040.17` | `-3,144.5` | `2,473.5` | `9.84 × 10⁻⁴⁶` | **`5.90 × 10⁻⁴⁵`** | **`-0.8546`** | **Large** | **Yes** |
| **Winter vs. Spring** | `-2,388.20` | `-2,732.5` | `4,764.0` | `4.15 × 10⁻³²` | **`2.07 × 10⁻³¹`** | **`-0.7139`** | **Large** | **Yes** |
| **Winter vs. Fall** | `-2,124.03` | `-2,425.5` | `5,333.5` | `5.95 × 10⁻²⁸` | **`2.38 × 10⁻²⁷`** | **`-0.6689`** | **Large** | **Yes** |
| **Summer vs. Fall** | `+916.14` | `+719.0` | `22,008.0` | `1.84 × 10⁻⁷` | **`5.52 × 10⁻⁷`** | **`+0.3153`** | **Small** | **Yes** |
| **Spring vs. Summer** | `-651.97` | `-412.0` | `13,672.5` | `4.76 × 10⁻⁴` | **`9.52 × 10⁻⁴`** | **`-0.2095`** | **Small** | **Yes** |
| **Spring vs. Fall** | `+264.17` | `+307.0` | `18,060.0` | `0.0908` | **`0.0908`** | **`+0.1028`** | **Negligible** | **No** |

- **5 of 6 seasonal pairs** show statistically significant differences after Holm correction.
- **Winter** stands apart dramatically from all three other seasons with **large** effect sizes (`|δ| = 0.67–0.85`).
- **Summer** significantly exceeds both **Fall** (`δ = +0.315`, small) and **Spring** (`δ = +0.210`, small).
- **Spring vs. Fall** is **not statistically significant** (`p_holm = 0.0908`, negligible `δ = +0.103`), indicating comparable shoulder-season demand levels.

---

## 8. Interpretation

1. **Aggregate Demand Masks Segment Divergence:** Failing to reject $H_0$ for daily total `cnt` (`p = 0.1186`, `δ = +0.072`) does **not** mean working days and weekends behave identically. Instead, registered commuter demand surges on working days (`+1,019`/day, `δ = +0.380`, medium) while casual recreational demand surges on non-working days (`+765`/day, `δ = -0.515`, large). These opposing shifts largely cancel out in the daily aggregate total.
2. **Statistical Significance vs. Practical Significance:**
   - The supplementary hourly `cnt` test (`n = 17,379`) illustrates why p-values alone can mislead: it yields `p = 0.0056` despite an even smaller negligible effect size (`δ = +0.026`).
   - Conversely, the daily customer-segment effects (`|δ| = 0.38–0.52`) and Winter-vs.-warm-season contrasts (`|δ| = 0.67–0.85`) represent both overwhelming statistical significance and major operational magnitude.
3. **Clear Three-Tier Seasonal Hierarchy:** Demand separates into three practical tiers—**Summer** (highest peak), **Spring & Fall** (statistically indistinguishable shoulder seasons), and **Winter** (deep seasonal trough, less than half of Summer mean demand).
4. **Visual Evidence Saved:**
   - `visualizations/stat_workingday_demand.png` — Working-day vs. non-working-day daily `cnt` distributions and Mann–Whitney summary.
   - `visualizations/stat_customer_segments_workingday.png` — Opposing working-day shifts for daily `registered` vs. `casual` riders.
   - `visualizations/stat_seasonal_posthoc.png` — Seasonal daily `cnt` distributions alongside the Holm-adjusted pairwise Cliff's $\delta$ matrix.

---

## 9. Limitations

1. **Temporal Dependence / Independence Violation:** Both Mann–Whitney U and Kruskal–Wallis H formally assume independent observations. In this time series, consecutive days exhibit strong positive autocorrelation (daily `cnt` **lag-1 $r = 0.8486$**, **lag-7 $r = 0.7566$**; hourly `cnt` lag-1 $r = 0.8438$). Autocorrelation reduces the effective sample size ($N_{\text{eff}} < N$), which makes standard i.i.d. p-values anti-conservative (artificially small) and increases Type I error risk for borderline comparisons (such as `Spring vs. Summer` or hourly `cnt`). Large effect sizes (`|δ| = 0.38–0.85`), however, remain clearly meaningful operationally.
2. **Limited Historical Window (2011–2012) & Growth Confounding:** Only two years of Capital Bikeshare operations are included, during which annual ridership rose `+64.9%` in 2012. Pooling 2011 and 2012 increases within-group dispersion across both day-type and seasonal tests.
3. **Observational Data — No Causal Proof:** Statistically significant group differences establish distributional associations, **not** causation. Working-day status, season, temperature, daylight hours, and tourism flows co-vary in ways that bivariate rank tests do not isolate.
4. **Missing Hourly Intervals (`165` slots):** Daily `cnt` sums observed hours; major storm shutdowns (notably Hurricane Sandy's `cnt = 22` in Fall 2012) contribute to lower-tail variability, though rank-based tests remain far more resilient to such outliers than parametric means.

---

## 10. Conclusion

Formal hypothesis testing reveals three core insights for **CycleSense**:
1. **Total daily bike demand (`cnt`) does not differ significantly** between working days and non-working days (`U = 61,893.0`, `p = 0.1186`, negligible `Cliff's δ = +0.0717`).
2. **Customer segments diverge strongly in opposite directions:** registered demand is significantly higher on working days (`p = 1.41 × 10⁻¹⁶`, medium `δ = +0.3798`), whereas casual demand is significantly higher on non-working days (`p = 3.79 × 10⁻²⁹`, large `δ = -0.5151`).
3. **Seasonality strongly structures daily demand** (`Kruskal–Wallis H = 250.93`, `p = 4.11 × 10⁻⁵⁴`, large $\eta_H^2 = 0.3410$), with Holm-corrected post-hoc tests confirming significant differences across **5 of 6 seasonal pairs**—everything except **Spring vs. Fall** (`p_holm = 0.0908`, `δ = +0.1028`).

These verified statistical findings confirm that downstream forecasting models must capture both **day-type interactions** (especially with hour of day) and **seasonal/weather regimes** rather than relying on simple working-day aggregate averages.
