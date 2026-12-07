# CycleSense — Presentation Speaker Notes & Evaluator Q&A

**Presentation File:** [`CycleSense_Project_Presentation.pptx`](CycleSense_Project_Presentation.pptx)

**Project:** CycleSense — Bike-Sharing Demand Analysis & Forecasting

**Format:** 8 Slides (16:9 Widescreen)

**Target Delivery Time:** **~9–9.5 minutes** (`1,435` spoken words across all 8 slides at ~150–160 words/min; fits comfortably within a 7–10 minute executive slot).

---

## Delivery Timing Overview

| Slide | Title | Target Time | Core Message |
| :--- | :--- | :---: | :--- |
| 1 | Title and Project Introduction | ~0:45 | Introduce CycleSense as an end-to-end urban mobility data science & forecasting solution built on Capital Bikeshare (2011–2012) data. |
| 2 | Business Problem and Objectives | ~1:00 | Frame demand volatility and operational planning needs while clearly stating the system-wide (not station-level) scope. |
| 3 | Dataset and Data Engineering | ~1:05 | Explain the 17,379-hour / 731-day pipeline, 9/9 validation checks, preserved weather anomalies, and why 165 missing hours were never zero-filled. |
| 4 | Exploratory Data Analysis: Discovering Demand Patterns | ~1:15 | Walk through the two key charts: bimodal weekday commute peaks vs. weekend plateau, +64.9% growth, seasonality, and temperature/weather shifts. |
| 5 | Statistical Analysis | ~1:10 | Explain non-parametric tests + effect sizes: aggregate workday parity masks huge opposite segment shifts; seasonal 3-tier structure; no causation claims. |
| 6 | Machine Learning and Model Evaluation | ~1:20 | Present chronological holdout (`2012-09-01`), leakage prevention, and Gradient Boosting's -48.8% RMSE gain over baseline (`MAE 47.58`, `RMSE 70.87`, `R² 0.8940`) alongside 5-fold TS-CV. |
| 7 | CycleSense Interactive Dashboard | ~1:00 | Highlight the 8-page Streamlit application, partial-day aggregation safeguard, live What-If prediction tool, and live Chrome QA. |
| 8 | Conclusions, Recommendations and Future Scope | ~1:05 | Translate findings into system-wide operational planning, state limitations honestly, and frame the Stage 5.1 experimental lag model (`RMSE 45.07`, `R² 0.9571`) accurately. |
| **Total** | **8 Slides** | **~8:40** | **Balanced, executive-ready technical storytelling** |

---

## Slide-by-Slide Speaker Notes

### Slide 1 — Title and Project Introduction (~0:45)

**What to emphasize visually:** Point briefly to the hero KPI strip (`17,379` hourly records, `731` daily records, `3.29M` total rentals, `R² = 0.8940`) and the bottom attribution bar noting the UCI dataset DOI (`10.24432/C5W894`) and the distinction between the CC BY 4.0 data license and CycleSense's source code license.

**Speaking Script:**
> "Hello everyone. Today I am presenting **CycleSense** — an end-to-end bike-sharing demand analysis and forecasting system built on two full years of Washington, D.C. Capital Bikeshare operations from the UCI Machine Learning Repository.
>
> Across **17,379 hourly** and **731 daily** records covering **3.29 million total rentals**, CycleSense combines reproducible data engineering, exploratory and non-parametric statistical analysis, chronologically validated machine learning — achieving a holdout **R² of 0.8940** — and an eight-page interactive Streamlit analytics dashboard.
>
> One quick attribution note up front: the underlying UCI dataset is licensed under **CC BY 4.0** (DOI `10.24432/C5W894`), which applies strictly to the dataset and is separate from CycleSense's own source code license."

---

### Slide 2 — Business Problem and Objectives (~1:00)

**What to emphasize visually:** Connect the left operational volatility column to the right five-point objectives card, and deliberately call out the bottom amber scope-guardrail banner.

**Speaking Script:**
> "Why does bike-sharing demand forecasting matter? Urban bike-sharing networks face extreme demand swings — hourly volume varies by more than **80×** between overnight lows and weekday rush hours, shifts dramatically between workdays and weekends, doubles from winter to summer, and drops nearly in half during rain or snow. Without reliable demand visibility, operators risk empty docks during commuter surges or idle fleet capacity and misallocated maintenance crews during quiet hours.
>
> CycleSense addresses this through five linked objectives: engineering a verified data pipeline, uncovering temporal and weather patterns, testing segment and seasonal hypotheses with effect sizes, training a leak-free hourly forecasting model, and delivering those insights in an interactive decision-support dashboard.
>
> Importantly, I want to be explicit about scope: the UCI dataset contains **system-wide aggregate counts** only — it has no station IDs, GPS coordinates, or live API feeds. Therefore, CycleSense is a historical, **system-wide** demand analysis and planning prototype, not a live station-level rebalancing dispatcher."

---

### Slide 3 — Dataset and Data Engineering (~1:05)

**What to emphasize visually:** Walk across the five-stage horizontal data pipeline at the top, then point to the left-side verification table (`17,379 × 30` hourly, `731 × 27` daily, `9/9` checks passed) and the right-side engineering decision callout explaining why the `165` missing hours were preserved rather than zero-filled.

**Speaking Script:**
> "Turning to the data foundation, our pipeline ingests the raw UCI `hour.csv` and `day.csv` files, audits missingness and anomalies, engineers **13 interpretable hourly features** — including de-normalized Celsius temperature, humidity, wind speed, time-of-day buckets, and binary flags — and verifies every table with **9 automated quality checks** in `src/validate_data.py`. Every single row satisfies the accounting identity `cnt = casual + registered` with zero mismatches and zero raw nulls.
>
> Two deliberate data-engineering decisions stand out. First, we **did not zero-fill the 165 missing hourly timestamps** (`0.94%` of the two-year calendar, including a **36-hour gap during Hurricane Sandy** in October 2012). In the raw UCI file, missing rows cannot be cleanly distinguished between zero rides and logging or storm shutdowns — fabricating zero rows would artificially distort hourly averages and lag structures. Instead, we preserve the true observed rows and warn users explicitly. Second, we retained documented weather anomalies — such as `22` zero-humidity hours on March 10, 2011 and `2,180` zero-windspeed hours — rather than imputing over real or sensor-recorded conditions."

---

### Slide 4 — Exploratory Data Analysis: Discovering Demand Patterns (~1:15)

**What to emphasize visually:** Guide the audience's eye first to the top-right chart (`hourly_demand.png`) showing the sharp weekday twin peaks vs. smooth weekend bell curve, then to the bottom-right chart (`temperature_demand.png`) showing the rising temperature response curve.

**Speaking Script:**
> "Exploratory analysis revealed four structural drivers of system demand.
>
> First, **year-over-year adoption surged +64.88%** from 1.24 million rides in 2011 to 2.05 million in 2012, with **registered members generating 81.17%** of all trips.
>
> Second, look at the **top-right chart** comparing working days and non-working days across the 24-hour clock. Working days exhibit a sharp bimodal commuter profile peaking at **08:00 (477 rentals/hr)** and **17:00–18:00 (525 and 492/hr)**, while overnight demand collapses to **6.4/hr at 04:00**. On weekends and holidays, that commuter spike vanishes and is replaced by a broad midday leisure plateau peaking at **13:00 (373/hr)**.
>
> Third, **seasonality more than doubles demand** between Winter (`2,604/day`) and Summer (`5,644/day`), peaking in June and September.
>
> Fourth, as shown in the **bottom-right chart**, temperature is the strongest continuous weather driver (`r = +0.405` hourly; `+0.628` daily), lifting mean hourly demand from **57/hr below 0 °C** to **326/hr above 30 °C**, whereas light rain or snow cuts volume by **45.5%** — yet registered commuters still make up **85.6%** of rides in wet weather."

---

### Slide 5 — Statistical Analysis (~1:10)

**What to emphasize visually:** Briefly explain the top-left blue box (why non-parametric tests + effect sizes), point to the key numbers in the 5-row test table (`p = 0.1186` vs. `1.41e-16` and `3.79e-29`, and `H = 250.93`, `η²_H = 0.341`), and connect them directly to the two right-hand plots (`stat_customer_segments_workingday.png` and `stat_seasonal_posthoc.png`).

**Speaking Script:**
> "To verify whether these patterns hold up statistically, we ran formal hypothesis tests at **α = 0.05** on the `731` daily series. Because Shapiro–Wilk strongly rejected normality across all daily targets (`p ≤ 4.6×10⁻⁷`), we used distribution-free **Mann–Whitney U** and **Kruskal–Wallis H** tests paired with **Cliff's δ** and **η²_H** effect sizes. Reporting effect sizes is especially important here because daily bike rentals exhibit strong **lag-1 autocorrelation (`r = 0.849`)**, which can make classical p-values look overly confident.
>
> The standout statistical discovery is on the **top-right plot**: for **total daily demand (`cnt`)**, working days and non-working days show **no significant difference** (`p = 0.1186`, negligible `δ = +0.072`). If you stopped at total volume, you would conclude day type doesn't matter. Split by customer segment, however, and two huge, opposing effects emerge: **registered riders** jump by `+1,019/day` on workdays (`p = 1.41×10⁻¹⁶`, medium `δ = +0.380`), while **casual riders** surge `2.26×` on weekends and holidays (`p = 3.79×10⁻²⁹`, large `δ = -0.515`). They simply cancel each other out in the daily sum.
>
> On the **bottom-right plot**, Kruskal–Wallis confirms a large seasonal effect (`H = 250.93`, `η²_H = 0.341`). After Holm adjustment, **5 of 6 seasonal pairs differ significantly**, revealing a clean three-tier structure: Summer peaks, **Spring and Fall form a statistically comparable shoulder tier (`p_Holm = 0.0908`)**, and Winter drops steeply. As always, these are observational associations — statistical significance does not establish causation."

---

### Slide 6 — Machine Learning and Model Evaluation (~1:20)

**What to emphasize visually:** Start with the top four KPI cards (`MAE 47.58`, `RMSE 70.87`, `R² 0.8940`, and separate `5-Fold TS-CV 74.11 ± 11.73`), explain the chronological split and leakage controls on the left, then gesture to `model_comparison.png` and `actual_vs_predicted.png` on the right.

**Speaking Script:**
> "Moving to machine learning, our goal is to predict hourly system demand (`cnt`) using only **12 known calendar and weather predictors** — strictly excluding `casual`, `registered`, `instant`, and raw timestamps to prevent target leakage.
>
> Because bike-sharing demand is time-ordered and grew 65% in 2012, random train/test splits would leak future conditions backward. Instead, we used a strict **chronological holdout split at September 1, 2012**: training on **14,491 hours** from January 2011 through August 2012 and testing on **2,888 unseen future hours** from September through December 2012 — complemented by a separate **5-fold expanding-window `TimeSeriesSplit`** cross-validation benchmark.
>
> Across all four models — our hour-by-working-day empirical baseline, Linear Regression, Random Forest, and **Gradient Boosting with One-Hot Encoding** — Gradient Boosting won on every metric. On the chronological holdout, it achieved **MAE of 47.58**, **RMSE of 70.87**, and **R² of 0.8940**, cutting baseline MAE by **49.8%** and baseline RMSE by **48.8%**. It also delivered the strongest 5-fold TimeSeriesSplit CV (**RMSE `74.11 ± 11.73`**, **R² `0.768`**) and tighter generalization than Random Forest.
>
> As shown in the **bottom-right plot**, predicted demand tracks the actual 10-day September hourly rhythm closely, while residual analysis transparently flagged a modest `+23.23/hr` under-prediction drift driven by late-2012 ridership growth."

---

### Slide 7 — CycleSense Interactive Dashboard (~1:00)

**What to emphasize visually:** Walk briefly down the left 8-page menu, highlight the teal "Practical Functionality & QA Verified" box, and gesture to the 2×2 grid of real live-Chrome dashboard screenshots on the right (`Executive Overview`, `Demand Analytics`, `Demand Prediction`, and `Model Performance`).

**Speaking Script:**
> "To make these analytics and forecasts accessible to non-technical stakeholders, we built **CycleSense**, an eight-page Streamlit and Plotly web application backed directly by our cleaned datasets and serialized `bike_model.joblib` pipeline.
>
> On the left, the eight pages guide users from Executive Overview, Demand Analytics, Customer Insights, and Weather Impact through interactive Demand Prediction, Model Performance diagnostics, Business Recommendations, and project documentation.
>
> Three engineering details set this dashboard apart. First, on **Demand Analytics**, we built an explicit **aggregation safeguard**: whenever hour or weather filters remove part of a calendar day, the dashboard automatically switches from Complete-Day Totals to clearly labeled Filtered-Hour Aggregates so partial days are never misrepresented as full-day totals. Second, **Demand Prediction** lets planners adjust all 12 calendar and weather inputs with real-time consistency warnings and automatic **What-If sensitivity charts** across weather scenarios and ±3/±6 °C temperature shifts. Third, all eight pages were **live-audited in Chrome** across desktop and tablet viewports (`1440×900`, `1280×800`, `820×1024`) with zero horizontal overflow and ~4× faster cached switching."

---

### Slide 8 — Conclusions, Recommendations and Future Scope (~1:05)

**What to emphasize visually:** Move left-to-right across the three structured columns: **System-Wide Operational Planning**, **Current Limitations & Honest Scope**, and **Future Scope & Stage 5.1 Experimental Lag-Model Research**, closing on the dark teal summary banner at the bottom.

**Speaking Script:**
> "To wrap up, our verified findings translate into five system-wide planning priorities: front-loading fleet readiness before **07:00 and 16:00** on weekdays while scheduling routine servicing in the **01:00–05:00** overnight trough; shifting weekend availability to the **10:00–17:00** midday plateau; scaling capacity across **May through October** while treating Spring and Fall as a shared shoulder tier and concentrating major overhauls in **December through February**; protecting weekday and light-rain reliability for core registered commuters while targeting weekend casual-to-member conversion; and using our hourly forecast model to plan next-day weather-aware staffing.
>
> We also state our limitations transparently: this is a 2011–2012 historical system-wide dataset without station coordinates, live weather feeds, or event calendars, and static calendar/weather models under-predict rapid ridership growth without periodic retraining.
>
> Looking ahead, we conducted a controlled **Stage 5.1 follow-up experiment** testing causal lag features (`t-1h` through `t-168h`). Under a **rolling 1-hour-ahead** inference contract that uses observed prior hourly counts, an experimental Gradient Boosting model lowered holdout RMSE from `70.87` to **`45.07`** (`R² = 0.9571`). Crucially, this remains **experimental only** — it is **not** the production dashboard model because live scenario inputs don't include recent realized demand, and because multiple experimental variants were compared on the Sep–Dec 2012 window, that holdout is not an untouched blind test set.
>
> Taken together, CycleSense demonstrates a complete, reproducible, and rigorously validated data science workflow — from raw mobility records to interactive decision support. Thank you, and I'd be happy to take your questions."

---

## Likely Evaluator Q&A (Technical & Business Defense)

### Q1. Why did you use a chronological split (`2012-09-01`) instead of a standard random 80/20 split?
**Answer:** Bike-sharing demand is a time series with strong serial autocorrelation (daily lag-1 `r = 0.849`) and `+64.88%` growth between 2011 and 2012. A random split lets a tree model peek at adjacent hours (`t-1` and `t+1`) from the exact same day and weather event, inflating accuracy unrealistically. Holding out September–December 2012 (`2,888` future hours) tests true forward generalization across unseen months, including late-2012 growth and Hurricane Sandy.

### Q2. Why didn't you fill the 165 missing hourly timestamps with zeros?
**Answer:** In the UCI `hour.csv` file, `165` hourly slots (`0.94%`) are absent across `76` dates — mostly overnight (`59.4%` between `02:00` and `05:00`) plus a `36`-hour outage during Hurricane Sandy (`2012-10-29`–`30`). Without operational logs confirming whether bikes were genuinely unused versus the system or logger being offline, imputing zeros would fabricate unverified observations, bias hourly averages downward, and contaminate lag features. Keeping observed timestamps intact and explicitly documenting the gaps is methodologically safer.

### Q3. How can working days and non-working days show no statistical difference in total daily rentals (`p = 0.1186`) when the hourly charts look completely different?
**Answer:** Two reasons work together. First, at the **daily aggregate** level, opposing customer segments cancel out: registered commuters add roughly `+1,019/day` on workdays (`δ = +0.380`), while casual leisure riders add roughly `+765/day` (`2.26×`) on weekends and holidays (`δ = -0.515`). Second, at the **hourly** level, the timing distribution is totally different — bimodal `08:00`/`17:00` commuter spikes vs. a `13:00` midday plateau — even though the 24-hour area under both curves is fairly close.

### Q4. Doesn't strong autocorrelation (`r₁ = 0.849`) violate the independence assumption of Mann–Whitney U and Kruskal–Wallis tests?
**Answer:** Yes — and we explicitly audit and disclose that in `reports/statistical_analysis_report.md`. Positive serial autocorrelation reduces the effective sample size and makes raw p-values anti-conservative (too small). That is exactly why we never rely on p-values alone: we report non-parametric **effect sizes** (**Cliff's δ** and **η²_H**), Holm-adjusted pairwise checks, and plain-language magnitude comparisons (such as `2.26×` casual weekend demand and `2.17×` summer-vs-winter volume) so conclusions rest on practical magnitude, not inflated significance.

### Q5. In your 5-fold TimeSeriesSplit CV, why did the simple `hr × workingday` baseline beat Gradient Boosting on Fold 3 (`RMSE 63.15` vs. `77.44`)?
**Answer:** We audited Fold 3 specifically in Stage 5.1. Fold 3 spans the **2011 → early-2012 regime transition**, where training data contained almost exclusively 2011 observations (`yr = 0`) while validation entered higher-demand 2012 (`yr = 1`). Tree models trained primarily on `yr = 0` had limited exposure to the `yr = 1` growth level and interacted with mild winter/spring 2012 temperatures differently than in 2011. Across all 5 folds combined, however, Gradient Boosting still beat the baseline substantially (`74.11 ± 11.73` vs. `120.22 ± 39.00`).

### Q6. Why didn't you replace the production dashboard model (`RMSE 70.87`) with your Stage 5.1 lag-feature Gradient Boosting model (`RMSE 45.07`, `R² 0.9571`)?
**Answer:** Because the two models serve **different inference contracts**. The production model predicts demand for any hypothetical future date, hour, and weather scenario using **only calendar and weather inputs** — which is what interactive What-If planning in the Streamlit dashboard requires. The Stage 5.1 lag model requires **actual realized historical demand** (`t-1h`, `t-2h`, `t-24h`, `t-168h`), making it valid only for rolling 1-hour-ahead operational forecasting where live telemetry exists. Additionally, because multiple experimental candidates were evaluated on the Sep–Dec 2012 holdout, we keep it cleanly isolated in `models/experimental/` rather than silently overwriting the frozen production benchmark.

### Q7. Why did `yr` show `0.00` permutation importance on the Sep–Dec 2012 holdout test set?
**Answer:** Every single row in the Sep–Dec 2012 chronological holdout has `yr = 1` (constant `2012`). Permuting a constant column produces zero change in predictions, so test-set permutation importance is mathematically `0.00` — even though `yr` is a major driver of the `+64.88%` 2011-to-2012 level shift in the training set (`yr` impurity importance is ~`11.7%`).

### Q8. Can CycleSense predict bike shortages at specific stations in Washington, D.C.?
**Answer:** No, and we explicitly guard against that overclaim on Slides 2, 7, and 8. The UCI dataset aggregates Capital Bikeshare trips into system-wide totals without station IDs, dock capacities, or geographic coordinates. Extending CycleSense to station-level rebalancing is our #1 future roadmap item once station-level trip logs and real-time GBFS dock feeds are integrated.

### Q9. How does the dashboard prevent misleading charts when a user filters by weather or hours?
**Answer:** In `src/dashboard_utils.py`, we compute an explicit aggregation mode (`complete_day` vs. `filtered_hours`) whenever filters are applied on the Demand Analytics page. If only whole-calendar filters (such as year, season, or day type) are active, daily totals reflect true complete-day sums; as soon as weather conditions or hour ranges exclude part of a calendar day, the dashboard automatically switches titles, axis labels, KPIs, and banners to **Filtered-Hour Aggregates** (e.g., matching-hour sums and averages) — verified by 7 automated unit and UI tests.

### Q10. What are the licensing terms for sharing or reusing CycleSense?
**Answer:** The underlying **UCI Bike Sharing Dataset** (Fanaee-T & Gama, 2013; DOI `10.24432/C5W894`) is distributed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**, which requires attribution and applies strictly to the dataset. The CycleSense source code, notebooks, reports, and dashboard application are governed separately under the project's own repository code license.
