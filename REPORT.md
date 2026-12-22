# Late Delivery Analytics — Report

**Question:** What makes an order arrive late, and what can the business change?

**Short answer:** Late deliveries are rare (6.77%) but expensive for customer
satisfaction. Most late orders are late because of **carrier transit times**
(27.9 days vs 8.0 days for on-time orders) and because **sellers hand parcels
to the carrier after the shipping limit** (late rate 20.8% vs 5.4%). Remote
states and long distances fail much more. A purchase-time risk model ranks
risk usefully (PR-AUC 2.3× base rate, ROC-AUC 0.704), but forward-in-time
performance is modest because the late rate fell from 7.95% to 4.42% between
training and test periods.

---

## 1. Data and validation

**Source:** Brazilian E-Commerce Public Dataset by Olist (Kaggle), 9 CSV tables,
real anonymised orders from 2016-09 to 2018-08.

| Check | Result |
|---|---|
| Raw orders | 99,441 |
| Status counts | delivered 96,478; shipped 1,107; canceled 625; unavailable 609; invoiced 314; processing 301; created 5; approved 2 |
| Delivered orders missing a delivery timestamp | 8 (dropped) |
| Final orders analysed | **96,470** |
| Duplicate order IDs | 0 |
| Delivered before purchase / estimate before purchase | 0 / 0 |
| Late orders | **6,534 (6.77%)** |
| Missing approval timestamp / carrier timestamp | 14 / 1 |
| Negative handling time (carrier scan before approval) | 1,350 (timing anomaly, excluded from stage averages only) |
| Negative transit time | 23 |
| Missing distance (zip not in geolocation table) | 477 |
| Missing review score | 646 |
| Orders with unknown category | 1,362 |
| Train rows (purchase < 2018-04-01) | 64,320 (late rate 7.95%) |
| Test rows (2018-04-01 to 2018-08-29) | 32,150 (late rate 4.42%) |

**Target definition:** `late = 1` when the delivered date (day) is after the
estimated delivery date (day). Median delivery is **7 days late** among late
orders; mean is 10.6 days; 43.8% of late orders are more than 7 days late.

**Promise vs reality:** orders arrive on average 11.2 days **before** the
estimate (23.7 promised days vs 12.6 actual days). 90.4% arrive more than one
day early. The estimate is conservative, which hides risk in short windows.

---

## 2. Exploratory findings

All numbers are in `reports/eda_stats.json`; figures are in `reports/figures/`.

### 2.1 Timing: month matters a lot

![Late rate by month](reports/figures/fig01_late_rate_by_month.png)

| Month | Orders | Late rate |
|---|---|---|
| 2017-11 (Black Friday) | 7,288 | 12.4% |
| 2018-02 | 6,555 | 14.1% |
| **2018-03** | 7,003 | **19.0%** |
| 2018-04 | 6,798 | 4.5% |
| **2018-06** | 6,096 | **1.2%** |
| 2018-08 | 6,351 | 6.2% |

Late rate swings from 1.2% to 19.0% across months. The Feb–Mar 2018 spike
and its sudden drop in April drive most of the time drift between train and
test.

### 2.2 Promise window: short promises fail more

![Promise vs actual](reports/figures/fig02_promised_vs_actual_days.png)

| Promised window | Orders | Late rate |
|---|---|---|
| ≤ 7 days | 1,260 | **16.9%** |
| 8–14 days | 10,742 | 5.0% |
| 15–21 days | 23,304 | 7.4% |
| 22–28 days | 34,847 | 7.6% |
| 29–35 days | 17,739 | 6.3% |
| 36+ days | 8,342 | **3.6%** |

A promise under 8 days is the single strongest warning sign: 16.9% late,
almost 2.5× the average.

### 2.3 Geography and distance

![Late rate by state](reports/figures/fig04_late_rate_by_state.png)

| State (min 500 orders) | Orders | Late rate |
|---|---|---|
| MA | 717 | 17.4% |
| CE | 1,279 | 13.8% |
| BA | 3,256 | 12.2% |
| RJ | 12,350 | 12.1% |
| PA | 946 | 11.2% |
| PR | 4,923 | 4.0% |
| SP | 40,494 | 4.5% |
| MG | 11,354 | 4.6% |

Distance shows a steady climb:

| Seller → customer distance | Orders | Late rate |
|---|---|---|
| 0–250 km | 27,272 | 4.6% |
| 251–500 km | 27,598 | 6.5% |
| 501–1,000 km | 25,746 | 7.1% |
| 1,000–1,500 km | 6,577 | 8.9% |
| 1,500–2,000 km | 3,161 | 11.0% |
| 2,000–3,000 km | 5,478 | 12.1% |

> **Interview point:** the worst state rates follow distance from the
> São Paulo seller cluster. RJ is close in km but has 12.1% late — a
> lane-specific problem that distance alone does not explain.

### 2.4 Product category, day and hour

![Late rate by category](reports/figures/fig06_late_rate_by_category.png)

Category changes late rate little (top 12 range 5.4%–7.5%; worst
`bed_bath_table` 7.5%, best `housewares` 5.4%). Purchase day and hour also
matter little: Monday 7.4% vs Sunday 6.2%; hour range 6.1%–7.5%. These are
not levers.

### 2.5 Where the time goes (stage decomposition)

![Stage decomposition](reports/figures/fig08_stage_decomposition.png)

Using orders with valid timestamps (excluding 1,388 timing anomalies):

| Stage | On-time orders (n = 88,573) | Late orders (n = 6,509) |
|---|---|---|
| Purchase → approval | 0.39 days | 0.50 days |
| **Approval → carrier (seller handling)** | **2.65 days** | **5.57 days** |
| **Carrier → customer (transit)** | **8.00 days** | **27.88 days** |
| Total actual | 11.05 days | 33.95 days |
| Mean promised window | 23.83 days | 22.64 days |

**Seller handover to carrier is the clearest controllable lever:**

| Seller handover vs shipping limit | Orders | Late rate |
|---|---|---|
| Met the shipping limit | 87,758 | **5.4%** |
| Missed the shipping limit | 8,711 | **20.8%** |

27.9% of late orders were handed to the carrier after the seller's shipping
limit, vs 7.8% of on-time orders. The handover deadline is already recorded in
the data, so an alert when a seller passes it is a simple intervention.

### 2.6 Cost to the customer: reviews

![Review score](reports/figures/fig09_review_score_by_lateness.png)

| | On time | Late |
|---|---|---|
| Mean review score (1–5) | 4.29 | **2.27** |
| Share of 1-star reviews | 6.6% | **53.7%** |

A late order is about 8× more likely to get a 1-star review. Late orders are
only 6.77% of the reviewed orders, but they produce about 37% of all 1-star
reviews.

---

## 3. Model

### 3.1 Setup

- **Split:** time-based. Train = orders purchased before 2018-04-01 (64,320,
  7.95% late); test = 2018-04-01 to 2018-08-29 (32,150, 4.42% late). This
  mirrors real use: predict a future order from past data.
- **Features (21, known at purchase only):**
  - numeric: `promised_days`, `handling_limit_days`, `distance_km`, `n_items`,
    `n_sellers`, `n_categories`, `total_price`, `total_freight`,
    `freight_ratio`, `weight_kg`, `volume_cm3`, `max_installments`,
    `purchase_month`, `purchase_dow`, `purchase_hour`, `is_weekend`,
    `same_state_flag`
  - categorical: `customer_state` (27 values), `seller_state` (22),
    `main_category` (73), `payment_type` (5)
- **Leakage guard:** delivery, carrier handover, approval and review
  timestamps are excluded. `handling_limit_days` is set by the seller at
  purchase, so it is allowed.
- **Class imbalance:** 6.77% overall; handled by threshold choice and tested
  with `scale_pos_weight`.

### 3.2 Model comparison (test set, threshold 0.50)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | Train time |
|---|---|---|---|---|---|---|---|---|
| Dummy (base rate) | 0.9558 | 0.000 | 0.000 | 0.000 | 0.500 | 0.044 | 0.0435 | — |
| Logistic Regression (balanced) | 0.6117 | 0.080 | 0.743 | 0.145 | 0.727 | 0.101 | 0.2389 | 0.1 s |
| Random Forest (300 trees) | 0.9558 | 0.000 | 0.000 | 0.000 | 0.717 | 0.100 | 0.0518 | 13.0 s |
| HistGradientBoosting | 0.9558 | 1.000 | 0.001 | 0.001 | 0.716 | 0.104 | 0.0412 | 1.8 s |
| LightGBM (base) | 0.9557 | 0.250 | 0.001 | 0.003 | 0.712 | 0.101 | 0.0414 | 2.0 s |
| **Tuned LightGBM** | 0.9542 | 0.234 | 0.016 | 0.029 | 0.704 | 0.101 | 0.0487 | 4.5 s |

Read this table with care:

- **Accuracy is misleading** (95.6% = predict "never late"). PR-AUC and
  ROC-AUC are the honest measures.
- All models have **similar ranking quality** (PR-AUC 0.100–0.104, ROC-AUC
  0.70–0.73). Logistic Regression is competitive because the strongest signal
  (`promised_days`, distance, shipping limit) is close to linear.
- Metrics at the default 0.50 threshold look terrible for every model.
  That is a **calibration issue, not a ranking issue**: probabilities are
  trained on a 7.95% base rate and applied to a 4.42% period, so few scores
  pass 0.50. Section 3.4 fixes the threshold.

### 3.3 Class imbalance study

LightGBM base model, varying `scale_pos_weight`:

| `scale_pos_weight` | ROC-AUC | PR-AUC | F1 at 0.50 | Best-F1 threshold | Precision @ best F1 | Recall @ best F1 | F1 @ best F1 |
|---|---|---|---|---|---|---|---|
| 1 | 0.712 | 0.101 | 0.003 | 0.095 | 0.114 | 0.326 | 0.169 |
| 2 | 0.710 | 0.101 | 0.007 | 0.143 | 0.108 | 0.386 | 0.168 |
| 4 | 0.704 | 0.106 | 0.108 | 0.309 | 0.122 | 0.220 | 0.157 |
| 8 | 0.689 | 0.102 | 0.142 | 0.334 | 0.097 | 0.389 | 0.156 |

**Conclusion:** class weights move scores up but do **not** improve ranking.
The best F1 stays around 0.16–0.17. Handle imbalance with a threshold, not
with weights.

### 3.4 Tuning

Random search, 12 configs, 3-fold stratified CV on train, scoring PR-AUC.
Best CV PR-AUC **0.290 ± 0.007**:

```json
{"n_estimators": 500, "learning_rate": 0.02, "num_leaves": 63,
 "min_child_samples": 40, "subsample": 0.8, "colsample_bytree": 0.8,
 "reg_lambda": 1.0, "scale_pos_weight": 3}
```

**Random-split check:** the same base LightGBM config on a random 80/20 split
scores ROC-AUC 0.799 and PR-AUC 0.265. On the forward time split the tuned
model scores 0.704 / 0.101. The gap is **time drift**, not overfitting:
within a period the model ranks well; across the Feb–Mar 2018 spike and the
April drop it loses sharpness.

### 3.5 Threshold and business cost

![Threshold analysis](reports/figures/fig17_threshold_analysis.png)

Cost assumptions (easy to change in `src/common.py`): late order costs **$25**
(refund, support, goodwill); a proactive intervention (priority handling or
message) costs **$3** and prevents **40%** of would-be late orders. An order
is worth intervening on when risk > 3 / (0.4 × 25) = **0.30**.

| Threshold | Precision | Recall | F1 | Flagged share | TP | FP | FN | Expected cost / 1,000 orders |
|---|---|---|---|---|---|---|---|---|
| 0.50 | 0.234 | 0.0155 | 0.029 | 0.3% | 22 | 72 | 1,399 | $2,881.90 |
| **0.24 (best F1)** | 0.120 | 0.221 | **0.155** | 8.2% | 314 | 2,307 | 1,107 | $2,873.30 |
| **0.30 (lowest expected cost)** | 0.140 | 0.127 | 0.133 | 4.0% | 180 | 1,108 | 1,241 | **$2,859.30** |
| No action | — | — | — | — | — | — | — | $2,889.40 |
| Flag every order | — | — | — | 100% | — | — | — | $4,733.60 |

- Best F1 is 0.155 at threshold **0.24**. Best expected cost is $2,859 per
  1,000 orders at threshold **0.30**, saving **$30 per 1,000 orders (1.0%)**
  versus no action.
- Honest reading: under these assumptions the model saves little money.
  Only 4% of orders have risk above 0.30 in the test period because the base
  rate dropped. The value of the model is **ranking** (see 3.7), and the value
  of the analysis is **operational** (see section 4).
- If the base rate returns to ~8%, more orders cross 0.30 and the savings
  grow. Recalibrate on recent orders before use.

### 3.6 Interpretation

![Gain importance](reports/figures/fig13_feature_importance_gain.png)
![Permutation importance](reports/figures/fig14_permutation_importance.png)
![SHAP summary](reports/figures/fig15_shap_summary.png)

| Feature | Gain | Permutation PR-AUC drop | Mean abs SHAP | Meaning |
|---|---|---|---|---|
| `promised_days` | 89,381 | **0.0385** | 0.516 | Shorter promise → much higher risk |
| `purchase_month` | **126,097** | 0.0062 | 0.513 | Captures the 2017-11, 2018-02/03 spikes |
| `customer_state` | 83,043 | 0.0108 | 0.194 | Remote states fail more |
| `distance_km` | 78,670 | **0.0190** | 0.190 | Further seller → higher risk |
| `handling_limit_days` | 50,259 | **0.0116** | 0.117 | Short seller ship deadline → higher risk |
| `total_freight` | 44,722 | 0.0075 | 0.170 | Proxy for size and distance |
| `same_state_flag` | 21,907 | 0.0055 | 0.113 | Same-state orders are safer |
| `seller_state` | 22,099 | 0.0013 | 0.095 | Weak once customer state is known |
| `purchase_hour` / `purchase_dow` | 17,904 / 10,803 | ~0.000 | 0.025 / 0.024 | Little effect |
| `main_category`, `n_items`, `price`, `installments` | low | ~0.001 | < 0.07 | Little effect |

Gain ranks `purchase_month` first because it splits the time spikes;
permutation importance on the test period ranks `promised_days`, `distance_km`,
`handling_limit_days` and `customer_state` highest, which is the honest view
for future orders. `purchase_month` helps in-sample and can hurt when the year
changes — a reason to retrain often or drop it.

### 3.7 Ranking: capture curve

![Capture curve](reports/figures/fig18_capture_curve.png)

| Share of orders flagged (highest risk first) | Share of late orders captured | Lift vs random |
|---|---|---|
| Top 5% (1,608 orders) | 15.5% | 3.1× |
| Top 10% (3,215 orders) | 25.0% | 2.5× |
| Top 20% (6,430 orders) | 41.7% | 2.1× |

For operations teams this is the most useful output: a daily worklist of the
riskiest orders. Flagging the top 10% finds a quarter of all late orders,
compared with 10% for a random list.

---

## 4. Insights and recommendations

1. **Enforce the seller handover deadline.** Late rate is 20.8% when the seller
   misses the shipping limit vs 5.4% when the seller meets it. A system alert
   (or a seller scorecard) when a parcel passes the shipping limit is the
   cheapest lever in the data. Actions: daily list of overdue handovers,
   re-prioritise those parcels in the carrier pickup, warn the customer early.
2. **Fix the promise by lane, not by a fixed buffer.** The average promise is
   11 days longer than the average delivery, so most orders arrive early. But
   promises of ≤ 7 days are late 16.9% of the time. Use lane-level (state,
   distance) historical percentiles for the estimate instead of one padding.
3. **Protect long-haul and remote lanes.** Late orders spend 27.9 days in
   transit vs 8.0 days for on-time orders. RJ (12.1% late, 12k orders) and
   BA, CE, MA are the problem lanes. Review carrier service levels there,
   build earlier hand-off cutoffs for those routes, and consider local
   fulfilment.
4. **Act on reviews.** Late orders average 2.27 stars and 53.7% are 1-star.
   Send a proactive update and apology when a parcel passes its estimate,
   before the customer complains.
5. **Use the model as a risk list, not a yes/no gate.** Rank orders at
   purchase and flag the top slice (5–10%). Re-tune the threshold on the last
   4–8 weeks of data, because the base rate moved from 7.95% to 4.42%.
   Do not assume the expected-cost saving until the cost numbers are validated
   with finance.

---

## 5. Limits and next steps

- **Time drift.** The late rate fell sharply after March 2018; forward
  PR-AUC is 0.101 vs 0.265 on a random split. Retrain on a rolling window,
  monitor the late rate, and recalibrate the threshold.
- **Missing drivers.** No weather, carrier identity, route, holidays, stock
  status or seller processing history. Adding carrier and lane history should
  raise PR-AUC the most.
- **Cost model is illustrative.** $25 late cost, $3 intervention and 40%
  effectiveness are guesses. Replace them with finance numbers and test one
  intervention on a randomised slice.
- **Scope.** Only delivered orders are modelled; 1,234 cancelled or
  unavailable orders have no delivery time and are excluded.
- **Data anomalies.** 1,350 orders have a carrier scan before the approval
  timestamp; they are kept in the model (as raw timing) but excluded from
  stage averages. `validation.json` lists all checks.
- **Baseline model is close.** Logistic Regression gives similar PR-AUC and
  slightly higher ROC-AUC on the test period. For a simpler production
  pipeline, a regularised logistic model with `promised_days`, distance,
  state and shipping limit is a good baseline; the tree model adds
  non-linear interactions.

---

## 6. Project files and reproduction

```
late-delivery-analytics/
├── README.md, REPORT.md, requirements.txt, run_all.py, .gitignore
├── src/common.py, src/01_prepare.py, src/02_eda.py, src/03_models.py, src/04_interpret.py
├── data/        raw Olist CSVs and clean parquet (not in git — see README.md)
├── models/      late_delivery_lgbm.joblib
└── reports/     validation.json, eda_stats.json, model_results.json,
                 model_comparison.csv, imbalance_results.csv,
                 interpretation.json, permutation_importance.csv,
                 run_all_log.txt, figures/fig01..fig18.png
```

Run order (or just `python run_all.py`):

1. `python src/01_prepare.py` — build `data/clean/orders.parquet`
2. `python src/02_eda.py` — EDA stats and fig01–fig10
3. `python src/03_models.py` — model comparison, tuning, thresholds
4. `python src/04_interpret.py` — permutation, SHAP and final figures

---

## 7. One-paragraph summary (for interviews)

"I analysed 96,470 real e-commerce orders to find what drives late deliveries.
Late orders are 6.8% of volume but get 2.3 stars on average vs 4.3, and over
half of them get a 1-star review. Most lateness comes from carrier transit
(28 vs 8 days) and from sellers missing the handover deadline — those parcels
are late 20.8% of the time vs 5.4%. I built a purchase-time risk model using
only pre-purchase information. I used a time-based split on purpose: the same
model scores ROC-AUC 0.80 on a random split, but only 0.70 forward in time
because the late rate dropped from 8% to 4.4%. I showed class weighting does
not help ranking, chose thresholds by F1 (0.155 at 0.24) and by expected cost,
and showed a top-10% risk list captures 25% of late orders. The main
recommendations are to enforce seller handover deadlines, build delivery
promises by lane, and add carrier and weather data next."
