# Late Delivery Analytics — What Makes an Order Late?

An operations analytics project on **96,470 real delivered orders** from the
Olist Brazilian e-commerce marketplace (2016–2018).

**Business question:** What makes an order arrive late, and what can the
business change to reduce late deliveries and their cost?

**Target:** `late = 1` when the customer receives the order after the estimated
delivery date. The overall late rate is **6.77%** (6,534 orders).

The project combines operations analysis (where the time goes, which lanes
fail, what late orders cost in reviews) with a purchase-time risk model
that uses only information known when the order is placed.

## Key results

| Finding | Number |
|---|---|
| Orders analysed | 96,470 delivered orders, 2016-09 to 2018-08 |
| Late orders | 6,534 (6.77%) |
| Promise vs reality | Mean promised 23.7 days, mean actual 12.6 days; 90% arrive over 1 day early |
| Late rate when seller hands the parcel to the carrier **before** the shipping limit | 5.4% (n = 87,758) |
| Late rate when seller hands over **after** the shipping limit | **20.8%** (n = 8,711) |
| Main stage difference (late vs on-time) | Carrier transit 27.9 vs 8.0 days; seller handling 5.6 vs 2.7 days |
| Review score when late vs on time | 2.27 vs 4.29; 53.7% vs 6.6% are 1-star |
| Worst months | 2018-03 (19.0%), 2018-02 (14.1%), 2017-11 (12.4%, Black Friday) |
| Worst states (min 500 orders) | MA 17.4%, CE 13.8%, BA 12.2%, RJ 12.1% vs SP 4.5% |
| Late rate by distance | 4.6% (0–250 km) to 12.1% (2,000–3,000 km) |

**Risk model (tuned LightGBM, trained on purchases before 2018-04-01, tested
on the next 5 months = 32,150 orders, base late rate 4.42%):**

| Threshold | Precision | Recall | F1 | Flagged | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| 0.50 (default) | 0.234 | 0.016 | 0.029 | 0.3% | 0.704 | 0.101 |
| 0.24 (best F1) | 0.120 | 0.221 | 0.155 | 8.2% | 0.704 | 0.101 |
| 0.30 (lowest expected cost) | 0.140 | 0.127 | 0.133 | 4.0% | 0.704 | 0.101 |

- PR-AUC 0.101 is **2.3× the 4.4% base rate**. ROC-AUC 0.704.
- Ranking: the top 10% riskiest orders contain **25%** of all late orders;
  the top 20% contain **42%**.
- Time drift is real: the same model on a random 80/20 split scores
  ROC-AUC 0.799 and PR-AUC 0.265. The forward split is the honest number.
- Class weighting (`scale_pos_weight`) did **not** improve ranking quality.
  Choose a threshold instead.
- Expected-cost savings under the illustrative assumptions are small
  (~1% of late cost per 1,000 orders) because few orders pass the cost
  break-even risk of 0.30. The bigger win is operational: fix seller
  handover and long-haul transit.

Full details, tables and figures are in [`REPORT.md`](REPORT.md).

## Dataset

**Brazilian E-Commerce Public Dataset by Olist** (Kaggle, CC BY-NC-SA 4.0) —
real, anonymised orders from a Brazilian marketplace, 99,441 orders,
9 tables. It is not a Kaggle competition dataset and has no public leaderboard.

- Page: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
- Anonymous download (no login):
  `curl -L -o olist.zip https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce`

The raw data (121 MB) and cleaned parquet are **not in git**.

### Get the data

```bash
mkdir -p data/olist
curl -L -o olist.zip https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce
unzip -o olist.zip -d data/olist
rm olist.zip
```

This must produce these 9 files in `data/olist/`:
`olist_orders_dataset.csv`, `olist_order_items_dataset.csv`,
`olist_customers_dataset.csv`, `olist_products_dataset.csv`,
`olist_sellers_dataset.csv`, `olist_order_payments_dataset.csv`,
`olist_order_reviews_dataset.csv`, `olist_geolocation_dataset.csv`,
`product_category_name_translation.csv`.

## Project structure

```
late-delivery-analytics/
├── README.md, REPORT.md, requirements.txt, run_all.py, .gitignore
├── src/
│   ├── common.py          paths, feature lists, time split, matrices
│   ├── 01_prepare.py      validate raw tables, build order-level table
│   ├── 02_eda.py          operations analysis, figures fig01–fig10
│   ├── 03_models.py       compare models, imbalance study, tune, thresholds
│   └── 04_interpret.py    permutation, SHAP, ROC/PR, capture curve (fig11–fig18)
├── data/                  NOT in git (raw CSVs + cleaned parquet)
├── models/
│   └── late_delivery_lgbm.joblib   (3.3 MB, in git)
└── reports/
    ├── validation.json, eda_stats.json
    ├── model_results.json, model_comparison.csv, imbalance_results.csv
    ├── interpretation.json, permutation_importance.csv
    ├── run_all_log.txt
    └── figures/fig01..fig18.png
```

## How to run

Needs Python 3.12+ and the packages in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python run_all.py
```

The full run takes about 4 minutes on a laptop. You can also run the four
scripts in `src/` one by one, in order.

| Step | Script | Time | Output |
|---|---|---|---|
| 1 | `src/01_prepare.py` | ~15 s | `data/clean/orders.parquet`, `reports/validation.json` |
| 2 | `src/02_eda.py` | ~10 s | `reports/eda_stats.json`, `fig01`–`fig10` |
| 3 | `src/03_models.py` | ~2.5 min | `models/late_delivery_lgbm.joblib`, `model_results.json`, `model_comparison.csv`, `imbalance_results.csv` |
| 4 | `src/04_interpret.py` | ~1 min | `interpretation.json`, `permutation_importance.csv`, `fig11`–`fig18` |

## Method notes

- **Target**: `late = 1` if delivered date (day) > estimated delivery date (day).
- **No leakage**: only fields known at purchase are model features — promise
  window, shipping limit, distance, price, freight, weight/volume, item counts,
  calendar fields, customer/seller state, category, payment type. Approval,
  carrier handover, delivery and review timestamps are never features.
- **Split**: time-based. Train = purchases before 2018-04-01 (64,320 orders,
  7.95% late), test = 2018-04-01 to 2018-08-29 (32,150 orders, 4.42% late).
- **Models compared**: Dummy, Logistic Regression, Random Forest,
  HistGradientBoosting, LightGBM base, Tuned LightGBM.
- **Tuning**: random search over 12 LightGBM configs, 3-fold stratified CV on
  train, metric = PR-AUC (average precision).
- **Threshold analysis**: F1-optimal threshold and a business cost model
  (late order costs $25, proactive intervention costs $3, intervention saves
  40% of would-be late orders). Assumptions are easy to change in
  `src/common.py`.
- **Metrics**: ROC-AUC, PR-AUC (average precision), precision, recall, F1,
  accuracy, Brier score, capture rate, expected cost.

## Limitations

- Data covers one marketplace in 2016–2018. The late rate changed sharply over
  time (2018-02/03 spike, then 4.4% in the test months), so forward performance
  is much lower than the in-period CV score. Re-check the calibration and
  threshold before real use.
- No weather, carrier identity, route/network, holiday calendar, stock status
  or seller history exists in the data. These likely explain much of the
  remaining late risk.
- The cost figures are illustrative, not from the company's accounts.
- Cancelled and unavailable orders (1,234) are excluded because they have no
  delivery timestamp.
- A few timing anomalies exist in the raw data (1,350 orders where the carrier
  scan is before the approval time); they are flagged in `validation.json` and
  excluded only from stage averages.
