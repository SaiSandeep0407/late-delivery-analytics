"""Step 3 - model comparison, imbalance study, LightGBM tuning and threshold analysis.

Writes:
  models/late_delivery_lgbm.joblib
  reports/model_results.json
  reports/model_comparison.csv
  reports/imbalance_results.csv
"""
import json
import time
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

import common
from common import (COST_INTERVENTION, COST_LATE, INTERVENTION_EFFECT, MODELS,
                    NUM_FEATURES, REPORTS, RANDOM_STATE, TARGET, load_orders, split_time)

warnings.filterwarnings("ignore")
RESULTS = {}


def evaluate(name, y_true, proba, threshold=0.5, extra=None):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    r = {
        "model": name,
        "threshold": round(float(threshold), 2),
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "f1": round(f1_score(y_true, pred), 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
        "brier": round(brier_score_loss(y_true, proba), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if extra:
        r.update(extra)
    print(f"[{name}] " + json.dumps({k: r[k] for k in (
        "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")}))
    return r


# =====================================================================
# A. Split and matrices
# =====================================================================
print("== Load ==")
t0 = time.time()
df = load_orders()
train, test = split_time(df)
y_tr = train[TARGET].astype(int).to_numpy()
y_te = test[TARGET].astype(int).to_numpy()
RESULTS["split"] = {
    "type": "time-based (train = purchases before 2018-04-01, test = 2018-04-01 to 2018-08-29)",
    "train_rows": int(len(train)), "test_rows": int(len(test)),
    "train_late_rate": round(float(y_tr.mean()), 4),
    "test_late_rate": round(float(y_te.mean()), 4),
    "train_late_orders": int(y_tr.sum()), "test_late_orders": int(y_te.sum()),
}
print("split:", RESULTS["split"], f"({time.time()-t0:.0f}s)")

Xtr, Xte, maps = common.make_tree_matrix(train, test)
Xtr_oh, Xte_oh, oh_names = common.make_onehot_matrices(train, test)
RESULTS["features"] = {
    "numeric": NUM_FEATURES,
    "categorical": {c: len(maps[c]["values"]) for c in maps},
    "n_features_tree": int(Xtr.shape[1]),
    "n_features_onehot": int(Xtr_oh.shape[1]),
    "leakage_guard": "Only information known at purchase time is used. Delivery, carrier, "
                     "review, approval and shipping-limit timestamps are excluded.",
}
Xtr_f = Xtr.fillna(-1)
Xte_f = Xte.fillna(-1)

# =====================================================================
# B. Model comparison
# =====================================================================
print("\n== Model comparison ==")
rows = []

# B1. Majority-class baseline
dummy = DummyClassifier(strategy="prior").fit(Xtr_f[[NUM_FEATURES[0]]], y_tr)
p = dummy.predict_proba(Xte_f[[NUM_FEATURES[0]]])[:, 1]
rows.append(evaluate("Dummy (base rate)", y_te, p))

# B2. Logistic regression
t0 = time.time()
lr = LogisticRegression(class_weight="balanced", max_iter=1000, C=1.0, solver="lbfgs", tol=1e-3)
lr.fit(Xtr_oh, y_tr)
p = lr.predict_proba(Xte_oh)[:, 1]
rows.append(evaluate("Logistic Regression (balanced)", y_te, p,
                     extra={"train_time_s": round(time.time() - t0, 1)}))

# B3. Random forest
t0 = time.time()
rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt",
                            class_weight="balanced_subsample", n_jobs=-1,
                            random_state=RANDOM_STATE)
rf.fit(Xtr_f, y_tr)
p = rf.predict_proba(Xte_f)[:, 1]
rows.append(evaluate("Random Forest (300 trees, balanced)", y_te, p,
                     extra={"train_time_s": round(time.time() - t0, 1)}))
del rf

# B4. Histogram gradient boosting
t0 = time.time()
hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                     random_state=RANDOM_STATE)
hgb.fit(Xtr_f, y_tr)
p = hgb.predict_proba(Xte_f)[:, 1]
rows.append(evaluate("HistGradientBoosting", y_te, p,
                     extra={"train_time_s": round(time.time() - t0, 1)}))

# B5. LightGBM (default, no class weight)
LGB_BASE = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.9,
                colsample_bytree=0.9, random_state=RANDOM_STATE, n_jobs=-1,
                verbose=-1, importance_type="gain")
t0 = time.time()
lgb0 = lgb.LGBMClassifier(**LGB_BASE).fit(Xtr, y_tr)
p = lgb0.predict_proba(Xte)[:, 1]
rows.append(evaluate("LightGBM (base)", y_te, p,
                     extra={"train_time_s": round(time.time() - t0, 1)}))

# =====================================================================
# C. Imbalance study (class weighting)
# =====================================================================
print("\n== Imbalance study ==")
imb_rows = []
for spw in [1, 2, 4, 8]:
    params = dict(LGB_BASE, scale_pos_weight=spw)
    m = lgb.LGBMClassifier(**params).fit(Xtr, y_tr)
    p = m.predict_proba(Xte)[:, 1]
    r = evaluate(f"LightGBM base, scale_pos_weight={spw}", y_te, p)
    prec, rec, thrs = precision_recall_curve(y_te, p)
    f1s = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    best_i = int(np.argmax(f1s[:-1]))
    best_thr = float(thrs[best_i])
    pb = (p >= best_thr).astype(int)
    p_best = round(float(precision_score(y_te, pb)), 4)
    r_best = round(float(recall_score(y_te, pb)), 4)
    f1_best = round(float(f1_score(y_te, pb)), 4)
    imb_rows.append({**{k: r[k] for k in ("model", "threshold", "precision", "recall", "f1", "roc_auc", "pr_auc")},
                     "best_f1_threshold": round(best_thr, 3),
                     "precision_at_best_f1": p_best,
                     "recall_at_best_f1": r_best,
                     "f1_at_best_f1": f1_best})
    print(f"   best-F1 thr {best_thr:.3f}: prec {p_best} rec {r_best} f1 {f1_best}")
pd.DataFrame(imb_rows).to_csv(REPORTS / "imbalance_results.csv", index=False)

# =====================================================================
# D. Tuning: random search over 12 LightGBM configs, 3-fold CV on train
# =====================================================================
print("\n== Tuning LightGBM ==")
rng = np.random.RandomState(RANDOM_STATE)
space = {
    "n_estimators": [300, 500, 700],
    "learning_rate": [0.02, 0.03, 0.05, 0.08],
    "num_leaves": [15, 31, 63, 127],
    "min_child_samples": [20, 40, 80, 150],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [0.0, 1.0, 5.0, 20.0],
    "scale_pos_weight": [1, 3, 5],
}
configs = []
seen = set()
while len(configs) < 12:
    cfg = {k: (v[rng.randint(len(v))]) for k, v in space.items()}
    cfg["n_estimators"] = int(cfg["n_estimators"])
    cfg["num_leaves"] = int(cfg["num_leaves"])
    cfg["min_child_samples"] = int(cfg["min_child_samples"])
    cfg["scale_pos_weight"] = int(cfg["scale_pos_weight"])
    key = json.dumps(cfg, sort_keys=True)
    if key in seen:
        continue
    seen.add(key)
    configs.append(cfg)

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
cv_results = []
for i, cfg in enumerate(configs, 1):
    t0 = time.time()
    m = lgb.LGBMClassifier(**cfg, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
                           importance_type="gain")
    scores = cross_val_score(m, Xtr, y_tr, cv=cv, scoring="average_precision", n_jobs=1)
    cv_results.append({"config": cfg, "cv_pr_auc_mean": round(float(scores.mean()), 5),
                       "cv_pr_auc_std": round(float(scores.std()), 5),
                       "fit_seconds": round(time.time() - t0, 1)})
    print(f"  config {i:2d}: CV PR-AUC {scores.mean():.4f} +/- {scores.std():.4f} "
          f"({time.time()-t0:.0f}s) {cfg}")

cv_results = sorted(cv_results, key=lambda r: r["cv_pr_auc_mean"], reverse=True)
best_cfg = cv_results[0]["config"]
RESULTS["tuning"] = {
    "method": "random search, 12 configs, 3-fold stratified CV, metric = PR-AUC (average precision)",
    "n_configs": len(cv_results),
    "best_config": best_cfg,
    "best_cv_pr_auc": cv_results[0]["cv_pr_auc_mean"],
    "top5": cv_results[:5],
}
print("best config:", best_cfg)

t0 = time.time()
final = lgb.LGBMClassifier(**best_cfg, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
                           importance_type="gain").fit(Xtr, y_tr)
p_final = final.predict_proba(Xte)[:, 1]
r_final = evaluate("Tuned LightGBM @0.50", y_te, p_final,
                   extra={"train_time_s": round(time.time() - t0, 1)})
rows.append({**r_final, "model": "Tuned LightGBM"})
comparison = pd.DataFrame(rows)[
    ["model", "threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
     "brier", "tn", "fp", "fn", "tp", "train_time_s"]]
comparison.to_csv(REPORTS / "model_comparison.csv", index=False)
joblib.dump(final, MODELS / "late_delivery_lgbm.joblib")

# =====================================================================
# E. Threshold analysis (F1 and business cost)
# =====================================================================
print("\n== Threshold analysis ==")
n_test = len(y_te)
base_cost = float(p_final.sum() * COST_LATE)
flag_all_cost = float(n_test * COST_INTERVENTION + (1 - INTERVENTION_EFFECT) * p_final.sum() * COST_LATE)
thr_rows = []
for t in np.round(np.arange(0.02, 0.61, 0.01), 2):
    pred = (p_final >= t).astype(int)
    flagged = int(pred.sum())
    exp_cost = float(flagged * COST_INTERVENTION
                     + ((1 - INTERVENTION_EFFECT) * (p_final * pred).sum()
                        + (p_final * (1 - pred)).sum()) * COST_LATE)
    thr_rows.append({
        "threshold": float(t),
        "precision": round(float(precision_score(y_te, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, pred)), 4),
        "f1": round(float(f1_score(y_te, pred)), 4),
        "accuracy": round(float(accuracy_score(y_te, pred)), 4),
        "flagged_share": round(flagged / n_test, 4),
        "tp": int(((pred == 1) & (y_te == 1)).sum()),
        "fp": int(((pred == 1) & (y_te == 0)).sum()),
        "fn": int(((pred == 0) & (y_te == 1)).sum()),
        "expected_cost_per_1000": round(exp_cost / n_test * 1000, 2),
        "savings_vs_no_action_per_1000": round((base_cost - exp_cost) / n_test * 1000, 2),
    })
thr_df = pd.DataFrame(thr_rows)
best_f1_row = thr_df.loc[thr_df["f1"].idxmax()].to_dict()
best_cost_row = thr_df.loc[thr_df["expected_cost_per_1000"].idxmin()].to_dict()

def metrics_at(threshold, name):
    pred = (p_final >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    return {
        "name": name, "threshold": round(float(threshold), 2),
        "accuracy": round(float(accuracy_score(y_te, pred)), 4),
        "precision": round(float(precision_score(y_te, pred)), 4),
        "recall": round(float(recall_score(y_te, pred)), 4),
        "f1": round(float(f1_score(y_te, pred)), 4),
        "flagged_orders": int(pred.sum()), "flagged_share": round(float(pred.mean()), 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "roc_auc": r_final["roc_auc"], "pr_auc": r_final["pr_auc"],
    }

RESULTS["best_model"] = {
    "name": "Tuned LightGBM",
    "params": best_cfg,
    "at_0_50": metrics_at(0.50, "Default threshold 0.50"),
    "at_best_f1": metrics_at(best_f1_row["threshold"], "Best F1 threshold"),
    "at_best_cost": metrics_at(best_cost_row["threshold"], "Lowest expected cost threshold"),
}
RESULTS["threshold_analysis"] = thr_rows
RESULTS["cost_assumptions"] = {
    "cost_late_usd": COST_LATE,
    "cost_intervention_usd": COST_INTERVENTION,
    "intervention_effect": INTERVENTION_EFFECT,
    "note": "Expected cost = flagged * intervention cost + remaining late risk * late cost. "
            "Risk uses the model probability. Assumptions are illustrative and easy to change.",
    "no_action_expected_cost_per_1000": round(base_cost / n_test * 1000, 2),
    "flag_all_expected_cost_per_1000": round(flag_all_cost / n_test * 1000, 2),
    "best_cost_per_1000": best_cost_row["expected_cost_per_1000"],
    "savings_vs_no_action_per_1000": best_cost_row["savings_vs_no_action_per_1000"],
    "savings_share_vs_no_action": round(
        best_cost_row["savings_vs_no_action_per_1000"]
        / (base_cost / n_test * 1000), 4),
}
# =====================================================================
# F. Random-split sanity check (how much does time drift cost?)
# =====================================================================
print("\n== Random-split sanity check ==")
r_train, r_test = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE,
                                   stratify=df[TARGET])
Xr_tr, Xr_te, _ = common.make_tree_matrix(r_train, r_test)
yr_tr = r_train[TARGET].astype(int).to_numpy()
yr_te = r_test[TARGET].astype(int).to_numpy()
m_rand = lgb.LGBMClassifier(**LGB_BASE).fit(Xr_tr, yr_tr)
p_rand = m_rand.predict_proba(Xr_te)[:, 1]
rand_r = evaluate("LightGBM base, random 80/20 split", yr_te, p_rand)
RESULTS["random_split_check"] = {
    "note": "Same base config on a random 80/20 split of all orders, to separate "
            "model quality from time drift.",
    "roc_auc": rand_r["roc_auc"], "pr_auc": rand_r["pr_auc"],
    "test_late_rate": round(float(yr_te.mean()), 4),
    "time_split_roc_auc": r_final["roc_auc"], "time_split_pr_auc": r_final["pr_auc"],
}

RESULTS["comparison_columns"] = list(comparison.columns)
(REPORTS / "model_results.json").write_text(json.dumps(RESULTS, indent=2, default=str),
                                            encoding="utf-8")
print("\nbest F1:", {k: best_f1_row[k] for k in ("threshold", "precision", "recall", "f1")})
print("best cost:", {k: best_cost_row[k] for k in (
    "threshold", "expected_cost_per_1000", "savings_vs_no_action_per_1000", "flagged_share")})
print("saved models/late_delivery_lgbm.joblib and reports/model_results.json")
