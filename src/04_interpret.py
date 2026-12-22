"""Step 4 - interpretation and final performance plots for the tuned LightGBM model.

Uses models/late_delivery_lgbm.joblib on the same time-based test split as step 3.
Writes figures fig11..fig18 and reports/interpretation.json.
"""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

import common
from common import (CAT_FEATURES, FIG, MODELS, NUM_FEATURES, RANDOM_STATE,
                    REPORTS, TARGET, load_orders, save_fig, split_time)

sns.set_theme(style="whitegrid")
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

print("== Step 4: interpretation ==")
df = load_orders()
train, test = split_time(df)
_, Xte, maps = common.make_tree_matrix(train, test)
y_te = test[TARGET].astype(int).to_numpy()

model = joblib.load(MODELS / "late_delivery_lgbm.joblib")
proba = model.predict_proba(Xte)[:, 1]
res = json.loads((REPORTS / "model_results.json").read_text(encoding="utf-8"))
thr_f1 = res["best_model"]["at_best_f1"]["threshold"]
thr_cost = res["best_model"]["at_best_cost"]["threshold"]
print(f"thresholds: best F1 = {thr_f1}, lowest cost = {thr_cost}")

out = {
    "roc_auc": round(float(roc_auc_score(y_te, proba)), 4),
    "pr_auc": round(float(average_precision_score(y_te, proba)), 4),
    "base_rate": round(float(y_te.mean()), 4),
    "best_f1_threshold": thr_f1,
    "best_cost_threshold": thr_cost,
}

# ---------------------------------------------------------------- confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
for ax, thr, title in [(axes[0], thr_f1, f"Best F1 threshold = {thr_f1}"),
                       (axes[1], thr_cost, f"Lowest expected cost threshold = {thr_cost}")]:
    pred = (proba >= thr).astype(int)
    cm = confusion_matrix(y_te, pred)
    sns.heatmap(cm, annot=True, fmt=",", cmap="Blues", ax=ax, cbar=False,
                xticklabels=["On time", "Late"], yticklabels=["On time", "Late"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix - {title}")
    ax.grid(False)
    out[f"confusion_at_{thr}"] = {"matrix": cm.tolist(),
                                  "precision": round(float(precision_score(y_te, pred)), 4),
                                  "recall": round(float(recall_score(y_te, pred)), 4),
                                  "f1": round(float(f1_score(y_te, pred)), 4),
                                  "accuracy": round(float(accuracy_score(y_te, pred)), 4),
                                  "flagged_share": round(float(pred.mean()), 4)}
save_fig(fig, "fig11_confusion_matrices.png")

final_pred = (proba >= thr_cost).astype(int)
out["classification_report_at_cost_threshold"] = classification_report(
    y_te, final_pred, target_names=["on_time", "late"], digits=4, output_dict=True)

# ---------------------------------------------------------------- ROC and PR
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
fpr, tpr, _ = roc_curve(y_te, proba)
axes[0].plot(fpr, tpr, color="#2E6F9E", lw=2, label=f"AUC = {out['roc_auc']:.3f}")
axes[0].plot([0, 1], [0, 1], "k--", lw=1)
axes[0].set_xlabel("False positive rate")
axes[0].set_ylabel("True positive rate")
axes[0].set_title("ROC curve - tuned LightGBM")
axes[0].legend(frameon=False)
prec, rec, _ = precision_recall_curve(y_te, proba)
axes[1].plot(rec, prec, color="#C44536", lw=2, label=f"PR-AUC = {out['pr_auc']:.3f}")
axes[1].axhline(y_te.mean(), color="k", ls="--", lw=1,
                label=f"Base rate = {y_te.mean():.3f}")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-recall curve - tuned LightGBM")
axes[1].legend(frameon=False)
save_fig(fig, "fig12_roc_pr_curves.png")

# ---------------------------------------------------------------- gain importance
gain = pd.Series(model.booster_.feature_importance(importance_type="gain"),
                 index=Xte.columns).sort_values(ascending=False)
out["gain_importance"] = {k: round(float(v), 1) for k, v in gain.items()}
fig, ax = plt.subplots(figsize=(8, 5.5))
top = gain.head(15)[::-1]
ax.barh(top.index, top.values, color="#2E6F9E")
ax.set_xlabel("Total gain")
ax.set_title("LightGBM feature importance (gain)")
save_fig(fig, "fig13_feature_importance_gain.png")

# ---------------------------------------------------------------- permutation importance
rng = np.random.RandomState(RANDOM_STATE)
idx = rng.choice(len(Xte), size=15_000, replace=False)
Xp, yp = Xte.iloc[idx], y_te[idx]
perm = permutation_importance(model, Xp, yp, scoring="average_precision",
                              n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
perm_df = pd.DataFrame({"feature": Xte.columns, "mean": perm.importances_mean,
                        "std": perm.importances_std}).sort_values("mean", ascending=False)
perm_df.to_csv(REPORTS / "permutation_importance.csv", index=False)
out["permutation_importance_ap_drop"] = {
    r["feature"]: round(float(r["mean"]), 5) for _, r in perm_df.iterrows()}
fig, ax = plt.subplots(figsize=(8, 5.5))
p15 = perm_df.head(15)[::-1]
ax.barh(p15["feature"], p15["mean"], xerr=p15["std"], color="#4C72B0",
        error_kw={"elinewidth": 1, "capsize": 2})
ax.set_xlabel("Mean drop in PR-AUC when the feature is shuffled")
ax.set_title("Permutation importance (15k test orders)")
save_fig(fig, "fig14_permutation_importance.png")

# ---------------------------------------------------------------- SHAP
idx = rng.choice(len(Xte), size=4_000, replace=False)
Xs = Xte.iloc[idx].astype("float32")
explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(Xs)
if isinstance(sv, list):
    sv = sv[-1]
if sv.ndim == 3:
    sv = sv[..., -1]
mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=Xte.columns).sort_values(ascending=False)
out["shap_mean_abs"] = {k: round(float(v), 5) for k, v in mean_abs.items()}

plt.figure(figsize=(8.5, 6))
shap.summary_plot(sv, Xs, feature_names=list(Xte.columns), show=False, max_display=12)
plt.title("SHAP summary - tuned LightGBM (4k test orders)")
plt.tight_layout()
plt.savefig(FIG / "fig15_shap_summary.png", bbox_inches="tight")
plt.close("all")
print("saved figures/fig15_shap_summary.png")

plt.figure(figsize=(8, 5))
shap.summary_plot(sv, Xs, feature_names=list(Xte.columns), plot_type="bar",
                  show=False, max_display=12)
plt.title("SHAP mean absolute impact")
plt.tight_layout()
plt.savefig(FIG / "fig16_shap_bar.png", bbox_inches="tight")
plt.close("all")
print("saved figures/fig16_shap_bar.png")

# ---------------------------------------------------------------- threshold and cost curve
thr = pd.DataFrame(res["threshold_analysis"])
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.plot(thr["threshold"], thr["precision"], label="Precision", color="#2E6F9E")
ax.plot(thr["threshold"], thr["recall"], label="Recall", color="#3A7D44")
ax.plot(thr["threshold"], thr["f1"], label="F1", color="#C44536", lw=2)
ax.axvline(thr_f1, color="#C44536", ls=":", lw=1)
ax.axvline(thr_cost, color="black", ls=":", lw=1)
ax.text(thr_f1 - 0.005, 1.06, f"best F1 = {thr_f1}", color="#C44536", ha="right", fontsize=8)
ax.text(thr_cost + 0.005, 1.06, f"lowest cost = {thr_cost}", color="black", ha="left", fontsize=8)
ax.set_xlabel("Decision threshold")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.15)
ax2 = ax.twinx()
ax2.plot(thr["threshold"], thr["expected_cost_per_1000"], color="#6A4C93", lw=2, ls="--")
ax2.set_ylabel("Expected cost per 1,000 orders (USD)")
ax2.grid(False)
ax.set_title("Threshold trade-off: precision, recall, F1 and expected cost")
h1, l1 = ax.get_legend_handles_labels()
from matplotlib.lines import Line2D
h1.append(Line2D([0], [0], color="#6A4C93", ls="--"))
l1.append("Expected cost (right axis)")
ax.legend(h1, l1, loc="center right", frameon=False, fontsize=8)
save_fig(fig, "fig17_threshold_analysis.png")

# ---------------------------------------------------------------- capture / lift curve
order = np.argsort(-proba)
cum_late = np.cumsum(y_te[order]) / y_te.sum()
share = np.arange(1, len(y_te) + 1) / len(y_te)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(share * 100, cum_late * 100, color="#2E6F9E", lw=2, label="Tuned LightGBM")
ax.plot([0, 100], [0, 100], "k--", lw=1, label="Random ranking")
for s in [0.05, 0.10, 0.20]:
    cap = float(cum_late[int(s * len(y_te)) - 1])
    out[f"capture_at_{int(s*100)}pct_flagged"] = round(cap, 4)
    ax.scatter([s * 100], [cap * 100], color="#C44536", zorder=5, s=25)
    ax.annotate(f"top {int(s*100)}% -> {cap*100:.0f}% of late orders",
                (s * 100, cap * 100), textcoords="offset points", xytext=(8, -12), fontsize=8)
ax.set_xlabel("Share of orders flagged by risk score (%)")
ax.set_ylabel("Share of all late orders captured (%)")
ax.set_title("Capture curve: how many late orders a top-risk list finds")
ax.legend(frameon=False, loc="lower right")
save_fig(fig, "fig18_capture_curve.png")

(REPORTS / "interpretation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("saved reports/interpretation.json and reports/permutation_importance.csv")
print("top gain:", list(gain.head(8).index))
print("top permutation:", list(perm_df["feature"].head(8)))
print("capture:", {k: v for k, v in out.items() if k.startswith("capture_")})
