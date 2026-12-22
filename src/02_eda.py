"""Step 2 - exploratory analysis of late deliveries.

Writes reports/eda_stats.json and figures fig01..fig10 in reports/figures/.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import PALETTE, REPORTS, TARGET, load_orders, save_fig, split_time

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
stats = {}

df = load_orders()
train, test = split_time(df)
print("== Step 2: EDA ==")
print(f"orders: {len(df):,} | late rate: {df[TARGET].mean():.2%}")

# ---------------------------------------------------------------- overview
stats["overview"] = {
    "orders": int(len(df)),
    "late_orders": int(df[TARGET].sum()),
    "late_rate": round(float(df[TARGET].mean()), 4),
    "mean_promised_days": round(float(df["promised_days"].mean()), 2),
    "mean_actual_days": round(float(df["actual_days"].mean()), 2),
    "median_promised_days": round(float(df["promised_days"].median()), 2),
    "median_actual_days": round(float(df["actual_days"].median()), 2),
    "mean_slack_days": round(float(df["slack_days"].mean()), 2),
    "arrived_over_1_day_early_share": round(float((df["slack_days"] > 1).mean()), 4),
    "late_median_days": float(df.loc[df[TARGET] == 1, "late_days"].median()),
    "late_mean_days": round(float(df.loc[df[TARGET] == 1, "late_days"].mean()), 2),
    "late_over_7_days_share": round(float((df.loc[df[TARGET] == 1, "late_days"] > 7).mean()), 4),
    "train_rows": int(len(train)),
    "train_late_rate": round(float(train[TARGET].mean()), 4),
    "test_rows": int(len(test)),
    "test_late_rate": round(float(test[TARGET].mean()), 4),
}

# ---------------------------------------------------------------- monthly trend
monthly = df.groupby("purchase_month_start").agg(
    orders=("order_id", "count"), late_rate=(TARGET, "mean")).reset_index()
monthly["month"] = monthly["purchase_month_start"].dt.strftime("%Y-%m")
month_rows = [{"month": r["month"], "orders": int(r["orders"]),
               "late_rate": round(float(r["late_rate"]), 4)} for _, r in monthly.iterrows()]
stats["monthly"] = {
    "rows": month_rows,
    "worst_min_1000": max([r for r in month_rows if r["orders"] >= 1000],
                          key=lambda r: r["late_rate"]),
    "best_month_min_1000": min([r for r in month_rows if r["orders"] >= 1000],
                               key=lambda r: r["late_rate"]),
}

# Months with fewer than 100 orders are not plotted (they are noise).
mp = monthly[monthly["orders"] >= 100].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.bar(mp["month"], mp["orders"], color="#D6E2EC", label="Orders")
ax.set_ylabel("Orders per month")
ax.set_xlabel("Purchase month")
ax.set_xticks(range(len(mp)))
ax.set_xticklabels(mp["month"], rotation=45, ha="right")
ax2 = ax.twinx()
ax2.plot(mp["month"], mp["late_rate"] * 100, color=PALETTE["late"],
         marker="o", lw=2, label="Late rate (%)")
ax2.set_ylabel("Late rate (%)")
ax2.grid(False)
ax.set_title("Late delivery rate by purchase month (bars = order volume)")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False)
save_fig(fig, "fig01_late_rate_by_month.png")

# ---------------------------------------------------------------- promise vs actual
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(df["promised_days"].clip(upper=60), bins=60, alpha=0.65, color=PALETTE["muted"],
             label=f"Promised (mean {df['promised_days'].mean():.1f} d)")
axes[0].hist(df["actual_days"].clip(upper=60), bins=60, alpha=0.75, color=PALETTE["primary"],
             label=f"Actual (mean {df['actual_days'].mean():.1f} d)")
axes[0].axvline(df["promised_days"].mean(), color=PALETTE["muted"], ls="--", lw=1)
axes[0].axvline(df["actual_days"].mean(), color=PALETTE["primary"], ls="--", lw=1)
axes[0].set_xlabel("Days from purchase")
axes[0].set_ylabel("Orders")
axes[0].set_title("Promised vs actual delivery time")
axes[0].legend(frameon=False)
axes[1].hist(df["slack_days"].clip(-30, 40), bins=70, color=PALETTE["ok"], alpha=0.85)
axes[1].axvline(0, color=PALETTE["late"], lw=2, ls="--")
axes[1].set_xlabel("Days early (+) or late (-)")
axes[1].set_ylabel("Orders")
axes[1].set_title("Slack: promised minus actual days")
save_fig(fig, "fig02_promised_vs_actual_days.png")

# ---------------------------------------------------------------- promised window bands
bands = [0, 7, 14, 21, 28, 35, 60]
labels = ["<=7", "8-14", "15-21", "22-28", "29-35", "36+"]
df["promised_band"] = pd.cut(df["promised_days"], bins=bands, labels=labels, right=True)
pb = df.groupby("promised_band", observed=False).agg(
    orders=("order_id", "count"), late_rate=(TARGET, "mean"))
stats["promised_bands"] = {str(k): {"orders": int(r["orders"]),
                                   "late_rate": round(float(r["late_rate"]), 4)}
                          for k, r in pb.iterrows()}
fig, ax = plt.subplots(figsize=(7.5, 4))
bars = ax.bar(pb.index.astype(str), pb["late_rate"] * 100, color=PALETTE["primary"])
for b, r in zip(bars, pb["orders"]):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2, f"{b.get_height():.1f}%\n(n={r:,})",
            ha="center", va="bottom", fontsize=8)
ax.set_ylim(0, max(pb["late_rate"] * 100) * 1.25)
ax.set_xlabel("Promised delivery window (days from purchase)")
ax.set_ylabel("Late rate (%)")
ax.set_title("Shorter delivery promises fail far more often")
save_fig(fig, "fig03_late_rate_by_promised_window.png")

# ---------------------------------------------------------------- customer state
st = df.groupby("customer_state").agg(
    orders=("order_id", "count"), late_rate=(TARGET, "mean"),
    mean_distance=("distance_km", "mean")).sort_values("orders", ascending=False)
top_states = st.head(15)
stats["states_top15_by_volume"] = [
    {"state": s, "orders": int(r["orders"]), "late_rate": round(float(r["late_rate"]), 4)}
    for s, r in top_states.iterrows()]
eligible = st[st["orders"] >= 500]
stats["states_worst_min500"] = [
    {"state": s, "orders": int(r["orders"]), "late_rate": round(float(r["late_rate"]), 4)}
    for s, r in eligible.sort_values("late_rate", ascending=False).head(8).iterrows()]
stats["states_best_min500"] = [
    {"state": s, "orders": int(r["orders"]), "late_rate": round(float(r["late_rate"]), 4)}
    for s, r in eligible.sort_values("late_rate").head(5).iterrows()]

fig, ax = plt.subplots(figsize=(8, 5.5))
plot_df = top_states.sort_values("late_rate")
ax.barh(plot_df.index, plot_df["late_rate"] * 100, color=PALETTE["late"], alpha=0.85)
ax.axvline(df[TARGET].mean() * 100, color="black", ls="--", lw=1)
ax.text(df[TARGET].mean() * 100 + 0.1, len(plot_df) - 0.6,
        f"All orders {df[TARGET].mean() * 100:.1f}%", fontsize=8)
ax.set_xlabel("Late rate (%)")
ax.set_title("Late rate by customer state (top 15 states by order volume)")
save_fig(fig, "fig04_late_rate_by_state.png")

# ---------------------------------------------------------------- distance bands
dbands = [0, 250, 500, 1000, 1500, 2000, 3000, 5000]
dlabels = ["0-250", "251-500", "501-1k", "1k-1.5k", "1.5k-2k", "2k-3k", "3k+"]
df["distance_band"] = pd.cut(df["distance_km"], bins=dbands, labels=dlabels)
db = df.groupby("distance_band", observed=False).agg(
    orders=("order_id", "count"), late_rate=(TARGET, "mean"))
stats["distance_bands_km"] = {str(k): {"orders": int(r["orders"]),
                                      "late_rate": round(float(r["late_rate"]), 4)}
                             for k, r in db.iterrows()}
fig, ax = plt.subplots(figsize=(7.5, 4))
bars = ax.bar(db.index.astype(str), db["late_rate"] * 100, color=PALETTE["primary"])
for b, n in zip(bars, db["orders"]):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{b.get_height():.1f}%\nn={n:,}",
            ha="center", va="bottom", fontsize=8)
ax.set_ylim(0, max(db["late_rate"] * 100) * 1.25)
ax.set_xlabel("Seller to customer distance (km, straight line)")
ax.set_ylabel("Late rate (%)")
ax.set_title("Late rate by shipping distance")
save_fig(fig, "fig05_late_rate_by_distance.png")

# ---------------------------------------------------------------- category
cat = df.groupby("main_category").agg(
    orders=("order_id", "count"), late_rate=(TARGET, "mean")).sort_values("orders", ascending=False)
top_cat = cat.head(12).sort_values("late_rate")
stats["categories_top12_by_volume"] = [
    {"category": c, "orders": int(r["orders"]), "late_rate": round(float(r["late_rate"]), 4)}
    for c, r in cat.head(12).iterrows()]
fig, ax = plt.subplots(figsize=(8.5, 5))
ax.barh(top_cat.index, top_cat["late_rate"] * 100, color=PALETTE["primary"])
ax.axvline(df[TARGET].mean() * 100, color="black", ls="--", lw=1)
ax.set_xlabel("Late rate (%)")
ax.set_title("Late rate by main product category (top 12 by volume)")
save_fig(fig, "fig06_late_rate_by_category.png")

# ---------------------------------------------------------------- day of week and hour
dow = df.groupby("purchase_dow").agg(orders=("order_id", "count"), late_rate=(TARGET, "mean"))
hour = df.groupby("purchase_hour").agg(orders=("order_id", "count"), late_rate=(TARGET, "mean"))
stats["dow"] = {DOW[int(i)]: {"orders": int(r["orders"]), "late_rate": round(float(r["late_rate"]), 4)}
                for i, r in dow.iterrows()}
stats["hour"] = {int(i): {"orders": int(r["orders"]), "late_rate": round(float(r["late_rate"]), 4)}
                 for i, r in hour.iterrows()}
stats["dow_weekend_late_rate"] = round(float(df.groupby("is_weekend")[TARGET].mean().loc[1]), 4)
stats["dow_weekday_late_rate"] = round(float(df.groupby("is_weekend")[TARGET].mean().loc[0]), 4)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
axes[0].bar([DOW[i] for i in dow.index], dow["late_rate"] * 100, color=PALETTE["primary"])
axes[0].axhline(df[TARGET].mean() * 100, color="black", ls="--", lw=1)
axes[0].set_ylabel("Late rate (%)")
axes[0].set_title("Late rate by purchase day of week")
axes[1].plot(hour.index, hour["late_rate"] * 100, marker="o", color=PALETTE["late"], lw=2)
axes[1].axhline(df[TARGET].mean() * 100, color="black", ls="--", lw=1)
axes[1].set_xlabel("Purchase hour")
axes[1].set_ylabel("Late rate (%)")
axes[1].set_title("Late rate by purchase hour")
save_fig(fig, "fig07_late_rate_by_dow_hour.png")

# ---------------------------------------------------------------- stage decomposition
stage = df[(df["approval_days"] >= 0) & (df["handling_days"] >= 0)
           & (df["transit_days"] >= 0) & df["approval_days"].notna()].copy()
stage_stats = {}
for label, grp in [("on_time", stage[stage[TARGET] == 0]), ("late", stage[stage[TARGET] == 1])]:
    stage_stats[label] = {
        "orders_used": int(len(grp)),
        "mean_promised_days": round(float(grp["promised_days"].mean()), 2),
        "mean_approval_days": round(float(grp["approval_days"].mean()), 2),
        "mean_handling_days": round(float(grp["handling_days"].mean()), 2),
        "mean_transit_days": round(float(grp["transit_days"].mean()), 2),
        "mean_actual_days": round(float(grp["actual_days"].mean()), 2),
        "share_handed_to_carrier_after_limit": round(float(grp["handover_late"].mean()), 4),
    }
hl = df.dropna(subset=["handover_late"])
stage_stats["handover_late_groups"] = {
    "handover_on_time_orders": int((hl["handover_late"] == 0).sum()),
    "handover_on_time_late_rate": round(float(hl.loc[hl["handover_late"] == 0, TARGET].mean()), 4),
    "handover_late_orders": int((hl["handover_late"] == 1).sum()),
    "handover_late_late_rate": round(float(hl.loc[hl["handover_late"] == 1, TARGET].mean()), 4),
}
stats["stage_excludes_timing_anomalies"] = int(len(df) - len(stage))
stats["stages"] = stage_stats
print("stages:", json.dumps(stage_stats, indent=2))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
comps = ["mean_approval_days", "mean_handling_days", "mean_transit_days"]
names = ["Approval", "Seller handling", "Carrier transit"]
x = np.arange(3)
on = [stage_stats["on_time"][c] for c in comps]
lt = [stage_stats["late"][c] for c in comps]
axes[0].bar(x - 0.18, on, width=0.36, label="On time", color=PALETTE["ok"])
axes[0].bar(x + 0.18, lt, width=0.36, label="Late", color=PALETTE["late"])
for i, (a, b) in enumerate(zip(on, lt)):
    axes[0].text(i - 0.18, a + 0.1, f"{a:.1f}", ha="center", fontsize=8)
    axes[0].text(i + 0.18, b + 0.1, f"{b:.1f}", ha="center", fontsize=8)
axes[0].set_xticks(x)
axes[0].set_xticklabels(names)
axes[0].set_ylabel("Mean days")
axes[0].set_title("Where the time goes: order stages")
axes[0].legend(frameon=False)
hg = stage_stats["handover_late_groups"]
axes[1].bar(["Seller met\nshipping limit", "Seller missed\nshipping limit"],
            [hg["handover_on_time_late_rate"] * 100, hg["handover_late_late_rate"] * 100],
            color=[PALETTE["ok"], PALETTE["late"]])
for i, key in enumerate(["handover_on_time_late_rate", "handover_late_late_rate"]):
    axes[1].text(i, hg[key] * 100 + 0.5, f"{hg[key] * 100:.1f}%\n(n={hg['handover_on_time_orders' if i == 0 else 'handover_late_orders']:,})",
                ha="center", fontsize=8)
axes[1].set_ylabel("Late rate (%)")
axes[1].set_title("Late rate when the seller misses the handover limit")
save_fig(fig, "fig08_stage_decomposition.png")

# ---------------------------------------------------------------- review score
rev = df.dropna(subset=["review_score"])
rs = rev.groupby(TARGET)["review_score"].agg(["mean", "count"])
ps = rev.groupby([TARGET, "review_score"]).size().unstack(fill_value=0)
ps = ps.div(ps.sum(axis=1), axis=0)
stats["review"] = {
    "on_time_mean": round(float(rs.loc[0, "mean"]), 2),
    "late_mean": round(float(rs.loc[1, "mean"]), 2),
    "on_time_one_star_share": round(float(ps.loc[0, 1.0]), 4),
    "late_one_star_share": round(float(ps.loc[1, 1.0]), 4),
    "orders_with_review": int(len(rev)),
}
fig, ax = plt.subplots(figsize=(7.5, 4))
w = 0.38
scores = [1, 2, 3, 4, 5]
ax.bar(np.array(scores) - w / 2, ps.loc[0].reindex(scores).values * 100, w,
       label="On time", color=PALETTE["ok"])
ax.bar(np.array(scores) + w / 2, ps.loc[1].reindex(scores).values * 100, w,
       label="Late", color=PALETTE["late"])
ax.set_xticks(scores)
ax.set_xlabel("Review score (1 = worst, 5 = best)")
ax.set_ylabel("Share of orders (%)")
ax.set_title("Late deliveries get far worse reviews")
ax.legend(frameon=False)
save_fig(fig, "fig09_review_score_by_lateness.png")

# ---------------------------------------------------------------- lateness severity
fig, ax = plt.subplots(figsize=(7.5, 4))
late_days = df.loc[df[TARGET] == 1, "late_days"]
ax.hist(late_days.clip(upper=45), bins=45, color=PALETTE["late"], alpha=0.9)
ax.axvline(late_days.median(), color="black", ls="--", lw=1)
ax.text(late_days.median() + 0.5, ax.get_ylim()[1] * 0.9, f"Median = {late_days.median():.0f} days", fontsize=8)
ax.set_xlabel("Days past the estimated delivery date")
ax.set_ylabel("Orders")
ax.set_title(f"How late are late orders? (n = {len(late_days):,})")
save_fig(fig, "fig10_late_severity.png")

(REPORTS / "eda_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
print("saved reports/eda_stats.json")
