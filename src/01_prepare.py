"""Step 1 - load the Olist tables, validate them and build one order-level table.

Target: late = the customer received the order after the estimated delivery date.
The raw data and the cleaned parquet are not in git. See README.md to download.
"""
import json
import sys

import numpy as np
import pandas as pd

from common import CLEAN, RAW, REPORTS, SPLIT_DATE


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


TIMESTAMP_COLS = [
    "order_purchase_timestamp", "order_approved_at",
    "order_delivered_carrier_date", "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def main():
    print("== Step 1: prepare ==")
    for f in ["olist_orders_dataset.csv", "olist_customers_dataset.csv",
              "olist_order_items_dataset.csv", "olist_order_payments_dataset.csv",
              "olist_order_reviews_dataset.csv", "olist_products_dataset.csv",
              "olist_sellers_dataset.csv", "olist_geolocation_dataset.csv",
              "product_category_name_translation.csv"]:
        if not (RAW / f).exists():
            sys.exit(f"Missing raw file {RAW / f}. See README.md for the download steps.")

    orders = pd.read_csv(RAW / "olist_orders_dataset.csv", parse_dates=TIMESTAMP_COLS)
    customers = pd.read_csv(RAW / "olist_customers_dataset.csv")
    items = pd.read_csv(RAW / "olist_order_items_dataset.csv", parse_dates=["shipping_limit_date"])
    payments = pd.read_csv(RAW / "olist_order_payments_dataset.csv")
    reviews = pd.read_csv(RAW / "olist_order_reviews_dataset.csv")
    products = pd.read_csv(RAW / "olist_products_dataset.csv")
    sellers = pd.read_csv(RAW / "olist_sellers_dataset.csv")
    translation = pd.read_csv(RAW / "product_category_name_translation.csv")
    geo = pd.read_csv(RAW / "olist_geolocation_dataset.csv",
                      usecols=["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"])

    checks = {}
    checks["orders_raw"] = int(len(orders))
    checks["orders_status_counts"] = {k: int(v) for k, v in orders["order_status"].value_counts().items()}
    checks["duplicate_order_ids"] = int(orders["order_id"].duplicated().sum())
    checks["raw_purchase_min"] = str(orders["order_purchase_timestamp"].min())
    checks["raw_purchase_max"] = str(orders["order_purchase_timestamp"].max())

    # Keep only delivered orders that have a delivery timestamp.
    d = orders[orders["order_status"] == "delivered"].copy()
    checks["delivered_orders"] = int(len(d))
    checks["delivered_missing_delivery_date"] = int(d["order_delivered_customer_date"].isna().sum())
    d = d[d["order_delivered_customer_date"].notna()].copy()

    # --- customers and seller location -------------------------------------
    zip_geo = geo.groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]].mean()
    cust = customers[["customer_id", "customer_unique_id", "customer_zip_code_prefix",
                      "customer_city", "customer_state"]].copy()
    cust["customer_zip_code_prefix"] = pd.to_numeric(cust["customer_zip_code_prefix"], errors="coerce")
    cust = cust.merge(zip_geo, left_on="customer_zip_code_prefix", right_index=True, how="left")
    cust = cust.rename(columns={"geolocation_lat": "cust_lat", "geolocation_lng": "cust_lng"})

    # --- item features ------------------------------------------------------
    prod = products[["product_id", "product_category_name", "product_weight_g",
                     "product_length_cm", "product_height_cm", "product_width_cm"]].copy()
    prod = prod.merge(translation, on="product_category_name", how="left")
    prod["category_en"] = prod["product_category_name_english"].fillna(
        prod["product_category_name"]).fillna("unknown")
    items = items.merge(prod[["product_id", "category_en", "product_weight_g",
                              "product_length_cm", "product_height_cm", "product_width_cm"]],
                        on="product_id", how="left")
    items["weight_kg"] = items["product_weight_g"] / 1000.0
    items["volume_cm3"] = items["product_length_cm"] * items["product_height_cm"] * items["product_width_cm"]
    items["item_value"] = items["price"] + items["freight_value"]

    # Main category and main seller = the one with the highest item value in the order.
    by_value = items.sort_values("item_value", ascending=False)
    main_cat = by_value.drop_duplicates("order_id").set_index("order_id")["category_en"].rename("main_category")
    main_seller = by_value.drop_duplicates("order_id").set_index("order_id")["seller_id"].rename("main_seller_id")

    agg = items.groupby("order_id").agg(
        n_items=("order_item_id", "count"),
        n_sellers=("seller_id", "nunique"),
        n_categories=("category_en", "nunique"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        shipping_limit_max=("shipping_limit_date", "max"),
        shipping_limit_min=("shipping_limit_date", "min"),
        weight_kg=("weight_kg", "mean"),
        volume_cm3=("volume_cm3", "mean"),
    )
    agg = agg.join(main_cat).join(main_seller)

    check_items = d["order_id"].isin(agg.index)
    checks["delivered_orders_without_items"] = int((~check_items).sum())
    d = d[d["order_id"].isin(agg.index)].copy()

    # --- payments ------------------------------------------------------------
    pay_main = (payments.sort_values("payment_value", ascending=False)
                .drop_duplicates("order_id").set_index("order_id")["payment_type"])
    pay_agg = payments.groupby("order_id").agg(
        max_installments=("payment_installments", "max"),
        payment_total=("payment_value", "sum"),
    )
    pay_agg["payment_type"] = pay_main

    # --- reviews (outcome only, never a model feature) -----------------------
    rev = reviews.groupby("order_id")["review_score"].mean().rename("review_score")

    # --- merge ---------------------------------------------------------------
    d = d.merge(cust, on="customer_id", how="left")
    d = d.join(agg, on="order_id")
    d = d.merge(sellers[["seller_id", "seller_state", "seller_zip_code_prefix"]],
                left_on="main_seller_id", right_on="seller_id", how="left")
    d["seller_zip_code_prefix"] = pd.to_numeric(d["seller_zip_code_prefix"], errors="coerce")
    d = d.merge(zip_geo, left_on="seller_zip_code_prefix", right_index=True, how="left")
    d = d.rename(columns={"geolocation_lat": "seller_lat", "geolocation_lng": "seller_lng"})
    d = d.join(pay_agg, on="order_id").join(rev, on="order_id")

    # --- derived columns -----------------------------------------------------
    d["late"] = (d["order_delivered_customer_date"].dt.normalize()
                 > d["order_estimated_delivery_date"].dt.normalize()).astype(int)
    d["late_days"] = (d["order_delivered_customer_date"].dt.normalize()
                      - d["order_estimated_delivery_date"].dt.normalize()).dt.days
    sec = lambda a, b: (a - b).dt.total_seconds() / 86400.0
    d["promised_days"] = sec(d["order_estimated_delivery_date"], d["order_purchase_timestamp"])
    d["actual_days"] = sec(d["order_delivered_customer_date"], d["order_purchase_timestamp"])
    d["approval_days"] = sec(d["order_approved_at"], d["order_purchase_timestamp"])
    d["handling_days"] = sec(d["order_delivered_carrier_date"], d["order_approved_at"])
    d["transit_days"] = sec(d["order_delivered_customer_date"], d["order_delivered_carrier_date"])
    d["slack_days"] = d["promised_days"] - d["actual_days"]
    d["handling_limit_days"] = sec(d["shipping_limit_max"], d["order_purchase_timestamp"])
    d["handover_late"] = (d["order_delivered_carrier_date"] > d["shipping_limit_max"]).astype("Int64")
    d.loc[d["order_delivered_carrier_date"].isna(), "handover_late"] = pd.NA

    d["customer_zip_code_prefix"] = pd.to_numeric(d["customer_zip_code_prefix"], errors="coerce")
    d["distance_km"] = haversine_km(d["cust_lat"], d["cust_lng"], d["seller_lat"], d["seller_lng"])
    d["same_state_flag"] = (d["customer_state"] == d["seller_state"]).astype(int)
    d["freight_ratio"] = d["total_freight"] / (d["total_price"] + d["total_freight"]).replace(0, np.nan)
    d["order_value"] = d["total_price"] + d["total_freight"]

    ts = d["order_purchase_timestamp"]
    d["purchase_month"] = ts.dt.month
    d["purchase_dow"] = ts.dt.day_of_week
    d["purchase_hour"] = ts.dt.hour
    d["is_weekend"] = (d["purchase_dow"] >= 5).astype(int)
    d["purchase_date"] = ts.dt.normalize()
    d["purchase_month_start"] = ts.dt.to_period("M").dt.to_timestamp()

    # --- validation numbers --------------------------------------------------
    checks["final_orders"] = int(len(d))
    checks["final_late"] = int(d["late"].sum())
    checks["late_rate"] = round(float(d["late"].mean()), 4)
    checks["duplicate_orders_after_build"] = int(d["order_id"].duplicated().sum())
    checks["delivered_before_purchase"] = int((d["actual_days"] < 0).sum())
    checks["estimate_before_purchase"] = int((d["promised_days"] < 0).sum())
    checks["missing_approved_at"] = int(d["order_approved_at"].isna().sum())
    checks["missing_carrier_date"] = int(d["order_delivered_carrier_date"].isna().sum())
    checks["negative_handling_days"] = int((d["handling_days"] < 0).sum())
    checks["negative_transit_days"] = int((d["transit_days"] < 0).sum())
    checks["missing_review_score"] = int(d["review_score"].isna().sum())
    checks["missing_distance"] = int(d["distance_km"].isna().sum())
    checks["missing_category"] = int((d["main_category"].fillna("unknown") == "unknown").sum())
    checks["purchase_min"] = str(d["order_purchase_timestamp"].min())
    checks["purchase_max"] = str(d["order_purchase_timestamp"].max())
    checks["train_rows"] = int((d["order_purchase_timestamp"] < pd.Timestamp(SPLIT_DATE)).sum())
    checks["test_rows"] = int((d["order_purchase_timestamp"] >= pd.Timestamp(SPLIT_DATE)).sum())
    checks["mean_promised_days"] = round(float(d["promised_days"].mean()), 2)
    checks["mean_actual_days"] = round(float(d["actual_days"].mean()), 2)
    checks["mean_slack_days"] = round(float(d["slack_days"].mean()), 2)
    checks["on_time_early_share"] = round(float((d["slack_days"] > 1).mean()), 4)
    checks["late_median_days"] = float(d.loc[d["late"] == 1, "late_days"].median())
    checks["late_mean_late_days"] = round(float(d.loc[d["late"] == 1, "late_days"].mean()), 2)

    # Clean categorical text and drop raw helper columns.
    for c in ["customer_state", "seller_state", "main_category", "payment_type"]:
        d[c] = d[c].fillna("unknown").astype(str)
    d = d.drop(columns=["seller_id", "seller_zip_code_prefix", "customer_zip_code_prefix",
                        "shipping_limit_min", "status", "order_approved_at",
                        "order_delivered_carrier_date", "order_delivered_customer_date",
                        "order_estimated_delivery_date", "customer_id", "main_seller_id"],
               errors="ignore")

    d.to_parquet(CLEAN / "orders.parquet", index=False)
    (REPORTS / "validation.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(f"orders: {len(d):,} | late: {d['late'].sum():,} ({d['late'].mean():.2%})")
    print(f"train (< {SPLIT_DATE}): {checks['train_rows']:,} | test: {checks['test_rows']:,}")
    for k, v in checks.items():
        print(f"  {k}: {v}")
    print("saved data/clean/orders.parquet and reports/validation.json")


if __name__ == "__main__":
    main()
