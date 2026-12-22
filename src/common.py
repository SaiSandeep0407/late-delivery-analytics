"""Shared paths, feature lists and helpers for the late delivery analysis."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "olist"
CLEAN = ROOT / "data" / "clean"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
MODELS = ROOT / "models"
for _p in (CLEAN, FIG, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET = "late"
# Time-based split: train on the past, test on the last five months.
SPLIT_DATE = "2018-04-01"
# Cost assumptions for the business threshold analysis (USD per order).
COST_LATE = 25.0        # refund, support cost and lost goodwill for a late order
COST_INTERVENTION = 3.0  # proactive message / priority handling
INTERVENTION_EFFECT = 0.40  # share of would-be late orders that intervention saves

NUM_FEATURES = [
    "promised_days", "handling_limit_days", "distance_km",
    "n_items", "n_sellers", "n_categories",
    "total_price", "total_freight", "freight_ratio",
    "weight_kg", "volume_cm3", "max_installments",
    "purchase_month", "purchase_dow", "purchase_hour", "is_weekend",
    "same_state_flag",
]
CAT_FEATURES = ["customer_state", "seller_state", "main_category", "payment_type"]
FEATURES = NUM_FEATURES + CAT_FEATURES

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 130,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.autolayout": True,
})
PALETTE = {"primary": "#2E6F9E", "late": "#C44536", "ok": "#3A7D44", "muted": "#8A8F98"}


def load_orders() -> pd.DataFrame:
    """Load the order-level analysis table written by 01_prepare.py."""
    return pd.read_parquet(CLEAN / "orders.parquet")


def split_time(df: pd.DataFrame):
    """Return (train, test) by purchase date. Test is newer than train."""
    cut = pd.Timestamp(SPLIT_DATE)
    train = df[df["order_purchase_timestamp"] < cut].reset_index(drop=True)
    test = df[df["order_purchase_timestamp"] >= cut].reset_index(drop=True)
    return train, test


def save_fig(fig, name: str):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figures/{name}")


def make_tree_matrix(train, test):
    """Numeric features + integer-coded categoricals for tree models.

    Codes come from the training set only. Unseen test values become NaN.
    """
    maps = {}
    X_tr = train[NUM_FEATURES].astype("float32").copy()
    X_te = test[NUM_FEATURES].astype("float32").copy()
    for c in CAT_FEATURES:
        values = sorted(train[c].astype(str).unique())
        codes = {v: i for i, v in enumerate(values)}
        maps[c] = {"values": values, "codes": codes}
        for x, src in ((X_tr, train), (X_te, test)):
            s = src[c].astype(str).map(codes).astype("float32")
            x[c] = s.where(s >= 0, np.nan)
    return X_tr, X_te, maps


def make_onehot_matrices(train, test):
    """Sparse one-hot design matrix with imputed and scaled numeric features."""
    from scipy import sparse
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01,
                        sparse_output=True)
    C_tr = ohe.fit_transform(train[CAT_FEATURES].astype(str))
    C_te = ohe.transform(test[CAT_FEATURES].astype(str))

    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    N_tr = sc.fit_transform(imp.fit_transform(train[NUM_FEATURES].astype("float32")))
    N_te = sc.transform(imp.transform(test[NUM_FEATURES].astype("float32")))
    X_tr = sparse.hstack([C_tr, sparse.csr_matrix(N_tr)]).tocsr()
    X_te = sparse.hstack([C_te, sparse.csr_matrix(N_te)]).tocsr()
    names = list(ohe.get_feature_names_out(CAT_FEATURES)) + NUM_FEATURES
    return X_tr, X_te, names
