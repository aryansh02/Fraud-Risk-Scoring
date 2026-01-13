from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from src.utils.metrics import pr_auc


TRAIN_PATH = "data/processed/train_features.csv"
VAL_PATH = "data/processed/val_features.csv"

TARGET_COL = "is_fraud"
TIME_COL = "trans_date_trans_time"


def build_matrix(df: pd.DataFrame, cat_freq: dict, drop_set: set[str]) -> np.ndarray:
    x = pd.DataFrame(index=df.index)

    if "amt" not in drop_set and "amt" in df.columns:
        x["amt_log"] = np.log1p(df["amt"].astype(float))
    if "city_pop" not in drop_set and "city_pop" in df.columns:
        x["city_pop_log"] = np.log1p(df["city_pop"].astype(float))

    cols = [
        "hour",
        "dayofweek",
        "is_weekend",
        "geo_dist_km",
        "cust_txn_count_1h",
        "cust_txn_count_24h",
        "cust_txn_count_7d",
        "cust_amt_mean_30d",
        "cust_amt_std_30d",
        "cust_amt_zscore_30d",
        "cust_has_history_30d",
        "merch_txn_count_train",
        "merch_fraud_rate_train_smooth",
        "merch_has_history_train",
    ]

    for c in cols:
        if c in drop_set:
            continue
        if c in df.columns:
            x[c] = df[c].astype(float)

    log_cols = [
        "cust_txn_count_1h",
        "cust_txn_count_24h",
        "cust_txn_count_7d",
        "merch_txn_count_train",
    ]
    for c in log_cols:
        if c in drop_set:
            continue
        if c in x.columns:
            x[c + "_log"] = np.log1p(x[c])

    x["category_freq"] = df["category"].map(cat_freq).fillna(0.0).astype(float)
    x["gender_is_m"] = (df["gender"].astype(str).str.upper() == "M").astype(float)

    x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return x.to_numpy(dtype=np.float32)


def sample_df(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    return df.sample(n=n, random_state=seed).copy()


def train_and_eval(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray) -> float:
    n_pos = int(y_tr.sum())
    n_neg = int(len(y_tr) - n_pos)
    w_pos = n_neg / max(n_pos, 1)
    sample_weight = np.where(y_tr == 1, w_pos, 1.0).astype(np.float32)

    model = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.05,
        max_iter=200,
        min_samples_leaf=50,
        random_state=42,
    )

    model.fit(X_tr, y_tr, sample_weight=sample_weight)
    y_prob = model.predict_proba(X_va)[:, 1]
    return pr_auc(y_va, y_prob)


def main() -> None:
    train_path = Path(TRAIN_PATH)
    val_path = Path(VAL_PATH)

    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError("Missing train_features.csv or val_features.csv. Run: python -m src.features.build_features")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    if TIME_COL in train_df.columns:
        train_df = train_df.drop(columns=[TIME_COL])
    if TIME_COL in val_df.columns:
        val_df = val_df.drop(columns=[TIME_COL])

    train_df = sample_df(train_df, n=200000, seed=42)
    val_df = sample_df(val_df, n=80000, seed=43)

    y_tr = train_df[TARGET_COL].astype(int).to_numpy()
    y_va = val_df[TARGET_COL].astype(int).to_numpy()

    cat_freq = (train_df["category"].value_counts(normalize=True)).to_dict()

    ablations = {
        "full": set(),
        "no_merchant_priors": {"merch_txn_count_train", "merch_fraud_rate_train_smooth", "merch_has_history_train"},
        "no_customer_history": {
            "cust_txn_count_1h",
            "cust_txn_count_24h",
            "cust_txn_count_7d",
            "cust_amt_mean_30d",
            "cust_amt_std_30d",
            "cust_amt_zscore_30d",
            "cust_has_history_30d",
        },
        "baseline_only": {
            "cust_txn_count_1h",
            "cust_txn_count_24h",
            "cust_txn_count_7d",
            "cust_amt_mean_30d",
            "cust_amt_std_30d",
            "cust_amt_zscore_30d",
            "cust_has_history_30d",
            "merch_txn_count_train",
            "merch_fraud_rate_train_smooth",
            "merch_has_history_train",
        },
    }

    print("\n[ablation] HGB PR-AUC with retrain per variant (sampled)")
    print("--------------------------------------------------------")
    for name, drop_set in ablations.items():
        X_tr = build_matrix(train_df, cat_freq, drop_set)
        X_va = build_matrix(val_df, cat_freq, drop_set)
        ap = train_and_eval(X_tr, y_tr, X_va, y_va)
        print(f"{name}: {ap:.4f}")
    print("--------------------------------------------------------\n")


if __name__ == "__main__":
    main()