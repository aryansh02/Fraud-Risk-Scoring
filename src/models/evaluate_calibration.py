from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import brier_score_loss, log_loss


VAL_PATH = "data/processed/val_features.csv"
BUNDLE_PATH = "models/hgb_with_calibration.joblib"

TARGET_COL = "is_fraud"
TIME_COL = "trans_date_trans_time"


def build_matrix(df: pd.DataFrame, cat_freq: dict) -> np.ndarray:
    x = pd.DataFrame(index=df.index)

    x["amt_log"] = np.log1p(df["amt"].astype(float))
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
        if c in df.columns:
            x[c] = df[c].astype(float)

    for c in ["cust_txn_count_1h", "cust_txn_count_24h", "cust_txn_count_7d", "merch_txn_count_train"]:
        if c in x.columns:
            x[c + "_log"] = np.log1p(x[c])

    x["category_freq"] = df["category"].map(cat_freq).fillna(0.0).astype(float)
    x["gender_is_m"] = (df["gender"].astype(str).str.upper() == "M").astype(float)

    x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return x.to_numpy(dtype=np.float32)


def ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    inds = np.digitize(y_prob, bins) - 1
    ece_val = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = inds == b
        if not np.any(mask):
            continue
        p_avg = float(np.mean(y_prob[mask]))
        y_avg = float(np.mean(y_true[mask]))
        ece_val += (np.sum(mask) / n) * abs(p_avg - y_avg)
    return float(ece_val)


def clip_probs(p: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    return np.clip(p, eps, 1.0 - eps)


def main() -> None:
    df = pd.read_csv(VAL_PATH)
    if TIME_COL in df.columns:
        df = df.drop(columns=[TIME_COL])

    y = df[TARGET_COL].astype(int).to_numpy()

    bundle = joblib.load(BUNDLE_PATH)
    base_model = bundle["base_model"]
    cat_freq = bundle["category_freq"]
    calibrators = bundle["calibrators"]

    X = build_matrix(df, cat_freq)
    p_raw = base_model.predict_proba(X)[:, 1]

    p_platt = calibrators["platt"].predict_proba(p_raw.reshape(-1, 1))[:, 1]
    p_iso = calibrators["isotonic"].predict(p_raw)

    metrics = []
    for name, p in [("raw", p_raw), ("platt", p_platt), ("isotonic", p_iso)]:
        p = clip_probs(p)
        bs = brier_score_loss(y, p)
        ll = log_loss(y, p)
        e = ece(y, p, n_bins=10)
        metrics.append((name, bs, ll, e))

    print("\n[calibration] Validation calibration metrics")
    print("------------------------------------------")
    for name, bs, ll, e in metrics:
        print(f"{name}: brier={bs:.6f} | logloss={ll:.6f} | ece={e:.6f}")
    print("------------------------------------------\n")


if __name__ == "__main__":
    main()