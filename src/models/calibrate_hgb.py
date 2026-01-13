from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score


TRAIN_PATH = "data/processed/train_features.csv"
VAL_PATH = "data/processed/val_features.csv"

TARGET_COL = "is_fraud"
TIME_COL = "trans_date_trans_time"

OUT_BUNDLE = "models/hgb_with_calibration.joblib"


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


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


def platt_fit(p_raw: np.ndarray, y: np.ndarray) -> LogisticRegression:
    lr = LogisticRegression(max_iter=2000, solver="lbfgs")
    lr.fit(p_raw.reshape(-1, 1), y.astype(int))
    return lr


def platt_predict(lr: LogisticRegression, p_raw: np.ndarray) -> np.ndarray:
    return lr.predict_proba(p_raw.reshape(-1, 1))[:, 1]


def isotonic_fit(p_raw: np.ndarray, y: np.ndarray) -> IsotonicRegression:
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_raw, y.astype(int))
    return iso


def isotonic_predict(iso: IsotonicRegression, p_raw: np.ndarray) -> np.ndarray:
    return iso.predict(p_raw)


def main() -> None:
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)

    if TIME_COL in train_df.columns:
        train_df = train_df.drop(columns=[TIME_COL])
    if TIME_COL in val_df.columns:
        val_df = val_df.drop(columns=[TIME_COL])

    y_train = train_df[TARGET_COL].astype(int).to_numpy()
    y_val = val_df[TARGET_COL].astype(int).to_numpy()

    cat_freq = (train_df["category"].value_counts(normalize=True)).to_dict()

    X_train = build_matrix(train_df, cat_freq)
    X_val = build_matrix(val_df, cat_freq)

    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    w_pos = n_neg / max(n_pos, 1)
    sample_weight = np.where(y_train == 1, w_pos, 1.0).astype(np.float32)

    base_model = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.05,
        max_iter=300,
        min_samples_leaf=50,
        random_state=42,
    )

    base_model.fit(X_train, y_train, sample_weight=sample_weight)

    p_raw = base_model.predict_proba(X_val)[:, 1]

    platt = platt_fit(p_raw, y_val)
    iso = isotonic_fit(p_raw, y_val)

    p_platt = platt_predict(platt, p_raw)
    p_iso = isotonic_predict(iso, p_raw)

    print(f"Raw PR-AUC: {average_precision_score(y_val, p_raw):.4f}")
    print(f"Platt PR-AUC: {average_precision_score(y_val, p_platt):.4f}")
    print(f"Isotonic PR-AUC: {average_precision_score(y_val, p_iso):.4f}")

    ensure_dir("models")
    joblib.dump(
        {
            "base_model": base_model,
            "category_freq": cat_freq,
            "calibrators": {
                "platt": platt,
                "isotonic": iso,
            },
        },
        OUT_BUNDLE,
    )

    print(f"Saved: {OUT_BUNDLE}")


if __name__ == "__main__":
    main()