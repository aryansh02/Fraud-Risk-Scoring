from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier


TRAIN_PATH = "data/processed/train_features.csv"
MODEL_PATH = "models/hgb_baseline.joblib"

TARGET_COL = "is_fraud"
TIME_COL = "trans_date_trans_time"


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def build_matrix(df: pd.DataFrame, cat_freq: dict) -> tuple[np.ndarray, np.ndarray]:
    x = pd.DataFrame(index=df.index)

    x["amt_log"] = np.log1p(df["amt"].astype(float))
    x["city_pop_log"] = np.log1p(df["city_pop"].astype(float))

    for c in [
        "hour",
        "dayofweek",
        "is_weekend",
        "cust_txn_count_1h",
        "cust_txn_count_24h",
        "cust_txn_count_7d",
        "cust_amt_mean_30d",
        "cust_amt_std_30d",
        "cust_amt_zscore_30d",
        "cust_has_history_30d",
        "geo_dist_km",
        "merch_txn_count_train",
        "merch_fraud_rate_train_smooth",
        "merch_has_history_train",
    ]:
        if c in df.columns:
            x[c] = df[c].astype(float)

    for c in [
        "cust_txn_count_1h",
        "cust_txn_count_24h",
        "cust_txn_count_7d",
        "merch_txn_count_train",
    ]:
        if c in x.columns:
            x[c + "_log"] = np.log1p(x[c])

    x["category_freq"] = df["category"].map(cat_freq).fillna(0.0).astype(float)
    x["gender_is_m"] = (df["gender"].astype(str).str.upper() == "M").astype(float)

    x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return x.to_numpy(dtype=np.float32), x.columns.to_numpy()


def main() -> None:
    train_path = Path(TRAIN_PATH)
    if not train_path.exists():
        raise FileNotFoundError("Missing train_features.csv. Run: python -m src.features.build_features")

    df = pd.read_csv(train_path)

    y = df[TARGET_COL].astype(int).to_numpy()
    if TIME_COL in df.columns:
        df = df.drop(columns=[TIME_COL])

    cat_freq = (df["category"].value_counts(normalize=True)).to_dict()
    X, feature_names = build_matrix(df, cat_freq)

    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    w_pos = n_neg / max(n_pos, 1)
    sample_weight = np.where(y == 1, w_pos, 1.0).astype(np.float32)

    model = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.05,
        max_iter=300,
        min_samples_leaf=50,
        random_state=42,
    )

    model.fit(X, y, sample_weight=sample_weight)

    ensure_dir("models")
    joblib.dump(
        {
            "model": model,
            "category_freq": cat_freq,
            "feature_names": feature_names.tolist(),
        },
        MODEL_PATH,
    )

    print(f"Train rows: {len(df):,} | Fraud rate: {float(y.mean()):.4f}")
    print(f"Saved model: {MODEL_PATH}")


if __name__ == "__main__":
    main()