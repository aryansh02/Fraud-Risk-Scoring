from __future__ import annotations

from pathlib import Path
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression


PROCESSED_TRAIN = "data/processed/train_features.csv"
MODEL_OUT = "models/logreg_features.joblib"

TARGET_COL = "is_fraud"
TIME_COL = "trans_date_trans_time"


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def main() -> None:
    train_path = Path(PROCESSED_TRAIN)
    if not train_path.exists():
        raise FileNotFoundError("Missing train_features.csv. Run: python -m src.features.build_features")

    df = pd.read_csv(train_path)

    y = df[TARGET_COL].astype(int)
    X = df.drop(columns=[TARGET_COL])

    drop_if_present = [TIME_COL]
    for c in drop_if_present:
        if c in X.columns:
            X = X.drop(columns=[c])

    categorical_candidates = ["category", "gender"]
    numeric_candidates = [
        "amt",
        "city_pop",
        "hour",
        "dayofweek",
        "is_weekend",
        "cust_txn_count_1h",
        "cust_txn_count_24h",
        "cust_txn_count_7d",
        "cust_amt_mean_30d",
        "cust_amt_std_30d",
        "cust_amt_zscore_30d",
        "merch_txn_count_30d",
        "merch_fraud_rate_30d",
        "geo_dist_km",
        "cust_has_history_30d",
        "merch_has_history_30d",
    ]

    categorical_features = [c for c in categorical_candidates if c in X.columns]
    numeric_features = [c for c in numeric_candidates if c in X.columns]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ],
        remainder="drop",
    )

    clf = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="saga",
        random_state=42,
    )

    pipeline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", clf),
    ])

    pipeline.fit(X, y)

    ensure_dir("models")
    joblib.dump(pipeline, MODEL_OUT)

    print(f"Train rows: {len(df):,} | Fraud rate: {float(y.mean()):.4f}")
    print(f"Saved model: {MODEL_OUT}")


if __name__ == "__main__":
    main()