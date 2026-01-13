import json
import joblib
import numpy as np
import pandas as pd

from src.explain.global_importance import permutation_importance_pr_auc
from src.explain.local_explain import local_occlusion_explain


VAL_PATH = "data/processed/val_features.csv"
BUNDLE_PATH = "models/hgb_with_calibration.joblib"

TARGET_COL = "is_fraud"
TIME_COL = "trans_date_trans_time"


def build_matrix(df, cat_freq):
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

    feature_names = x.columns.tolist()
    return x.to_numpy(dtype=np.float32), feature_names


def main():
    df = pd.read_csv(VAL_PATH)
    if TIME_COL in df.columns:
        df = df.drop(columns=[TIME_COL])

    y = df[TARGET_COL].astype(int).to_numpy()
    df = df.drop(columns=[TARGET_COL])

    bundle = joblib.load(BUNDLE_PATH)
    model = bundle["base_model"]
    cat_freq = bundle["category_freq"]

    X, feature_names = build_matrix(df, cat_freq)

    base_ap, importances = permutation_importance_pr_auc(model, X, y, n_repeats=2)
    order = np.argsort(importances)[::-1]

    feature_medians = np.median(X, axis=0)

    idx = np.random.randint(0, X.shape[0])
    base_p, top_idx, top_impacts = local_occlusion_explain(model, X[idx], feature_medians, top_k=10)

    out = {
        "global": {
            "baseline_pr_auc": float(base_ap),
            "top_features": [
                {"feature": feature_names[int(i)], "importance_drop": float(importances[int(i)])}
                for i in order[:20]
            ],
        },
        "local_example": {
            "row_index": int(idx),
            "base_model_prob": float(base_p),
            "top_drivers": [
                {"feature": feature_names[int(i)], "impact": float(imp)}
                for i, imp in zip(top_idx, top_impacts)
            ],
        },
        "feature_names": feature_names,
        "feature_medians": feature_medians.tolist(),
    }

    with open("reports/explainability.json", "w") as f:
        json.dump(out, f, indent=2)

    print("Saved: reports/explainability.json")
    print(json.dumps(out["global"]["top_features"][:10], indent=2))


if __name__ == "__main__":
    main()