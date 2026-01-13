import joblib
import numpy as np
import pandas as pd

from src.risk.score import risk_score_from_ecdf
from src.risk.policy import decision_from_prob
from src.explain.local_explain import local_occlusion_explain


FEATURE_COLS = [
    "amt_log",
    "city_pop_log",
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
    "cust_txn_count_1h_log",
    "cust_txn_count_24h_log",
    "cust_txn_count_7d_log",
    "merch_txn_count_train_log",
    "category_freq",
    "gender_is_m",
]


def build_matrix(df: pd.DataFrame, cat_freq: dict) -> tuple[np.ndarray, list[str]]:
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

    x = x[FEATURE_COLS]
    return x.to_numpy(dtype=np.float32), x.columns.tolist()


def score_transaction(row_df: pd.DataFrame, bundle: dict, policy: dict, explain: dict | None = None):
    base_model = bundle["base_model"]
    cat_freq = bundle["category_freq"]
    iso = bundle["calibrators"]["isotonic"]

    X, feature_names = build_matrix(row_df, cat_freq)

    p_raw = float(base_model.predict_proba(X)[:, 1][0])
    p_cal = float(iso.predict(np.array([p_raw], dtype=float))[0])

    x_map = np.array(policy["score_map"]["x"], dtype=float)
    cdf_map = np.array(policy["score_map"]["cdf"], dtype=float)
    score = float(risk_score_from_ecdf(np.array([p_raw], dtype=float), x_map, cdf_map)[0])

    t_review = float(policy["thresholds"]["t_review"])
    t_block = float(policy["thresholds"]["t_block"])
    decision = str(decision_from_prob(np.array([p_cal], dtype=float), t_review=t_review, t_block=t_block)[0])

    explanation = None
    if explain is not None:
        med = np.array(explain["feature_medians"], dtype=float)
        base_p, idxs, imps = local_occlusion_explain(base_model, X[0], med, top_k=8)
        explanation = [
            {"feature": feature_names[int(i)], "impact": float(imp)}
            for i, imp in zip(idxs, imps)
        ]

    return p_raw, p_cal, score, decision, explanation