import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.metrics import average_precision_score, confusion_matrix

from src.risk.score import risk_score_from_ecdf
from src.risk.policy import decision_from_prob


TEST_PATH = "data/processed/test_features.csv"
BUNDLE_PATH = "models/hgb_with_calibration.joblib"
POLICY_PATH = "reports/policy.json"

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


def ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_csv(TEST_PATH)
    if TIME_COL in df.columns:
        df = df.drop(columns=[TIME_COL])

    y = df[TARGET_COL].astype(int).to_numpy()
    df = df.drop(columns=[TARGET_COL])

    bundle = joblib.load(BUNDLE_PATH)
    model = bundle["base_model"]
    cat_freq = bundle["category_freq"]
    iso = bundle["calibrators"]["isotonic"]

    with open(POLICY_PATH, "r") as f:
        policy = json.load(f)

    X = build_matrix(df, cat_freq)

    p_raw = model.predict_proba(X)[:, 1].astype(float)
    p_cal = iso.predict(p_raw).astype(float)

    x_map = np.array(policy["score_map"]["x"], dtype=float)
    cdf_map = np.array(policy["score_map"]["cdf"], dtype=float)
    score = risk_score_from_ecdf(p_raw, x_map, cdf_map)

    t_review = float(policy["thresholds"]["t_review"])
    t_block = float(policy["thresholds"]["t_block"])
    decision = decision_from_prob(p_cal, t_review=t_review, t_block=t_block)

    ap_raw = float(average_precision_score(y, p_raw))
    ap_cal = float(average_precision_score(y, p_cal))

    y_hat_05 = (p_cal >= 0.5).astype(int)
    cm = confusion_matrix(y, y_hat_05)

    def seg_stats(mask):
        if mask.sum() == 0:
            return {"rate": 0.0, "precision": 0.0, "count": 0}
        return {
            "rate": float(mask.mean()),
            "precision": float(y[mask].mean()),
            "count": int(mask.sum()),
        }

    out = {
        "rows": int(len(y)),
        "fraud_rate": float(y.mean()),
        "pr_auc_raw": ap_raw,
        "pr_auc_calibrated": ap_cal,
        "confusion_matrix_at_0.5_pcal": {
            "TN": int(cm[0, 0]),
            "FP": int(cm[0, 1]),
            "FN": int(cm[1, 0]),
            "TP": int(cm[1, 1]),
        },
        "policy": {
            "t_review": t_review,
            "t_block": t_block,
        },
        "decision_rates": {
            "approve": float(np.mean(decision == "APPROVE")),
            "review": float(np.mean(decision == "REVIEW")),
            "block": float(np.mean(decision == "BLOCK")),
        },
        "segment_quality": {
            "approve": seg_stats(decision == "APPROVE"),
            "review": seg_stats(decision == "REVIEW"),
            "block": seg_stats(decision == "BLOCK"),
        },
        "score_summary": {
            "min": float(np.min(score)),
            "p50": float(np.median(score)),
            "p95": float(np.quantile(score, 0.95)),
            "max": float(np.max(score)),
        },
    }

    ensure_dir("reports")
    Path("reports/test_eval.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print("Saved: reports/test_eval.json")


if __name__ == "__main__":
    main()