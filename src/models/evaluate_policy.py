from __future__ import annotations

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from src.utils.metrics import precision_recall_curve
from src.risk.score import build_ecdf_map, risk_score_from_ecdf
from src.risk.policy import decision_from_prob


VAL_PATH = "data/processed/val_features.csv"
BUNDLE_PATH = "models/hgb_with_calibration.joblib"

TARGET_COL = "is_fraud"
TIME_COL = "trans_date_trans_time"

BLOCK_PRECISION_TARGET = 0.95
REVIEW_RATE_CAP = 0.02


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


def choose_block_threshold(y: np.ndarray, p: np.ndarray, target_precision: float) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    best = 1.0
    for pr, t in zip(prec[:-1], thr):
        if pr >= target_precision:
            best = float(t)
            break
    return best


def choose_review_threshold(p: np.ndarray, review_rate_cap: float) -> float:
    q = 1.0 - review_rate_cap
    return float(np.quantile(p, q))


def main() -> None:
    df = pd.read_csv(VAL_PATH)
    if TIME_COL in df.columns:
        df = df.drop(columns=[TIME_COL])

    y = df[TARGET_COL].astype(int).to_numpy()

    bundle = joblib.load(BUNDLE_PATH)
    base_model = bundle["base_model"]
    cat_freq = bundle["category_freq"]
    iso = bundle["calibrators"]["isotonic"]

    X = build_matrix(df, cat_freq)
    p_raw = base_model.predict_proba(X)[:, 1]
    p_cal = iso.predict(p_raw)

    t_block = choose_block_threshold(y, p_cal, BLOCK_PRECISION_TARGET)
    t_review = choose_review_threshold(p_cal, REVIEW_RATE_CAP)
    if t_review >= t_block:
        t_review = max(0.0, t_block - 1e-6)

    x_map, cdf_map = build_ecdf_map(p_raw)
    score = risk_score_from_ecdf(p_raw, x_map, cdf_map)
    decision = decision_from_prob(p_cal, t_review=t_review, t_block=t_block)

    def rate_and_precision(mask: np.ndarray) -> tuple[float, float]:
        if mask.sum() == 0:
            return 0.0, 0.0
        return float(mask.mean()), float(y[mask].mean())

    block_mask = decision == "BLOCK"
    review_mask = decision == "REVIEW"

    block_frac, block_precision = rate_and_precision(block_mask)
    review_frac, review_precision = rate_and_precision(review_mask)

    out = {
        "block_precision_target": BLOCK_PRECISION_TARGET,
        "review_rate_cap": REVIEW_RATE_CAP,
        "thresholds": {
            "t_review": t_review,
            "t_block": t_block,
        },
        "probability_source": "isotonic(p_raw)",
        "risk_score_source": "ecdf(p_raw)",
        "score_map": {
            "x": x_map.tolist(),
            "cdf": cdf_map.tolist(),
        },
        "decision_rates": {
            "approve": float(np.mean(decision == "APPROVE")),
            "review": float(np.mean(decision == "REVIEW")),
            "block": float(np.mean(decision == "BLOCK")),
        },
        "segment_quality": {
            "block": {"rate": block_frac, "precision": block_precision},
            "review": {"rate": review_frac, "precision": review_precision},
        },
        "score_summary": {
            "min": float(np.min(score)),
            "p50": float(np.median(score)),
            "p95": float(np.quantile(score, 0.95)),
            "max": float(np.max(score)),
        },
        "score_map_size": int(len(x_map)),
    }

    ensure_dir("reports")
    Path("reports/policy.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()