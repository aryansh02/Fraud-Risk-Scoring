from __future__ import annotations

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from src.utils.metrics import (
    pr_auc,
    confusion_at_threshold,
    recall_at_min_precision,
    precision_at_min_recall,
)


VAL_PATH = "data/processed/val_features.csv"
MODEL_PATH = "models/hgb_baseline.joblib"

TARGET_COL = "is_fraud"
TIME_COL = "trans_date_trans_time"


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def build_matrix(df: pd.DataFrame, cat_freq: dict) -> np.ndarray:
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
    return x.to_numpy(dtype=np.float32)


def main() -> None:
    val_path = Path(VAL_PATH)
    model_path = Path(MODEL_PATH)

    if not val_path.exists():
        raise FileNotFoundError("Missing val_features.csv. Run: python -m src.features.build_features")
    if not model_path.exists():
        raise FileNotFoundError("Missing model. Run: python -m src.models.train_hgb")

    bundle = joblib.load(model_path)
    model = bundle["model"]
    cat_freq = bundle["category_freq"]

    df = pd.read_csv(val_path)
    y_true = df[TARGET_COL].astype(int).to_numpy()
    if TIME_COL in df.columns:
        df = df.drop(columns=[TIME_COL])

    X = build_matrix(df, cat_freq)
    y_prob = model.predict_proba(X)[:, 1]

    ap = pr_auc(y_true, y_prob)
    base_rate = float(np.mean(y_true))
    cm_05 = confusion_at_threshold(y_true, y_prob, threshold=0.5).tolist()

    r_at_p10 = recall_at_min_precision(y_true, y_prob, min_precision=0.10)
    r_at_p20 = recall_at_min_precision(y_true, y_prob, min_precision=0.20)
    r_at_p50 = recall_at_min_precision(y_true, y_prob, min_precision=0.50)
    p_at_r50 = precision_at_min_recall(y_true, y_prob, min_recall=0.50)

    results = {
        "dataset": "validation_hgb",
        "rows": int(len(df)),
        "fraud_rate": base_rate,
        "pr_auc_avg_precision": ap,
        "confusion_matrix_threshold_0_5": cm_05,
        "recall_at_precision_ge_0_10": r_at_p10.__dict__,
        "recall_at_precision_ge_0_20": r_at_p20.__dict__,
        "recall_at_precision_ge_0_50": r_at_p50.__dict__,
        "precision_at_recall_ge_0_50": p_at_r50.__dict__,
    }

    print("\n[evaluate] HistGradientBoosting — Validation Results")
    print("---------------------------------------------------")
    print(f"Rows: {results['rows']:,}")
    print(f"Fraud rate: {results['fraud_rate']:.4f}")
    print(f"PR-AUC (Average Precision): {results['pr_auc_avg_precision']:.4f}")
    print(f"Confusion matrix @ 0.5 [[TN, FP],[FN, TP]]: {results['confusion_matrix_threshold_0_5']}")
    print()
    print(f"Recall @ Precision≥0.10: recall={r_at_p10.recall:.4f}, precision={r_at_p10.precision:.4f}, thr={r_at_p10.threshold:.4f}")
    print(f"Recall @ Precision≥0.20: recall={r_at_p20.recall:.4f}, precision={r_at_p20.precision:.4f}, thr={r_at_p20.threshold:.4f}")
    print(f"Recall @ Precision≥0.50: recall={r_at_p50.recall:.4f}, precision={r_at_p50.precision:.4f}, thr={r_at_p50.threshold:.4f}")
    print(f"Precision @ Recall≥0.50: precision={p_at_r50.precision:.4f}, recall={p_at_r50.recall:.4f}, thr={p_at_r50.threshold:.4f}")
    print("---------------------------------------------------\n")

    ensure_dir("reports")
    out_path = Path("reports") / "hgb_eval.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[evaluate] Saved: {out_path}")


if __name__ == "__main__":
    main()