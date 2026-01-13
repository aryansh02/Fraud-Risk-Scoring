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

PROCESSED_VAL = "data/processed/val_features.csv"
MODEL_PATH = "models/logreg_features.joblib"

TARGET_COL = "is_fraud"
TIME_COL = "trans_date_trans_time"


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def main() -> None:
    val_path = Path(PROCESSED_VAL)
    model_path = Path(MODEL_PATH)

    if not val_path.exists():
        raise FileNotFoundError("Missing val_features.csv. Run: python -m src.features.build_features")
    if not model_path.exists():
        raise FileNotFoundError("Missing model. Run: python -m src.models.train")

    df = pd.read_csv(val_path)
    y_true = df[TARGET_COL].astype(int).to_numpy()

    X = df.drop(columns=[TARGET_COL])
    if TIME_COL in X.columns:
        X = X.drop(columns=[TIME_COL])

    pipeline = joblib.load(model_path)
    y_prob = pipeline.predict_proba(X)[:, 1]

    ap = pr_auc(y_true, y_prob)
    base_rate = float(np.mean(y_true))

    cm_05 = confusion_at_threshold(y_true, y_prob, threshold=0.5).tolist()

    r_at_p10 = recall_at_min_precision(y_true, y_prob, min_precision=0.10)
    r_at_p20 = recall_at_min_precision(y_true, y_prob, min_precision=0.20)
    r_at_p50 = recall_at_min_precision(y_true, y_prob, min_precision=0.50)
    p_at_r50 = precision_at_min_recall(y_true, y_prob, min_recall=0.50)

    results = {
        "dataset": "validation_features",
        "rows": int(len(df)),
        "fraud_rate": base_rate,
        "pr_auc_avg_precision": ap,
        "confusion_matrix_threshold_0_5": cm_05,
        "recall_at_precision_ge_0_10": r_at_p10.__dict__,
        "recall_at_precision_ge_0_20": r_at_p20.__dict__,
        "recall_at_precision_ge_0_50": r_at_p50.__dict__,
        "precision_at_recall_ge_0_50": p_at_r50.__dict__,
    }

    print("\n[evaluate] Logistic Regression + behavioral features — Validation Results")
    print("----------------------------------------------------------------")
    print(f"Rows: {results['rows']:,}")
    print(f"Fraud rate: {results['fraud_rate']:.4f}")
    print(f"PR-AUC (Average Precision): {results['pr_auc_avg_precision']:.4f}")
    print(f"Confusion matrix @ 0.5 [[TN, FP],[FN, TP]]: {results['confusion_matrix_threshold_0_5']}")
    print()
    print(f"Recall @ Precision≥0.10: recall={r_at_p10.recall:.4f}, precision={r_at_p10.precision:.4f}, thr={r_at_p10.threshold:.4f}")
    print(f"Recall @ Precision≥0.20: recall={r_at_p20.recall:.4f}, precision={r_at_p20.precision:.4f}, thr={r_at_p20.threshold:.4f}")
    print(f"Recall @ Precision≥0.50: recall={r_at_p50.recall:.4f}, precision={r_at_p50.precision:.4f}, thr={r_at_p50.threshold:.4f}")
    print(f"Precision @ Recall≥0.50: precision={p_at_r50.precision:.4f}, recall={p_at_r50.recall:.4f}, thr={p_at_r50.threshold:.4f}")
    print("----------------------------------------------------------------\n")

    ensure_dir("reports")
    out_path = Path("reports") / "features_logreg_eval.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[evaluate] Saved: {out_path}")


if __name__ == "__main__":
    main()