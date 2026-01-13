import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.app.predict import score_transaction


BUNDLE_PATH = "models/hgb_with_calibration.joblib"
POLICY_PATH = "reports/policy.json"
EXPLAIN_PATH = "reports/explainability.json"

VAL_FEATURES_PATH = "data/processed/val_features.csv"
TARGET_COL = "is_fraud"
TIME_COL = "trans_date_trans_time"


@st.cache_resource
def load_bundle():
    return joblib.load(BUNDLE_PATH)


@st.cache_resource
def load_policy():
    with open(POLICY_PATH, "r") as f:
        return json.load(f)


@st.cache_resource
def load_explain():
    with open(EXPLAIN_PATH, "r") as f:
        return json.load(f)


@st.cache_data
def load_val_df():
    df = pd.read_csv(VAL_FEATURES_PATH)
    if TIME_COL in df.columns:
        df = df.drop(columns=[TIME_COL])
    return df


def badge(decision: str) -> str:
    if decision == "APPROVE":
        return "✅ APPROVE"
    if decision == "REVIEW":
        return "🟠 REVIEW"
    return "🛑 BLOCK"


def format_policy_summary(policy: dict) -> dict:
    return {
        "APPROVE": f"p_cal < {policy['thresholds']['t_review']:.6f}",
        "REVIEW": f"{policy['thresholds']['t_review']:.6f} ≤ p_cal < {policy['thresholds']['t_block']:.6f}",
        "BLOCK": f"p_cal ≥ {policy['thresholds']['t_block']:.6f}",
        "Review rate cap": float(policy["review_rate_cap"]),
        "Block precision target": float(policy["block_precision_target"]),
    }


def style_driver_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Δ fraud probability"] = df["impact"].astype(float)
    df = df.drop(columns=["impact"])
    return df[["feature", "Δ fraud probability"]]


def main():
    st.set_page_config(page_title="Fraud Risk Scoring", layout="wide")
    st.title("Fraud Detection & Risk Scoring Dashboard")

    bundle = load_bundle()
    policy = load_policy()
    explain = load_explain()
    val_df = load_val_df()

    left, right = st.columns([1.05, 0.95])

    with left:
        st.subheader("Policy")
        st.write(format_policy_summary(policy))
        st.caption("p_cal is calibrated fraud probability. Risk score is percentile ranking of raw model risk (not probability).")

        with st.expander("Policy JSON", expanded=False):
            st.json(
                {
                    "t_review": policy["thresholds"]["t_review"],
                    "t_block": policy["thresholds"]["t_block"],
                    "risk_score_source": policy.get("risk_score_source"),
                    "probability_source": policy.get("probability_source"),
                }
            )

        st.subheader("Global feature importance (top 10)")
        gdf = pd.DataFrame(explain["global"]["top_features"][:10])
        gdf = gdf.rename(columns={"importance_drop": "PR-AUC drop"})
        st.dataframe(gdf, use_container_width=True)

    with right:
        st.subheader("Quick test")
        st.caption("Local explanation shows how neutralizing each feature to a typical value changes the model’s raw risk estimate.")
        if st.button("Score a random validation transaction"):
            idx = np.random.randint(0, len(val_df))
            row = val_df.iloc[[idx]].copy()
            y_true = int(row[TARGET_COL].iloc[0])
            row = row.drop(columns=[TARGET_COL])

            p_raw, p_cal, score, decision, drivers = score_transaction(row, bundle, policy, explain=explain)

            top = st.container()
            with top:
                st.write({"true_label": y_true})
                m1, m2 = st.columns(2)
                with m1:
                    st.metric("Calibrated Fraud Probability (p_cal)", f"{p_cal:.6f}")
                    st.metric("Decision", badge(decision))
                with m2:
                    st.metric("Risk Score (0–100)", f"{score:.2f}")
                    st.metric("Raw model risk (p_raw)", f"{p_raw:.6f}")

            if drivers is not None:
                ddf = pd.DataFrame(drivers)
                ddf = style_driver_df(ddf)

                def color_imp(v):
                    v = float(v)
                    if v > 0:
                        return "color: #ff4b4b"
                    if v < 0:
                        return "color: #2ecc71"
                    return ""

                st.subheader("Top drivers (local)")
                st.dataframe(
                    ddf.style.applymap(color_imp, subset=["Δ fraud probability"]),
                    use_container_width=True,
                )

    st.divider()
    st.subheader("Manual input")

    cats = sorted(val_df["category"].dropna().unique().tolist())

    base_col1, base_col2 = st.columns(2)
    with base_col1:
        amt = st.number_input("Amount", min_value=0.0, value=100.0, step=10.0)
        category = st.selectbox("Category", cats, index=0)
        hour = st.slider("Hour", 0, 23, 12)
        geo_dist_km = st.number_input("Geo distance (km)", min_value=0.0, value=5.0, step=1.0)
    with base_col2:
        city_pop = st.number_input("City population", min_value=0.0, value=50000.0, step=1000.0)
        gender = st.selectbox("Gender", ["M", "F"], index=0)
        dayofweek = st.slider("Day of week (0=Mon)", 0, 6, 2)
        is_weekend = st.selectbox("Weekend?", [0, 1], index=0)

    with st.expander("Advanced features", expanded=False):
        cust_txn_count_1h = st.number_input("Customer txn count (1h)", min_value=0.0, value=0.0, step=1.0)
        cust_txn_count_24h = st.number_input("Customer txn count (24h)", min_value=0.0, value=1.0, step=1.0)
        cust_txn_count_7d = st.number_input("Customer txn count (7d)", min_value=0.0, value=5.0, step=1.0)
        cust_amt_mean_30d = st.number_input("Customer amount mean (30d)", min_value=0.0, value=80.0, step=5.0)
        cust_amt_std_30d = st.number_input("Customer amount std (30d)", min_value=0.0, value=20.0, step=5.0)
        cust_amt_zscore_30d = st.number_input("Customer amount zscore (30d)", value=0.0, step=0.5)
        cust_has_history_30d = st.selectbox("Customer has history (30d)?", [0, 1], index=1)
        merch_txn_count_train = st.number_input("Merchant txn count (train)", min_value=0.0, value=1000.0, step=100.0)
        merch_fraud_rate_train_smooth = st.number_input(
            "Merchant fraud rate (smooth)", min_value=0.0, max_value=1.0, value=0.01, step=0.001, format="%.3f"
        )
        merch_has_history_train = st.selectbox("Merchant has history (train)?", [0, 1], index=1)

    if st.button("Score manual transaction"):
        row = pd.DataFrame(
            [
                {
                    "amt": amt,
                    "city_pop": city_pop,
                    "category": category,
                    "gender": gender,
                    "hour": hour,
                    "dayofweek": dayofweek,
                    "is_weekend": is_weekend,
                    "geo_dist_km": geo_dist_km,
                    "cust_txn_count_1h": cust_txn_count_1h,
                    "cust_txn_count_24h": cust_txn_count_24h,
                    "cust_txn_count_7d": cust_txn_count_7d,
                    "cust_amt_mean_30d": cust_amt_mean_30d,
                    "cust_amt_std_30d": cust_amt_std_30d,
                    "cust_amt_zscore_30d": cust_amt_zscore_30d,
                    "cust_has_history_30d": cust_has_history_30d,
                    "merch_txn_count_train": merch_txn_count_train,
                    "merch_fraud_rate_train_smooth": merch_fraud_rate_train_smooth,
                    "merch_has_history_train": merch_has_history_train,
                }
            ]
        )

        p_raw, p_cal, score, decision, drivers = score_transaction(row, bundle, policy, explain=explain)
        st.metric("Calibrated Fraud Probability (p_cal)", f"{p_cal:.6f}")
        st.metric("Risk Score (0–100)", f"{score:.2f}")
        st.metric("Decision", badge(decision))
        st.write({"raw_model_prob": p_raw})

        if drivers is not None:
            ddf = pd.DataFrame(drivers)
            ddf = style_driver_df(ddf)

            def color_imp(v):
                v = float(v)
                if v > 0:
                    return "color: #ff4b4b"
                if v < 0:
                    return "color: #2ecc71"
                return ""

            st.subheader("Top drivers (local)")
            st.dataframe(
                ddf.style.applymap(color_imp, subset=["Δ fraud probability"]),
                use_container_width=True,
            )


if __name__ == "__main__":
    main()