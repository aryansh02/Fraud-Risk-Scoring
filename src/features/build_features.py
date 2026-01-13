from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureConfig:
    processed_dir: str = "data/processed"
    time_col: str = "trans_date_trans_time"
    target_col: str = "is_fraud"
    win_1h: str = "1h"
    win_24h: str = "24h"
    win_7d: str = "7d"
    win_30d: str = "30d"
    prior_k: float = 50.0


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    r = 6371.0
    lat1 = np.radians(lat1.astype(float))
    lon1 = np.radians(lon1.astype(float))
    lat2 = np.radians(lat2.astype(float))
    lon2 = np.radians(lon2.astype(float))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return r * c


def compute_customer_rollups(df: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    g = df.groupby("cc_num", sort=False)

    s1 = g.rolling(cfg.win_1h, on=cfg.time_col, closed="left")["amt"].count().reset_index(level=0, drop=True)
    s2 = g.rolling(cfg.win_24h, on=cfg.time_col, closed="left")["amt"].count().reset_index(level=0, drop=True)
    s3 = g.rolling(cfg.win_7d, on=cfg.time_col, closed="left")["amt"].count().reset_index(level=0, drop=True)

    m1 = g.rolling(cfg.win_30d, on=cfg.time_col, closed="left")["amt"].mean().reset_index(level=0, drop=True)
    sd1 = g.rolling(cfg.win_30d, on=cfg.time_col, closed="left")["amt"].std().reset_index(level=0, drop=True)

    df["cust_txn_count_1h"] = s1.to_numpy(dtype="float32")
    df["cust_txn_count_24h"] = s2.to_numpy(dtype="float32")
    df["cust_txn_count_7d"] = s3.to_numpy(dtype="float32")
    df["cust_amt_mean_30d"] = m1.to_numpy(dtype="float32")
    df["cust_amt_std_30d"] = sd1.to_numpy(dtype="float32")

    std = pd.Series(df["cust_amt_std_30d"]).replace(0.0, np.nan).to_numpy()
    z = (df["amt"].to_numpy(dtype="float32") - df["cust_amt_mean_30d"].to_numpy(dtype="float32")) / std
    z = np.where(np.isfinite(z), z, np.nan).astype("float32")
    df["cust_amt_zscore_30d"] = z

    return df


def compute_geo_distance(df: pd.DataFrame) -> pd.DataFrame:
    required = {"lat", "long", "merch_lat", "merch_long"}
    if not required.issubset(df.columns):
        df["geo_dist_km"] = 0.0
        return df
    df["geo_dist_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"]).astype("float32")
    return df


def fill_nas(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "cust_txn_count_1h",
        "cust_txn_count_24h",
        "cust_txn_count_7d",
        "cust_amt_mean_30d",
        "cust_amt_std_30d",
        "cust_amt_zscore_30d",
        "geo_dist_km",
        "merch_txn_count_train",
        "merch_fraud_rate_train_smooth",
    ]
    for c in cols:
        if c in df.columns:
            df[c] = pd.Series(df[c]).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype="float32")
    return df


def build_time_features(df: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    df = df.copy()
    df[cfg.time_col] = pd.to_datetime(df[cfg.time_col], errors="coerce")
    if df[cfg.time_col].isna().any():
        raise ValueError("Datetime parse failed for some rows.")
    df = df.sort_values(cfg.time_col).reset_index(drop=True)
    df = compute_customer_rollups(df, cfg)
    df = compute_geo_distance(df)
    df["cust_has_history_30d"] = (pd.Series(df["cust_amt_mean_30d"]).fillna(0.0).to_numpy() > 0).astype("int8")
    return df


def merchant_stats_from_train(train_df: pd.DataFrame, cfg: FeatureConfig) -> tuple[dict, dict]:
    fraud_rate = train_df.groupby("merchant")[cfg.target_col].mean().to_dict()
    txn_count = train_df.groupby("merchant")[cfg.target_col].size().to_dict()
    return fraud_rate, txn_count


def apply_smoothed_merchant_prior(df: pd.DataFrame, fraud_rate: dict, txn_count: dict, global_rate: float, k: float) -> pd.DataFrame:
    df = df.copy()
    cnt = df["merchant"].map(txn_count).fillna(0.0).astype(float)
    fr = df["merchant"].map(fraud_rate).fillna(global_rate).astype(float)
    smooth = (cnt * fr + k * global_rate) / (cnt + k)
    df["merch_txn_count_train"] = cnt.astype("float32")
    df["merch_fraud_rate_train_smooth"] = smooth.astype("float32")
    df["merch_has_history_train"] = (cnt.to_numpy() > 0).astype("int8")
    return df


def model_ready(df: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    drop_cols = []
    for c in ["cc_num", "merchant", "lat", "long", "merch_lat", "merch_long"]:
        if c in df.columns:
            drop_cols.append(c)
    df = df.drop(columns=drop_cols)

    keep = [
        "amt",
        "city_pop",
        "category",
        "gender",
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
        cfg.target_col,
        cfg.time_col,
    ]
    keep_existing = [c for c in keep if c in df.columns]
    return df[keep_existing]


def main(cfg: FeatureConfig = FeatureConfig()) -> None:
    proc = Path(cfg.processed_dir)
    train_raw = proc / "train_raw.csv"
    val_raw = proc / "val_raw.csv"

    if not train_raw.exists() or not val_raw.exists():
        raise FileNotFoundError("Missing train_raw.csv or val_raw.csv. Run: python -m src.data.split")

    train_df = pd.read_csv(train_raw)
    val_df = pd.read_csv(val_raw)

    fraud_rate_map, txn_count_map = merchant_stats_from_train(train_df, cfg)
    global_rate = float(train_df[cfg.target_col].mean())

    train_feat = build_time_features(train_df, cfg)
    train_feat = apply_smoothed_merchant_prior(train_feat, fraud_rate_map, txn_count_map, global_rate, cfg.prior_k)
    train_feat = fill_nas(train_feat)
    train_feat = model_ready(train_feat, cfg)

    train_df2 = train_df.copy()
    train_df2["_origin"] = "train"
    val_df2 = val_df.copy()
    val_df2["_origin"] = "val"

    combined = pd.concat([train_df2, val_df2], axis=0, ignore_index=True)
    combined[cfg.time_col] = pd.to_datetime(combined[cfg.time_col], errors="coerce")
    combined = combined.sort_values(cfg.time_col).reset_index(drop=True)

    combined_time_feat = build_time_features(combined.drop(columns=["_origin"]), cfg)
    combined_time_feat["_origin"] = combined["_origin"].to_numpy()

    val_feat = combined_time_feat[combined_time_feat["_origin"] == "val"].drop(columns=["_origin"]).reset_index(drop=True)
    val_feat = apply_smoothed_merchant_prior(val_feat, fraud_rate_map, txn_count_map, global_rate, cfg.prior_k)
    val_feat = fill_nas(val_feat)
    val_feat = model_ready(val_feat, cfg)

    ensure_dir(cfg.processed_dir)
    train_out = proc / "train_features.csv"
    val_out = proc / "val_features.csv"
    train_feat.to_csv(train_out, index=False)
    val_feat.to_csv(val_out, index=False)

    print(f"Wrote: {train_out}")
    print(f"Wrote: {val_out}")
    print(f"Train feature rows: {len(train_feat):,}")
    print(f"Val feature rows: {len(val_feat):,}")


if __name__ == "__main__":
    main()