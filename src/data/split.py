from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class SplitConfig:
    raw_train_path: str = "data/raw/fraudTrain.csv"
    out_dir: str = "data/processed"
    time_col: str = "trans_date_trans_time"
    target_col: str = "is_fraud"
    train_frac: float = 0.80
    drop_cols: tuple[str, ...] = (
        "Unnamed: 0",
        "first",
        "last",
        "street",
        "trans_num",
        "unix_time",
        "dob",
        "city",
        "zip",
        "job",
        "state",
    )


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def add_time_features(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    dt = pd.to_datetime(df[time_col], errors="coerce")
    if dt.isna().any():
        raise ValueError(f"Failed to parse {int(dt.isna().sum())} rows in '{time_col}' as datetime.")
    df = df.copy()
    df[time_col] = dt
    df["hour"] = df[time_col].dt.hour.astype("int16")
    df["dayofweek"] = df[time_col].dt.dayofweek.astype("int16")
    df["is_weekend"] = (df["dayofweek"] >= 5).astype("int8")
    return df


def main(cfg: SplitConfig = SplitConfig()) -> None:
    raw_path = Path(cfg.raw_train_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing file: {raw_path.resolve()}")

    ensure_dir(cfg.out_dir)

    df = pd.read_csv(raw_path)

    required = {cfg.time_col, cfg.target_col, "cc_num", "merchant", "amt", "category", "gender", "city_pop"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = add_time_features(df, cfg.time_col)
    df = df.sort_values(cfg.time_col).reset_index(drop=True)

    drop_existing = [c for c in cfg.drop_cols if c in df.columns]
    df = df.drop(columns=drop_existing)

    df = df.dropna(subset=[cfg.time_col, cfg.target_col, "cc_num", "merchant", "amt", "category", "gender", "city_pop"])

    n = len(df)
    split_idx = int(n * cfg.train_frac)
    train_df = df.iloc[:split_idx].copy()
    val_df = df.iloc[split_idx:].copy()

    proc = Path(cfg.out_dir)
    train_raw_out = proc / "train_raw.csv"
    val_raw_out = proc / "val_raw.csv"
    train_df.to_csv(train_raw_out, index=False)
    val_df.to_csv(val_raw_out, index=False)

    baseline_cols = [
        "amt",
        "city_pop",
        "category",
        "gender",
        "hour",
        "dayofweek",
        "is_weekend",
        cfg.target_col,
        cfg.time_col,
    ]
    train_base_out = proc / "train_baseline.csv"
    val_base_out = proc / "val_baseline.csv"
    train_df[baseline_cols].to_csv(train_base_out, index=False)
    val_df[baseline_cols].to_csv(val_base_out, index=False)

    print(f"Train rows: {len(train_df):,} | Fraud rate: {train_df[cfg.target_col].mean():.4f}")
    print(f"Val rows: {len(val_df):,} | Fraud rate: {val_df[cfg.target_col].mean():.4f}")
    print(f"Wrote: {train_raw_out}")
    print(f"Wrote: {val_raw_out}")
    print(f"Wrote: {train_base_out}")
    print(f"Wrote: {val_base_out}")


if __name__ == "__main__":
    main()