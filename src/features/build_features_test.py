import numpy as np
import pandas as pd


TRAIN_RAW = "data/raw/fraudTrain.csv"
TEST_RAW = "data/raw/fraudTest.csv"
OUT_TEST = "data/processed/test_features.csv"

TIME_COL = "trans_date_trans_time"
TARGET_COL = "is_fraud"
MERCH_COL = "merchant"
CUST_COL = "cc_num"
LAT_COL = "lat"
LON_COL = "long"
MLAT_COL = "merch_lat"
MLON_COL = "merch_long"


def add_time_parts(df):
    ts = pd.to_datetime(df[TIME_COL])
    df["hour"] = ts.dt.hour.astype(int)
    df["dayofweek"] = ts.dt.dayofweek.astype(int)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    return df


def haversine_km(lat1, lon1, lat2, lon2):
    lat1 = np.radians(lat1.astype(float))
    lon1 = np.radians(lon1.astype(float))
    lat2 = np.radians(lat2.astype(float))
    lon2 = np.radians(lon2.astype(float))

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * (np.sin(dlon / 2.0) ** 2)
    c = 2 * np.arcsin(np.sqrt(a))
    return 6371.0 * c


def add_geo_distance(df):
    df["geo_dist_km"] = haversine_km(df[LAT_COL], df[LON_COL], df[MLAT_COL], df[MLON_COL])
    df["geo_dist_km"] = df["geo_dist_km"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


def merchant_priors_from_train(train_df, alpha=20.0):
    g = train_df.groupby(MERCH_COL)[TARGET_COL].agg(["count", "sum"]).reset_index()
    g = g.rename(columns={"count": "merch_txn_count_train", "sum": "merch_fraud_count_train"})
    global_rate = float(train_df[TARGET_COL].mean())

    g["merch_fraud_rate_train_smooth"] = (g["merch_fraud_count_train"] + alpha * global_rate) / (g["merch_txn_count_train"] + alpha)
    g["merch_has_history_train"] = 1
    return g[[MERCH_COL, "merch_txn_count_train", "merch_fraud_rate_train_smooth", "merch_has_history_train"]], global_rate


def compute_customer_rollups(df):
    df = df.sort_values([CUST_COL, TIME_COL]).reset_index(drop=True)
    ts = pd.to_datetime(df[TIME_COL])
    df["_ts"] = ts.values.astype("datetime64[ns]")

    df["_row_id"] = df.index.to_numpy()

    df["cust_txn_count_1h"] = 0.0
    df["cust_txn_count_24h"] = 0.0
    df["cust_txn_count_7d"] = 0.0

    df["cust_amt_mean_30d"] = 0.0
    df["cust_amt_std_30d"] = 0.0
    df["cust_amt_zscore_30d"] = 0.0
    df["cust_has_history_30d"] = 0

    for _, sub in df.groupby(CUST_COL, sort=False):
        t = sub["_ts"].to_numpy()
        a = sub["amt"].to_numpy(dtype=float)
        r = sub["_row_id"].to_numpy()

        def window_count(delta):
            out = np.zeros_like(a, dtype=float)
            left = 0
            for i in range(len(a)):
                while left < i and t[i] - t[left] > np.timedelta64(delta, "s"):
                    left += 1
                out[i] = float(i - left)
            return out

        c1h = window_count(3600)
        c24h = window_count(86400)
        c7d = window_count(7 * 86400)

        mean30 = np.zeros_like(a, dtype=float)
        std30 = np.zeros_like(a, dtype=float)
        z30 = np.zeros_like(a, dtype=float)
        has30 = np.zeros_like(a, dtype=int)

        left = 0
        for i in range(len(a)):
            while left < i and t[i] - t[left] > np.timedelta64(30 * 86400, "s"):
                left += 1
            hist = a[left:i]
            if hist.size == 0:
                mean30[i] = 0.0
                std30[i] = 0.0
                z30[i] = 0.0
                has30[i] = 0
            else:
                m = float(hist.mean())
                s = float(hist.std(ddof=0))
                mean30[i] = m
                std30[i] = s
                has30[i] = 1
                if s > 0:
                    z30[i] = (a[i] - m) / s
                else:
                    z30[i] = 0.0

        df.loc[r, "cust_txn_count_1h"] = c1h
        df.loc[r, "cust_txn_count_24h"] = c24h
        df.loc[r, "cust_txn_count_7d"] = c7d
        df.loc[r, "cust_amt_mean_30d"] = mean30
        df.loc[r, "cust_amt_std_30d"] = std30
        df.loc[r, "cust_amt_zscore_30d"] = z30
        df.loc[r, "cust_has_history_30d"] = has30

    df = df.drop(columns=["_ts", "_row_id"])
    return df


def main():
    train = pd.read_csv(TRAIN_RAW)
    test = pd.read_csv(TEST_RAW)

    train = add_time_parts(train)
    test = add_time_parts(test)

    train = add_geo_distance(train)
    test = add_geo_distance(test)

    merch_tbl, global_rate = merchant_priors_from_train(train, alpha=20.0)

    test = test.merge(merch_tbl, on=MERCH_COL, how="left")
    test["merch_txn_count_train"] = test["merch_txn_count_train"].fillna(0.0)
    test["merch_fraud_rate_train_smooth"] = test["merch_fraud_rate_train_smooth"].fillna(global_rate)
    test["merch_has_history_train"] = test["merch_has_history_train"].fillna(0).astype(int)

    test = compute_customer_rollups(test)

    keep = [
        TIME_COL,
        TARGET_COL,
        "amt",
        "city_pop",
        "category",
        "gender",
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

    test_out = test[keep].copy()
    test_out.to_csv(OUT_TEST, index=False)

    print(f"Wrote: {OUT_TEST}")
    print(f"Test rows: {len(test_out)} | Fraud rate: {test_out[TARGET_COL].mean():.4f}")


if __name__ == "__main__":
    main()