import numpy as np
import pandas as pd


def haversine_miles(lat1, lon1, lat2, lon2):
    r = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def get_lookups(train_df, val_df):
    city_frames = [
        train_df[["pickup", "pickup_lat", "pickup_lon"]].rename(
            columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
        ),
        train_df[["delivery", "delivery_lat", "delivery_lon"]].rename(
            columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
        ),
        val_df[["pickup", "pickup_lat", "pickup_lon"]].rename(
            columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
        ),
        val_df[["delivery", "delivery_lat", "delivery_lon"]].rename(
            columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
        ),
    ]
    city_coords = pd.concat(city_frames).groupby("city").median()

    daily_mi = (
        pd.concat([train_df[["date", "market_index"]], val_df[["date", "market_index"]]])
        .groupby("date")["market_index"]
        .median()
        .to_dict()
    )

    return {
        "lat": city_coords["lat"].to_dict(),
        "lon": city_coords["lon"].to_dict(),
        "daily_mi": daily_mi,
        "weight_med": float(train_df["weight"].abs().median()),
        "mi_med": float(train_df["market_index"].median()),
    }


def city_target_encoding(train_df, smooth=20.0):
    global_mean = train_df["rpm"].mean()
    out = {}
    for col in ["pickup", "delivery"]:
        stats = train_df.groupby(col)["rpm"].agg(["count", "mean"])
        out[col] = (
            (stats["count"] * stats["mean"] + smooth * global_mean) / (stats["count"] + smooth)
            - global_mean
        ).to_dict()
    return out["pickup"], out["delivery"]


def make_features(df, lookups, pickup_te, delivery_te, fill_missing_meta=False):
    x = df.copy()

    if fill_missing_meta:
        x["pickup_lat"] = x["pickup"].map(lookups["lat"])
        x["pickup_lon"] = x["pickup"].map(lookups["lon"])
        x["delivery_lat"] = x["delivery"].map(lookups["lat"])
        x["delivery_lon"] = x["delivery"].map(lookups["lon"])
        x["market_index"] = x["date"].map(lookups["daily_mi"]).fillna(lookups["mi_med"])

    x["weight_clean"] = x["weight"].abs().fillna(lookups["weight_med"])
    x["mi_clean"] = (
        x["market_index"].fillna(x["date"].map(lookups["daily_mi"])).fillna(lookups["mi_med"])
    )

    hav = haversine_miles(x["pickup_lat"], x["pickup_lon"], x["delivery_lat"], x["delivery_lon"])
    x["haversine_mi"] = hav
    x["dlat"] = x["delivery_lat"] - x["pickup_lat"]
    x["dlon"] = x["delivery_lon"] - x["pickup_lon"]
    x["circuity"] = np.where(hav > 0, x["distance"] / hav, 1.0)
    x["log_distance"] = np.log1p(x["distance"])
    x["inv_distance"] = 100.0 / np.maximum(x["distance"], 10.0)
    x["weight_per_mi"] = x["weight_clean"] / np.maximum(x["distance"], 1.0)

    dow = x["date"].dt.dayofweek
    dom = x["date"].dt.day
    doy = x["date"].dt.dayofyear
    x["dow"] = dow
    x["dom"] = dom
    x["is_weekend"] = (dow >= 5).astype(float)
    x["is_month_end"] = (dom >= 26).astype(float)
    x["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    x["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    x["dom_sin"] = np.sin(2 * np.pi * dom / 31)
    x["dom_cos"] = np.cos(2 * np.pi * dom / 31)
    x["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    x["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    x["pickup_rpm_te"] = x["pickup"].map(pickup_te).fillna(0.0)
    x["delivery_rpm_te"] = x["delivery"].map(delivery_te).fillna(0.0)

    # quote_signal intentionally excluded (sign-flip & noise drift in Aug/Nov/Dec)
    return x
