from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import city_target_encoding, get_lookups, make_features

DATA = Path("data")
NUM_COLS = [
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "distance", "log_distance", "inv_distance", "haversine_mi", "dlat", "dlon", "circuity",
    "weight_clean", "weight_per_mi", "mi_clean",
    "dow", "dom", "is_weekend", "is_month_end",
    "dow_sin", "dow_cos", "dom_sin", "dom_cos", "doy_sin", "doy_cos",
    "pickup_rpm_te", "delivery_rpm_te",
]
CAT_COLS = ["equipment"]
FEAT_COLS = NUM_COLS + CAT_COLS

FOLDS = [
    ("Aug 2025", "2025-08-01", "2025-09-01"),
    ("Sep 2025", "2025-09-01", "2025-10-01"),
    ("Oct 2025", "2025-10-01", "2025-11-01"),
]


def build_model(depth=7, lr=0.05, seed=42):
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])
    reg = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=250,
        learning_rate=lr,
        max_depth=depth,
        min_samples_leaf=25,
        l2_regularization=1.0,
        random_state=seed,
    )
    return Pipeline([("prep", prep), ("reg", reg)])


def run_cv(train_df, lookups):
    maes_all, maes_clean, mapes_clean, r2s_clean = [], [], [], []
    for label, start, end in FOLDS:
        tr = train_df[train_df["date"] < pd.Timestamp(start)].copy()
        va = train_df[(train_df["date"] >= pd.Timestamp(start)) & (train_df["date"] < pd.Timestamp(end))].copy()

        tr["rpm"] = tr["posted_rate"] / tr["distance"]
        va["rpm"] = va["posted_rate"] / va["distance"]

        tr_clean = tr[(tr["rpm"] >= 1.0) & (tr["rpm"] <= 4.0)].copy()
        p_te, d_te = city_target_encoding(tr_clean)

        x_tr = make_features(tr_clean, lookups, p_te, d_te)[FEAT_COLS]
        x_va = make_features(va, lookups, p_te, d_te)[FEAT_COLS]

        model = build_model(depth=7, lr=0.05, seed=42)
        model.fit(x_tr, tr_clean["rpm"])

        pred = np.clip(model.predict(x_va), 0.5, 6.0) * va["distance"].values
        y = va["posted_rate"].values
        mask = (va["rpm"] >= 1.0) & (va["rpm"] <= 4.0)

        mae_a = mean_absolute_error(y, pred)
        mae_c = mean_absolute_error(y[mask], pred[mask])
        mape_c = np.mean(np.abs((y[mask] - pred[mask]) / y[mask])) * 100
        r2_c = r2_score(y[mask], pred[mask])

        print(f"{label} | all MAE: ${mae_a:.2f} | clean MAE: ${mae_c:.2f} | MAPE: {mape_c:.2f}% | R2: {r2_c:.4f}")
        maes_all.append(mae_a)
        maes_clean.append(mae_c)
        mapes_clean.append(mape_c)
        r2s_clean.append(r2_c)

    print(
        f"AVG      | all MAE: ${np.mean(maes_all):.2f} | clean MAE: ${np.mean(maes_clean):.2f} "
        f"| MAPE: {np.mean(mapes_clean):.2f}% | R2: {np.mean(r2s_clean):.4f}"
    )


def main():
    train_df = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    val_df = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    dec_df = pd.read_csv(DATA / "december_chart_inputs.csv", parse_dates=["date"])

    lookups = get_lookups(train_df, val_df)
    print("Running 3-fold expanding-window CV...")
    run_cv(train_df, lookups)

    train_df["rpm"] = train_df["posted_rate"] / train_df["distance"]
    train_clean = train_df[(train_df["rpm"] >= 1.0) & (train_df["rpm"] <= 4.0)].copy()
    p_te, d_te = city_target_encoding(train_clean)

    x_full = make_features(train_clean, lookups, p_te, d_te)[FEAT_COLS]
    x_val = make_features(val_df, lookups, p_te, d_te)[FEAT_COLS]
    x_dec = make_features(dec_df, lookups, p_te, d_te, fill_missing_meta=True)[FEAT_COLS]

    configs = [(6, 0.05, 42), (7, 0.05, 101), (8, 0.045, 202)]
    val_preds, dec_preds = [], []
    for depth, lr, seed in configs:
        m = build_model(depth=depth, lr=lr, seed=seed)
        m.fit(x_full, train_clean["rpm"])
        val_preds.append(m.predict(x_val))
        dec_preds.append(m.predict(x_dec))

    val_rate = np.round(np.clip(np.mean(val_preds, axis=0), 0.5, 6.0) * val_df["distance"].values, 2)
    out_val = template[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].map(dict(zip(val_df["load_id"], val_rate)))
    out_val.to_csv("validation_predictions.csv", index=False)

    dec_rate = np.round(np.clip(np.mean(dec_preds, axis=0), 0.5, 6.0) * dec_df["distance"].values, 2)
    out_dec = dec_df.copy()
    out_dec["date"] = out_dec["date"].dt.strftime("%Y-%m-%d")
    out_dec["predicted_rate"] = dec_rate
    out_dec.to_csv(DATA / "december_chart_inputs.csv", index=False)

    print("Saved validation_predictions.csv and data/december_chart_inputs.csv")


if __name__ == "__main__":
    main()
