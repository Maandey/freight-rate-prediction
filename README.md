# Freight Rate Prediction

Solution for Spotter ML assessment predicting posted_rate on 12,000 Nov-Dec 2025 loads.

## Setup

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    pip install scikit-learn

## Run

    python src/train.py
    python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv

## Outputs
- validation_predictions.csv (12,000 predictions)
- data/december_chart_inputs.csv (31 fixed Lexington -> Fort Wayne rows)
- scorer_results/candidate_december.png

## Approach
- Dropped quote_signal: flips between +0.99 and -0.99 correlation across train months and turns into noise in Aug, Nov, and Dec. Dropping it lowered Aug clean MAE from ~$83 to $32.94.
- Data cleaning: abs() on sign-flipped negative weights, train median imputation for missing weight, daily median imputation for missing market_index, and RPM outlier filtering [1.0, 4.0] on training folds only.
- Model: 3-model HistGradientBoostingRegressor ensemble (depths 6, 7, 8) trained on rate-per-mile with spatial features, cyclical dates, and smoothed city target encodings.

## Validation (3-Fold Expanding-Window CV)

| Fold | All-Row MAE | Clean MAE | Clean MAPE | Clean R2 |
| :--- | :--- | :--- | :--- | :--- |
| Aug 2025 | $82.93 | $32.94 | 1.50% | 0.9986 |
| Sep 2025 | $121.50 | $70.52 | 2.88% | 0.9946 |
| Oct 2025 | $112.94 | $52.55 | 2.28% | 0.9969 |
| Average | $105.79 | $52.00 | 2.22% | 0.9967 |
