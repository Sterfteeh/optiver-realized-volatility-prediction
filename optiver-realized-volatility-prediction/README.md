# Optiver Realized Volatility Prediction

A public showcase of a Kaggle-style quantitative research workflow for the Optiver Realized Volatility Prediction competition.

This repository is not a dump of raw data or intermediate CSVs. It focuses on the most reusable parts of the project: feature engineering from limit order book and trade data, leakage-aware time validation, and a compact record of the strongest local LightGBM results.

## What This Project Shows

- Multi-window microstructure feature engineering on Optiver book and trade data.
- A hypothesis-driven expansion from static window features to cross-window delta, ratio, and slope features.
- Time-aware model validation with an explicit gap between train and validation periods.
- Two-stage LightGBM tuning with fast walk-forward search followed by local refinement.

## Selected Public Artifacts

### Core code

- `make_30s_multi_window_feature.py`
  - Builds book and trade features for windows `600, 300, 150, 120, 90, 60, 45, 30` seconds.
- `make_delta_ratio_features.py`
  - Expands core microstructure signals with cross-window delta, ratio, and slope features.
- `train_baseline_lgb_time_gap_30s.py`
  - Establishes a leakage-aware baseline on the multi-window 30-second feature set.
- `train_baseline_lgb_time_gap_delta_ratio.py`
  - Tests whether cross-window dynamics improve the baseline.
- `tune_lgb_walk_forward_fast.py`
  - Runs a fast two-fold walk-forward grid search over a compact LightGBM parameter grid.
- `fine_tune_lgb_local.py`
  - Runs a narrower local search around the strongest region found in the fast sweep.

### Compact result artifacts

- `baseline_lgb_time_gap_30s_metrics.json`
- `baseline_lgb_delta_ratio_metrics.json`
- `fast_best_lgb_metrics.json`
- `fast_lgb_tuning_summary.csv`
- `local_tuned_lgb_feature_importance.csv`
- `local_tuned_lgb_metrics.json`
- `local_tuned_lgb_summary.csv`

## Research Idea

The core idea is that realized volatility is not only a function of the current order book state, but also of how market microstructure behaves across short and long horizons.

The project therefore has three layers:

1. Build standard microstructure features from book and trade data.
2. Repeat the same feature logic across multiple trailing windows.
3. Encode cross-window relationships so the model can learn whether the most recent 30 to 90 seconds are diverging from broader 150 to 300 second behavior.

## Feature Engineering Pipeline

### 1. Multi-window order book and trade features

For each `(stock_id, time_id)` pair, the feature builder computes statistics from book and trade parquet files.

Book-side signals include:

- weighted average price (`wap`)
- log return realized volatility
- log return standard deviation
- spread and relative price spread
- bid and ask size sum
- bid and ask size imbalance

Trade-side signals include:

- trade price statistics
- trade log return realized volatility
- trade size statistics
- order count statistics

These are aggregated over eight trailing windows:

- `600`
- `300`
- `150`
- `120`
- `90`
- `60`
- `45`
- `30`

This stage produces a training table with `251` total columns.

### 2. Cross-window delta, ratio, and slope features

The second stage targets 12 core signals such as:

- realized volatility
- return dispersion
- bid/ask size imbalance
- trade size and order count statistics

Across selected window pairs, it adds:

- delta features
- ratio features
- slope features

The expansion adds `264` new columns, taking the table from `251` to `515` total columns.

## Validation Design

The repository uses time-based validation rather than random shuffling.

### Single split baseline

The baseline scripts sort by `time_id` and use:

- first `70%` of time buckets for training
- middle `10%` as a gap
- last `20%` for validation

The explicit gap is important for this competition setting because adjacent market periods are highly autocorrelated.

### Walk-forward tuning

The tuning scripts use two chronological folds with:

- `60%` training
- `5%` gap
- `15%` validation

The final reported tuned holdout metrics come from the last walk-forward fold. The average cross-validation scores are reported separately in the tuning summary CSVs.

## Experiment Summary

| Experiment | Feature set | Validation design | RMSPE | Notes |
| --- | --- | --- | ---: | --- |
| Baseline 30s multi-window | 30-second multi-window features | Single 70/10/20 split | `0.293088` | `247` model features |
| Baseline + delta/ratio | Multi-window + cross-window dynamics | Single 70/10/20 split | `0.292903` | `511` model features |
| Fast walk-forward tuned | Same delta/ratio feature set | 2-fold walk-forward, best last fold | `0.284715` | Best fast-search params |
| Local tuned model | Same delta/ratio feature set | 2-fold walk-forward, best local region | `0.284965` | Final local search holdout |

Additional comparison points:

- Adding delta and ratio features improved single-split RMSPE from `0.293088` to `0.292903`.
- The absolute gain is `0.000185`, or about `0.063%`.
- The best average walk-forward RMSPE in the fast sweep was `0.283771` across `16` parameter sets.
- The best average walk-forward RMSPE in the local search was `0.282763` across `72` parameter sets.
- The local search improved average walk-forward RMSPE by `0.001008`, or about `0.355%`, relative to the best fast sweep result.

## Strongest Published Checkpoints

### Best average walk-forward result

From `local_tuned_lgb_summary.csv` and `local_tuned_lgb_metrics.json`:

- best average walk-forward `RMSPE`: `0.282763`
- last-fold holdout `RMSPE`: `0.28496491`
- `best_iteration`: `1215`

Associated parameters:

- `n_estimators=2000`
- `learning_rate=0.03`
- `num_leaves=40`
- `max_depth=-1`
- `min_child_samples=40`
- `subsample=0.8`
- `colsample_bytree=0.8`
- `reg_alpha=0.0`
- `reg_lambda=1.0`

### Best last-fold holdout result

From `fast_best_lgb_metrics.json`:

- last-fold holdout `RMSPE`: `0.28471496`
- `best_iteration`: `1346`

This split is the last fold of the fast walk-forward search and is slightly better on that specific holdout window, while the local search is stronger on average across walk-forward validation.

## Feature Importance Highlights

The strongest features in the final tuned model are still dominated by volatility and spread signals across longer windows, especially:

- `log_return_realized_volatility_w600`
- `log_return_std_w300`
- `spread_max_w300`
- `log_return_realized_volatility_w300`
- `trade_size_mean_w600`

An important qualitative takeaway is that after adding cross-window features, short-vs-long imbalance ratios also appear among high-importance variables, which supports the original hypothesis that recent microstructure changes carry incremental signal beyond static level features.

## Reproducing The Workflow

1. Put the original Kaggle Optiver files in the project directory.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Build multi-window features:

```bash
python make_30s_multi_window_feature.py
```

4. Build delta and ratio features:

```bash
python make_delta_ratio_features.py
```

5. Run the baseline:

```bash
python train_baseline_lgb_time_gap_30s.py
python train_baseline_lgb_time_gap_delta_ratio.py
```

6. Run fast search and local tuning:

```bash
python tune_lgb_walk_forward_fast.py
python fine_tune_lgb_local.py
```

## Notes

- Raw competition data and large intermediate CSVs are intentionally excluded from version control.
- The numbers in this repository are local validation results, not Kaggle public leaderboard scores.
- Single-split baseline metrics and walk-forward tuned metrics are both useful, but they are not perfectly apples-to-apples because the validation windows differ.
