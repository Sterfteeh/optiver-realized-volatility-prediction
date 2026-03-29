# Optiver Realized Volatility Prediction

This repository contains a local LightGBM workflow for the Kaggle Optiver Realized Volatility Prediction task. The project builds multi-window 30-second order book and trade features, adds delta and ratio features across windows, and trains a time-aware validation baseline plus a locally tuned LightGBM model.

## Files

```text
optiver-realized-volatility-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── make_30s_multi_window_feature.py
├── make_delta_ratio_features.py
├── train_baseline_lgb_time_gap_delta_ratio.py
├── fine_tune_lgb_local.py
├── local_tuned_lgb_metrics.json
└── local_tuned_lgb_summary.csv
```

## Workflow

1. Run `make_30s_multi_window_feature.py` to build multi-window 30-second book and trade features from the Optiver parquet files.
2. Run `make_delta_ratio_features.py` to generate cross-window delta, ratio, and slope features.
3. Run `train_baseline_lgb_time_gap_delta_ratio.py` to train a time-split LightGBM baseline with a gap between train and validation windows.
4. Run `fine_tune_lgb_local.py` to search a local parameter grid and save the tuned model metrics summary.

## Local Tuned Result

- `best_iteration`: 1215
- `rmse`: 0.00118444
- `rmspe`: 0.28496491
- `train_shape`: 257356 x 515
- `valid_shape`: 64284 x 515

The full tuning table is stored in `local_tuned_lgb_summary.csv`, and the selected configuration plus evaluation metrics are stored in `local_tuned_lgb_metrics.json`.

## Notes

- Large raw datasets and generated feature matrices are excluded from version control.
- The scripts assume the original Optiver competition files are present locally in the same project directory.
