from pathlib import Path
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_squared_error


BASE_DIR = Path(__file__).resolve().parent


def rmspe(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    eps = 1e-8
    return np.sqrt(np.mean(((y_true - y_pred) / (y_true + eps)) ** 2))


def main():
    data_path = BASE_DIR / "train_with_delta_ratio_features.csv"
    df = pd.read_csv(data_path)

    print("=" * 80)
    print("原始数据预览")
    print("=" * 80)
    print(df.head())
    print("\nshape:", df.shape)

    df = df.sort_values(["time_id", "stock_id"]).reset_index(drop=True)

    unique_time_ids = np.sort(df["time_id"].unique())

    print("\n" + "=" * 80)
    print("time_id 信息")
    print("=" * 80)
    print("唯一 time_id 数量：", len(unique_time_ids))
    print("最小 time_id：", unique_time_ids.min())
    print("最大 time_id：", unique_time_ids.max())

    n_time = len(unique_time_ids)
    train_end = int(n_time * 0.7)
    gap_end = int(n_time * 0.8)

    train_time_ids = unique_time_ids[:train_end]
    gap_time_ids = unique_time_ids[train_end:gap_end]
    valid_time_ids = unique_time_ids[gap_end:]

    print("\n" + "=" * 80)
    print("时间切分信息")
    print("=" * 80)
    print("训练集范围：", train_time_ids.min(), "->", train_time_ids.max())
    print("gap 范围   ：", gap_time_ids.min(), "->", gap_time_ids.max())
    print("验证集范围：", valid_time_ids.min(), "->", valid_time_ids.max())

    train_df = df[df["time_id"].isin(train_time_ids)].copy()
    valid_df = df[df["time_id"].isin(valid_time_ids)].copy()

    print("\n" + "=" * 80)
    print("样本数量")
    print("=" * 80)
    print("train_df shape:", train_df.shape)
    print("valid_df shape:", valid_df.shape)

    target_col = "target"
    drop_cols = ["row_id", "target", "stock_id", "time_id"]

    X_train = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns])
    y_train = train_df[target_col]

    X_valid = valid_df.drop(columns=[c for c in drop_cols if c in valid_df.columns])
    y_valid = valid_df[target_col]

    print("\n" + "=" * 80)
    print("特征矩阵信息")
    print("=" * 80)
    print("X_train shape:", X_train.shape)
    print("X_valid shape:", X_valid.shape)

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=4000,
        learning_rate=0.03,
        num_leaves=64,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        min_child_samples=20,
        random_state=42,
        n_jobs=-1
    )

    print("\n" + "=" * 80)
    print("开始训练 LightGBM baseline ...")
    print("=" * 80)

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="l2",
        callbacks=[
            lgb.early_stopping(stopping_rounds=150),
            lgb.log_evaluation(period=100)
        ]
    )

    y_pred = model.predict(X_valid)

    rmse = np.sqrt(mean_squared_error(y_valid, y_pred))
    score_rmspe = rmspe(y_valid, y_pred)

    print("\n" + "=" * 80)
    print("验证集结果（delta/ratio version）")
    print("=" * 80)
    print(f"Best iteration : {model.best_iteration_}")
    print(f"RMSE           : {rmse:.8f}")
    print(f"RMSPE          : {score_rmspe:.8f}")
    print(f"y_valid mean   : {y_valid.mean():.8f}")
    print(f"y_pred mean    : {np.mean(y_pred):.8f}")
    print(f"bias(y_pred-y) : {(np.mean(y_pred - y_valid)):.8f}")

    compare_df = pd.DataFrame({
        "y_true": y_valid.values[:50],
        "y_pred": y_pred[:50],
        "residual": y_pred[:50] - y_valid.values[:50]
    })

    print("\n" + "=" * 80)
    print("前50个真实值 vs 预测值")
    print("=" * 80)
    print(compare_df)

    feature_importance = pd.DataFrame({
        "feature": X_train.columns,
        "importance": model.feature_importances_
    }).sort_values(by="importance", ascending=False)

    print("\n" + "=" * 80)
    print("Top 50 特征重要性")
    print("=" * 80)
    print(feature_importance.head(50))

    feature_importance_path = BASE_DIR / "baseline_lgb_delta_ratio_feature_importance.csv"
    feature_importance.to_csv(feature_importance_path, index=False)

    compare_path = BASE_DIR / "baseline_lgb_delta_ratio_predictions_sample.csv"
    compare_df.to_csv(compare_path, index=False)

    metrics = {
        "best_iteration": int(model.best_iteration_),
        "rmse": float(rmse),
        "rmspe": float(score_rmspe),
        "y_valid_mean": float(y_valid.mean()),
        "y_pred_mean": float(np.mean(y_pred)),
        "prediction_bias": float(np.mean(y_pred - y_valid)),
        "train_time_range": [int(train_time_ids.min()), int(train_time_ids.max())],
        "gap_time_range": [int(gap_time_ids.min()), int(gap_time_ids.max())],
        "valid_time_range": [int(valid_time_ids.min()), int(valid_time_ids.max())],
        "train_shape": [int(train_df.shape[0]), int(train_df.shape[1])],
        "valid_shape": [int(valid_df.shape[0]), int(valid_df.shape[1])]
    }

    metrics_path = BASE_DIR / "baseline_lgb_delta_ratio_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print("已保存文件")
    print("=" * 80)
    print("特征重要性：", feature_importance_path)
    print("预测样本对比：", compare_path)
    print("指标文件：", metrics_path)


if __name__ == "__main__":
    main()