from pathlib import Path
import json
import itertools
import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.metrics import mean_squared_error


# =========================
# 0. 基础路径
# =========================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "train_with_delta_ratio_features.csv"


# =========================
# 1. 评估指标
# =========================
def rmspe(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    eps = 1e-8
    return np.sqrt(np.mean(((y_true - y_pred) / (y_true + eps)) ** 2))


# =========================
# 2. 构造快速版时间折
# =========================
def make_time_folds_fast(unique_time_ids, n_folds=2, train_ratio=0.6, valid_ratio=0.15, gap_ratio=0.05):
    """
    快速版：
    - 只做 2 折
    - 每折 train/gap/valid 都按时间顺序切
    """
    n_time = len(unique_time_ids)
    folds = []

    train_size = int(n_time * train_ratio)
    gap_size = int(n_time * gap_ratio)
    valid_size = int(n_time * valid_ratio)

    total_block = train_size + gap_size + valid_size
    if total_block >= n_time:
        raise ValueError("train_ratio + gap_ratio + valid_ratio 太大，超出时间轴长度。")

    max_start = n_time - total_block
    if n_folds == 1:
        starts = [0]
    else:
        starts = np.linspace(0, max_start, n_folds).astype(int)

    for i, start in enumerate(starts):
        train_start = start
        train_end = train_start + train_size

        gap_start = train_end
        gap_end = gap_start + gap_size

        valid_start = gap_end
        valid_end = valid_start + valid_size

        fold = {
            "fold_id": i + 1,
            "train_time_ids": unique_time_ids[train_start:train_end],
            "gap_time_ids": unique_time_ids[gap_start:gap_end],
            "valid_time_ids": unique_time_ids[valid_start:valid_end],
        }
        folds.append(fold)

    return folds


# =========================
# 3. 单组参数评估
# =========================
def evaluate_params(df, folds, feature_cols, params):
    fold_results = []

    for fold in folds:
        train_df = df[df["time_id"].isin(fold["train_time_ids"])].copy()
        valid_df = df[df["time_id"].isin(fold["valid_time_ids"])].copy()

        X_train = train_df[feature_cols]
        y_train = train_df["target"]

        X_valid = valid_df[feature_cols]
        y_valid = valid_df["target"]

        model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            num_leaves=params["num_leaves"],
            max_depth=params["max_depth"],
            min_child_samples=params["min_child_samples"],
            subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"],
            reg_alpha=params["reg_alpha"],
            reg_lambda=params["reg_lambda"],
            random_state=42,
            n_jobs=-1
        )

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_valid, y_valid)],
            eval_metric="l2",
            callbacks=[
                lgb.early_stopping(stopping_rounds=80),
                lgb.log_evaluation(period=0)
            ]
        )

        y_pred = model.predict(X_valid)

        fold_rmse = np.sqrt(mean_squared_error(y_valid, y_pred))
        fold_rmspe = rmspe(y_valid, y_pred)

        fold_results.append({
            "fold_id": fold["fold_id"],
            "best_iteration": int(model.best_iteration_),
            "rmse": float(fold_rmse),
            "rmspe": float(fold_rmspe),
            "train_time_range": [int(fold["train_time_ids"].min()), int(fold["train_time_ids"].max())],
            "valid_time_range": [int(fold["valid_time_ids"].min()), int(fold["valid_time_ids"].max())],
        })

    avg_rmse = float(np.mean([x["rmse"] for x in fold_results]))
    avg_rmspe = float(np.mean([x["rmspe"] for x in fold_results]))
    avg_best_iteration = int(np.mean([x["best_iteration"] for x in fold_results]))

    return {
        "params": params,
        "fold_results": fold_results,
        "avg_rmse": avg_rmse,
        "avg_rmspe": avg_rmspe,
        "avg_best_iteration": avg_best_iteration,
    }


# =========================
# 4. 用最优参数在最后一折重训并保存结果
# =========================
def train_best_model_and_save_importance(df, folds, feature_cols, best_params):
    last_fold = folds[-1]

    train_df = df[df["time_id"].isin(last_fold["train_time_ids"])].copy()
    valid_df = df[df["time_id"].isin(last_fold["valid_time_ids"])].copy()

    X_train = train_df[feature_cols]
    y_train = train_df["target"]

    X_valid = valid_df[feature_cols]
    y_valid = valid_df["target"]

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=best_params["n_estimators"],
        learning_rate=best_params["learning_rate"],
        num_leaves=best_params["num_leaves"],
        max_depth=best_params["max_depth"],
        min_child_samples=best_params["min_child_samples"],
        subsample=best_params["subsample"],
        colsample_bytree=best_params["colsample_bytree"],
        reg_alpha=best_params["reg_alpha"],
        reg_lambda=best_params["reg_lambda"],
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="l2",
        callbacks=[
            lgb.early_stopping(stopping_rounds=100),
            lgb.log_evaluation(period=100)
        ]
    )

    y_pred = model.predict(X_valid)

    rmse = np.sqrt(mean_squared_error(y_valid, y_pred))
    score_rmspe = rmspe(y_valid, y_pred)

    feature_importance = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_
    }).sort_values(by="importance", ascending=False)

    compare_df = pd.DataFrame({
        "y_true": y_valid.values[:50],
        "y_pred": y_pred[:50],
        "residual": y_pred[:50] - y_valid.values[:50]
    })

    feature_importance_path = BASE_DIR / "fast_best_lgb_feature_importance.csv"
    compare_path = BASE_DIR / "fast_best_lgb_predictions_sample.csv"
    metrics_path = BASE_DIR / "fast_best_lgb_metrics.json"

    feature_importance.to_csv(feature_importance_path, index=False)
    compare_df.to_csv(compare_path, index=False)

    metrics = {
        "best_params": best_params,
        "best_iteration": int(model.best_iteration_),
        "rmse": float(rmse),
        "rmspe": float(score_rmspe),
        "train_time_range": [int(last_fold["train_time_ids"].min()), int(last_fold["train_time_ids"].max())],
        "valid_time_range": [int(last_fold["valid_time_ids"].min()), int(last_fold["valid_time_ids"].max())],
        "train_shape": [int(train_df.shape[0]), int(train_df.shape[1])],
        "valid_shape": [int(valid_df.shape[0]), int(valid_df.shape[1])],
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    return feature_importance_path, compare_path, metrics_path


# =========================
# 5. 主流程
# =========================
def main():
    df = pd.read_csv(DATA_PATH)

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

    folds = make_time_folds_fast(
        unique_time_ids,
        n_folds=2,
        train_ratio=0.6,
        valid_ratio=0.15,
        gap_ratio=0.05
    )

    print("\n" + "=" * 80)
    print("快速版多折时间验证设置")
    print("=" * 80)
    for fold in folds:
        print(
            f"Fold {fold['fold_id']}: "
            f"train {fold['train_time_ids'].min()}->{fold['train_time_ids'].max()} | "
            f"gap {fold['gap_time_ids'].min()}->{fold['gap_time_ids'].max()} | "
            f"valid {fold['valid_time_ids'].min()}->{fold['valid_time_ids'].max()}"
        )

    drop_cols = ["row_id", "target", "stock_id", "time_id"]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    print("\n" + "=" * 80)
    print("特征数量")
    print("=" * 80)
    print(len(feature_cols))

    # -------------------------
    # 快速版参数网格：明显缩小
    # -------------------------
    param_grid = {
        "n_estimators": [1500, 2500],
        "learning_rate": [0.03],
        "num_leaves": [48, 64],
        "max_depth": [-1],
        "min_child_samples": [20, 40],
        "subsample": [0.8],
        "colsample_bytree": [0.8],
        "reg_alpha": [0.0, 0.1],
        "reg_lambda": [1.0],
    }

    keys = list(param_grid.keys())
    value_product = list(itertools.product(*param_grid.values()))

    print("\n" + "=" * 80)
    print("待评估参数组数（快速版）")
    print("=" * 80)
    print(len(value_product))

    all_results = []

    for i, values in enumerate(value_product, start=1):
        params = dict(zip(keys, values))

        print("\n" + "=" * 80)
        print(f"参数组 {i}/{len(value_product)}")
        print("=" * 80)
        print(params)

        result = evaluate_params(df, folds, feature_cols, params)

        print("各折 RMSPE:", [round(x["rmspe"], 6) for x in result["fold_results"]])
        print("平均 RMSPE:", round(result["avg_rmspe"], 6))
        print("平均 RMSE :", round(result["avg_rmse"], 6))
        print("平均 best_iteration:", result["avg_best_iteration"])

        all_results.append(result)

    summary_rows = []
    for r in all_results:
        row = r["params"].copy()
        row["avg_rmse"] = r["avg_rmse"]
        row["avg_rmspe"] = r["avg_rmspe"]
        row["avg_best_iteration"] = r["avg_best_iteration"]
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values(by="avg_rmspe", ascending=True)

    print("\n" + "=" * 80)
    print("Top 参数结果（快速版）")
    print("=" * 80)
    print(summary_df.head(10))

    summary_path = BASE_DIR / "fast_lgb_tuning_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    full_result_path = BASE_DIR / "fast_lgb_full_results.json"
    with open(full_result_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    best_result = min(all_results, key=lambda x: x["avg_rmspe"])
    best_params = best_result["params"]

    print("\n" + "=" * 80)
    print("最优参数（快速版）")
    print("=" * 80)
    print(best_params)
    print("最优平均 RMSPE:", best_result["avg_rmspe"])

    feature_importance_path, compare_path, metrics_path = train_best_model_and_save_importance(
        df, folds, feature_cols, best_params
    )

    print("\n" + "=" * 80)
    print("已保存文件")
    print("=" * 80)
    print("调参汇总：", summary_path)
    print("完整结果：", full_result_path)
    print("最优模型特征重要性：", feature_importance_path)
    print("最优模型预测样本：", compare_path)
    print("最优模型指标：", metrics_path)


if __name__ == "__main__":
    main()