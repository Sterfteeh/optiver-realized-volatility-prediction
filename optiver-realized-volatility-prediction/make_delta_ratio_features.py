from pathlib import Path
import numpy as np
import pandas as pd


# =========================
# 0. 基础路径
# =========================
BASE_DIR = Path(__file__).resolve().parent
INPUT_PATH = BASE_DIR / "train_with_30s_multi_window_features.csv"
OUTPUT_PATH = BASE_DIR / "train_with_delta_ratio_features.csv"


# =========================
# 1. 安全除法
# =========================
def safe_ratio(a: pd.Series, b: pd.Series, eps: float = 1e-8) -> pd.Series:
    return a / (b + eps)


# =========================
# 2. 添加差分与比率特征
# =========================
def add_delta_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # --------------------------------------------------
    # 2.1 你当前最值得增强的核心特征
    # 这些名字必须和你现有的 30s 多窗口特征表列名一致
    # --------------------------------------------------
    core_features = [
        "log_return_realized_volatility",
        "log_return_std",
        "bid_ask_size_sum_mean",
        "bid_ask_size_sum_std",
        "bid_ask_size_imbalance_mean",
        "bid_ask_size_imbalance_std",
        "trade_trade_log_return_realized_volatility",
        "trade_trade_log_return_std",
        "trade_size_mean",
        "trade_size_std",
        "trade_order_count_sum",
        "trade_order_count_mean",
    ]

    # --------------------------------------------------
    # 2.2 重点做这些窗口组合
    # 你现在已经验证到 30 秒比较有效
    # 所以重点构造短中长之间的关系
    # --------------------------------------------------
    window_pairs = [
        (30, 45),
        (30, 60),
        (30, 90),
        (30, 150),
        (30, 300),
        (45, 90),
        (60, 150),
        (90, 300),
        (150, 300),
    ]

    added_cols = []

    for feat in core_features:
        for w_small, w_large in window_pairs:
            col_small = f"{feat}_w{w_small}"
            col_large = f"{feat}_w{w_large}"

            if col_small in out.columns and col_large in out.columns:
                # 差分特征
                delta_col = f"{feat}_delta_w{w_small}_w{w_large}"
                out[delta_col] = out[col_small] - out[col_large]
                added_cols.append(delta_col)

                # 比率特征
                ratio_col = f"{feat}_ratio_w{w_small}_w{w_large}"
                out[ratio_col] = safe_ratio(out[col_small], out[col_large])
                added_cols.append(ratio_col)

    # --------------------------------------------------
    # 2.3 再补一类：短窗口相对长窗口的“变化斜率感”
    # 用差值除以窗口长度差，近似表示变化速度
    # --------------------------------------------------
    for feat in core_features:
        slope_pairs = [
            (30, 150),
            (30, 300),
            (60, 150),
            (90, 300),
        ]

        for w_small, w_large in slope_pairs:
            col_small = f"{feat}_w{w_small}"
            col_large = f"{feat}_w{w_large}"

            if col_small in out.columns and col_large in out.columns:
                slope_col = f"{feat}_slope_w{w_small}_w{w_large}"
                out[slope_col] = (out[col_small] - out[col_large]) / (w_large - w_small)
                added_cols.append(slope_col)

    print("=" * 80)
    print("新增差分/比率/斜率特征数量：", len(added_cols))
    print("=" * 80)
    print(added_cols[:30])

    return out


# =========================
# 3. 主流程
# =========================
def main():
    df = pd.read_csv(INPUT_PATH)

    print("=" * 80)
    print("原始 30 秒级多窗口特征表")
    print("=" * 80)
    print(df.head())
    print("\nshape:", df.shape)

    enhanced_df = add_delta_ratio_features(df)

    print("\n" + "=" * 80)
    print("增强后特征表")
    print("=" * 80)
    print(enhanced_df.head())
    print("\nshape:", enhanced_df.shape)

    print("\n" + "=" * 80)
    print("新增后空值检查（前50项）")
    print("=" * 80)
    print(enhanced_df.isnull().sum().sort_values(ascending=False).head(50))

    enhanced_df.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 80)
    print("已保存文件")
    print("=" * 80)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()