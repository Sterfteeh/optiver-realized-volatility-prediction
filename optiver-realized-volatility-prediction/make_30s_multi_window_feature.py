from pathlib import Path
import numpy as np
import pandas as pd


# =========================
# 0. 基础路径
# =========================
BASE_DIR = Path(__file__).resolve().parent

BOOK_DIR = BASE_DIR / "book_train.parquet"
TRADE_DIR = BASE_DIR / "trade_train.parquet"
TRAIN_PATH = BASE_DIR / "train.csv"


# =========================
# 1. 工具函数
# =========================
def log_return(series: pd.Series) -> pd.Series:
    return np.log(series).diff()


def realized_volatility(series: pd.Series) -> float:
    return np.sqrt(np.sum(series.dropna() ** 2))


def flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [
        f"{col}_{func if isinstance(func, str) else func.__name__}"
        for col, func in df.columns
    ]
    return df


def add_suffix_to_feature_cols(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
    rename_dict = {}
    for col in df.columns:
        if col not in ["stock_id", "time_id"]:
            rename_dict[col] = f"{col}_{suffix}"
    return df.rename(columns=rename_dict)


def get_window_threshold(window_size: int) -> int:
    """
    总窗口长度为 600 秒
    例如:
    600 -> >= 0
    300 -> >= 300
    150 -> >= 450
    30  -> >= 570
    """
    return 600 - window_size


# =========================
# 2. BOOK：单只股票、单窗口特征
# =========================
def make_book_window_features(book_path: Path, window_size: int) -> pd.DataFrame:
    book = pd.read_parquet(book_path)

    threshold = get_window_threshold(window_size)
    book = book[book["seconds_in_bucket"] >= threshold].copy()

    if book.empty:
        return pd.DataFrame(columns=["stock_id", "time_id"])

    # 基础衍生列
    book["wap"] = (
        book["bid_price1"] * book["ask_size1"]
        + book["ask_price1"] * book["bid_size1"]
    ) / (book["bid_size1"] + book["ask_size1"])

    book["log_return"] = book.groupby("time_id")["wap"].transform(log_return)

    book["spread"] = book["ask_price1"] - book["bid_price1"]

    mid_price = (book["ask_price1"] + book["bid_price1"]) / 2
    book["price_spread"] = (book["ask_price1"] - book["bid_price1"]) / mid_price

    book["bid_ask_size_sum"] = book["bid_size1"] + book["ask_size1"]

    book["bid_ask_size_imbalance"] = (
        (book["bid_size1"] - book["ask_size1"])
        / (book["bid_size1"] + book["ask_size1"])
    )

    # 聚合
    features = book.groupby("time_id").agg(
        {
            "wap": ["mean", "std", "min", "max"],
            "log_return": [realized_volatility, "mean", "std"],
            "spread": ["mean", "std", "max"],
            "price_spread": ["mean", "std"],
            "bid_ask_size_sum": ["mean", "std"],
            "bid_ask_size_imbalance": ["mean", "std"],
        }
    )

    features = flatten_columns(features).reset_index()

    stock_id = int(book_path.name.split("=")[1])
    features["stock_id"] = stock_id
    features = features[
        ["stock_id", "time_id"]
        + [c for c in features.columns if c not in ["stock_id", "time_id"]]
    ]

    features = add_suffix_to_feature_cols(features, f"w{window_size}")
    return features


# =========================
# 3. TRADE：单只股票、单窗口特征
# =========================
def make_trade_window_features(trade_path: Path, window_size: int) -> pd.DataFrame:
    trade = pd.read_parquet(trade_path)

    threshold = get_window_threshold(window_size)
    trade = trade[trade["seconds_in_bucket"] >= threshold].copy()

    if trade.empty:
        return pd.DataFrame(columns=["stock_id", "time_id"])

    trade["trade_log_return"] = trade.groupby("time_id")["price"].transform(log_return)

    features = trade.groupby("time_id").agg(
        {
            "price": ["mean", "std", "min", "max"],
            "trade_log_return": [realized_volatility, "mean", "std"],
            "size": ["sum", "mean", "std", "max"],
            "order_count": ["sum", "mean", "std", "max"],
        }
    )

    features = flatten_columns(features)
    features.columns = [f"trade_{c}" for c in features.columns]
    features = features.reset_index()

    stock_id = int(trade_path.name.split("=")[1])
    features["stock_id"] = stock_id
    features = features[
        ["stock_id", "time_id"]
        + [c for c in features.columns if c not in ["stock_id", "time_id"]]
    ]

    features = add_suffix_to_feature_cols(features, f"w{window_size}")
    return features


# =========================
# 4. 所有股票：BOOK 多窗口
# =========================
def make_all_book_30s_features(
    book_dir: Path,
    windows=(600, 300, 150, 120, 90, 60, 45, 30),
) -> pd.DataFrame:
    stock_paths = sorted(
        [p for p in book_dir.iterdir() if p.name.startswith("stock_id=")],
        key=lambda x: int(x.name.split("=")[1]),
    )

    all_stock_features = []

    print("=" * 80)
    print(f"开始提取 BOOK 到30秒级别特征，共 {len(stock_paths)} 只股票")
    print("=" * 80)

    for i, book_path in enumerate(stock_paths, start=1):
        stock_id = int(book_path.name.split("=")[1])
        print(f"[BOOK {i}/{len(stock_paths)}] stock_id={stock_id}")

        merged_stock_feat = None

        for w in windows:
            feat_w = make_book_window_features(book_path, w)

            if merged_stock_feat is None:
                merged_stock_feat = feat_w
            else:
                merged_stock_feat = merged_stock_feat.merge(
                    feat_w,
                    on=["stock_id", "time_id"],
                    how="outer",
                )

        all_stock_features.append(merged_stock_feat)

    return pd.concat(all_stock_features, ignore_index=True)


# =========================
# 5. 所有股票：TRADE 多窗口
# =========================
def make_all_trade_30s_features(
    trade_dir: Path,
    windows=(600, 300, 150, 120, 90, 60, 45, 30),
) -> pd.DataFrame:
    stock_paths = sorted(
        [p for p in trade_dir.iterdir() if p.name.startswith("stock_id=")],
        key=lambda x: int(x.name.split("=")[1]),
    )

    all_stock_features = []

    print("=" * 80)
    print(f"开始提取 TRADE 到30秒级别特征，共 {len(stock_paths)} 只股票")
    print("=" * 80)

    for i, trade_path in enumerate(stock_paths, start=1):
        stock_id = int(trade_path.name.split("=")[1])
        print(f"[TRADE {i}/{len(stock_paths)}] stock_id={stock_id}")

        merged_stock_feat = None

        for w in windows:
            feat_w = make_trade_window_features(trade_path, w)

            if merged_stock_feat is None:
                merged_stock_feat = feat_w
            else:
                merged_stock_feat = merged_stock_feat.merge(
                    feat_w,
                    on=["stock_id", "time_id"],
                    how="outer",
                )

        all_stock_features.append(merged_stock_feat)

    return pd.concat(all_stock_features, ignore_index=True)


# =========================
# 6. 主流程
# =========================
def main():
    train = pd.read_csv(TRAIN_PATH)

    print("=" * 80)
    print("train.csv 基本信息")
    print("=" * 80)
    print(train.head())
    print("shape:", train.shape)

    windows = (600, 300, 150, 120, 90, 60, 45, 30)
    print("\n使用窗口：", windows)

    # 1) BOOK 多窗口特征
    book_30s = make_all_book_30s_features(BOOK_DIR, windows=windows)

    print("\n" + "=" * 80)
    print("book_30s.head()")
    print("=" * 80)
    print(book_30s.head())
    print("\nbook_30s.shape:", book_30s.shape)

    book_30s_path = BASE_DIR / "book_30s_multi_window_features.csv"
    book_30s.to_csv(book_30s_path, index=False)
    print(f"\n已保存：{book_30s_path}")

    # 2) TRADE 多窗口特征
    trade_30s = make_all_trade_30s_features(TRADE_DIR, windows=windows)

    print("\n" + "=" * 80)
    print("trade_30s.head()")
    print("=" * 80)
    print(trade_30s.head())
    print("\ntrade_30s.shape:", trade_30s.shape)

    trade_30s_path = BASE_DIR / "trade_30s_multi_window_features.csv"
    trade_30s.to_csv(trade_30s_path, index=False)
    print(f"\n已保存：{trade_30s_path}")

    # 3) 合并 book + trade
    all_features = book_30s.merge(
        trade_30s,
        on=["stock_id", "time_id"],
        how="outer",
    )

    print("\n" + "=" * 80)
    print("all_features.shape")
    print("=" * 80)
    print(all_features.shape)

    all_features_path = BASE_DIR / "all_30s_multi_window_features.csv"
    all_features.to_csv(all_features_path, index=False)
    print(f"\n已保存：{all_features_path}")

    # 4) 与 train.csv 合并
    full_train = train.merge(
        all_features,
        on=["stock_id", "time_id"],
        how="left",
    )

    print("\n" + "=" * 80)
    print("full_train.head()")
    print("=" * 80)
    print(full_train.head())
    print("\nfull_train.shape:", full_train.shape)

    print("\n" + "=" * 80)
    print("空值检查（前50项）")
    print("=" * 80)
    print(full_train.isnull().sum().sort_values(ascending=False).head(50))

    dup_count = full_train[["stock_id", "time_id"]].duplicated().sum()
    print("\n重复的 (stock_id, time_id) 数量：", dup_count)

    full_train_path = BASE_DIR / "train_with_30s_multi_window_features.csv"
    full_train.to_csv(full_train_path, index=False)
    print(f"\n已保存最终训练表：{full_train_path}")


if __name__ == "__main__":
    main()