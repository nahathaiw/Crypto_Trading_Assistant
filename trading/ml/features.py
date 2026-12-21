"""ML features and labels from hourly candles.

Features are ratios and % changes, not raw prices, so 2017 and 2026 are comparable.
Every feature at hour t uses only candles up to and including t. Only the label looks ahead.
"""
import numpy as np
import pandas as pd

from config import DATA
from trading.market import rsi

HORIZON = 24          # hours ahead
THRESHOLD = 0.01      # +/-1%: first experimental choice
CLASSES = ["down", "sideways", "up"]      # class 0, 1, 2
ML_COINS = ["BTC", "ETH"]
FEATURES = ["dist_sma20", "dist_sma50", "ema12_26", "macd_hist", "rsi14", "bollinger_pos", "atr14", "volume_change",
            "ret_1h", "ret_4h", "ret_12h", "ret_24h", "ret_7d", "volatility_24h", "btc_eth_corr"]

# Time order: train, then validation (tuning), then test (looked at once, at the end).
TRAIN_END = pd.Timestamp("2025-07-01", tz="UTC")
VAL_END = pd.Timestamp("2026-07-01", tz="UTC")


def hourly(df):
    """Index by hour. Missing hours become empty rows, so 'shift(24)' is always 24 hours."""
    return df.set_index("time").sort_index().asfreq("h")


def load_history():
    return {c: hourly(pd.read_csv(DATA / "history" / f"{c}USDT_1h.csv", parse_dates=["time"])) for c in ML_COINS}


def build_features(df, btc, eth):
    c, prev = df["close"], df["close"].shift(1)
    sma20, sma50, std20 = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(20).std()
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    true_range = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1).max(axis=1)
    hour_ret = c.pct_change(fill_method=None)
    f = pd.DataFrame({
        "dist_sma20": c / sma20 - 1,
        "dist_sma50": c / sma50 - 1,
        "ema12_26": macd / c,
        "macd_hist": (macd - macd.ewm(span=9, adjust=False).mean()) / c,
        "rsi14": rsi(c) / 100,
        "bollinger_pos": (c - sma20) / (2 * std20),
        "atr14": true_range.ewm(alpha=1 / 14, adjust=False).mean() / c,
        "volume_change": np.log(df["volume"].rolling(24).mean() / df["volume"].rolling(168).mean()),
        **{f"ret_{n}": c / c.shift(h) - 1 for n, h in (("1h", 1), ("4h", 4), ("12h", 12), ("24h", 24), ("7d", 168))},
        "volatility_24h": hour_ret.rolling(24).std(),
        "btc_eth_corr": btc["close"].pct_change(fill_method=None).rolling(168).corr(eth["close"].pct_change(fill_method=None)),
    }, index=df.index)[FEATURES]
    return f.replace([np.inf, -np.inf], np.nan).where(c.notna())


def make_labels(df):
    future = df["close"].shift(-HORIZON) / df["close"] - 1
    return pd.Series(np.select([future > THRESHOLD, future < -THRESHOLD], [2, 0], 1), df.index).where(future.notna())


def split_mask(index, name):
    """Leave out the last 24 hours of each part: their labels would look into the next part."""
    gap = pd.Timedelta(hours=HORIZON)
    if name == "train":
        return index < TRAIN_END - gap
    if name == "val":
        return (index >= TRAIN_END) & (index < VAL_END - gap)
    return index >= VAL_END


def dataset(name):
    """Return (X, y, coin) for one part, both coins together."""
    hist = load_history()
    xs, ys, coins = [], [], []
    for coin in ML_COINS:
        x, y = build_features(hist[coin], hist["BTC"], hist["ETH"]), make_labels(hist[coin])
        keep = split_mask(x.index, name) & x.notna().all(axis=1) & y.notna()
        xs.append(x[keep])
        ys.append(y[keep].astype(int))
        coins += [coin] * int(keep.sum())
    return pd.concat(xs), pd.concat(ys), np.array(coins)
