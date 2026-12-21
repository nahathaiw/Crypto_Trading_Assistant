"""Compare matched XGBoost fits with and without public Binance taker-buy volume."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss
from xgboost import XGBClassifier

from config import DATA
from download_history import month
from trading.ml.features import build_features, load_history, make_labels, split_mask

CACHE = DATA / "history" / "research"


def archive(coin, period):
    path = CACHE / f"{coin}-{period}.csv"
    if not path.exists():
        _, df = month(coin + "USDT", str(period))
        if df is None:
            raise FileNotFoundError(path)
        unit = "us" if df.open_time.iloc[0] > 10**14 else "ms"
        df["time"] = pd.to_datetime(df.open_time, unit=unit, utc=True)
        CACHE.mkdir(parents=True, exist_ok=True)
        df[["time", "volume", "close", "tb", "tq"]].to_csv(path, index=False)
    return pd.read_csv(path, index_col="time", parse_dates=True)


def flow(coin, bars):
    periods = pd.period_range("2017-08", "2026-11", freq="M")
    with ThreadPoolExecutor(5) as pool:
        raw = pd.concat(pool.map(lambda p: archive(coin, p), periods), verify_integrity=True)
    aligned = raw.index == raw.index.floor("h")
    print(coin, "off-grid rows excluded", (~aligned).sum())
    raw = raw.loc[aligned]
    ref = bars.loc[raw.index]
    for field in ("close", "volume"):
        np.testing.assert_allclose(raw[field], ref[field], rtol=1e-9, atol=1e-9)
    if not raw.tb.between(0, raw.volume + 1e-8).all():
        raise ValueError("Invalid taker volume")
    print(coin, len(raw), "archive rows verified")
    raw = raw.reindex(bars.index)
    return pd.DataFrame({f"buy_share_{h}h": raw.tb.rolling(h).sum() /
                         raw.volume.rolling(h).sum().replace(0, np.nan) for h in (1, 4, 24)})


def main():
    hist = load_history()
    for coin, bars in hist.items():
        base = build_features(bars, hist["BTC"], hist["ETH"])
        enriched = base.join(flow(coin, bars))
        y = make_labels(bars)
        valid = enriched.notna().all(axis=1) & y.notna()
        train, val, test = [valid & split_mask(bars.index, s) for s in ("train", "val", "test")]
        daily = test & (bars.index.hour == 3)
        print("test", bars.index[test][0], bars.index[test][-1], test.sum(), "hours", daily.sum(), "daily")
        for seed in range(5):
            print("seed", seed)
            for name, x in [("base", base), ("flow", enriched)]:
                model = XGBClassifier(n_estimators=1000, max_depth=4, min_child_weight=50,
                                      learning_rate=.03, subsample=.7, colsample_bytree=.7,
                                      early_stopping_rounds=40, eval_metric="mlogloss", n_jobs=4, random_state=seed)
                model.fit(x[train], y[train], eval_set=[(x[val], y[val])], verbose=False)
                for window, mask in [("hourly", test), ("daily", daily)]:
                    p = model.predict_proba(x[mask])
                    print(coin, name, window, f"accuracy={accuracy_score(y[mask], p.argmax(1)):.3%}",
                          f"logloss={log_loss(y[mask], p):.6f}")


if __name__ == "__main__":
    main()
