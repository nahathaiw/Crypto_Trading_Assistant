"""Monthly expanding and rolling evaluation. No trading API or model writes."""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

import backtest
from config import DATA, MAX_PCT_PER_TRADE
from experiments.derivatives import ROOT
from experiments.order_flow import flow
from trading.ml.features import FEATURES, ML_COINS, HORIZON, build_features, load_history, make_labels

FIRST = pd.Timestamp("2023-01-01", tz="UTC")
START = pd.Timestamp("2025-01-01", tz="UTC")
END = pd.Timestamp("2026-12-01", tz="UTC")
OUTPUT = DATA / "output"
ACTIVITY = ["trades_relative", "trade_size_relative"]
FLOW = [f"buy_share_{n}h" for n in (1, 4, 24)]
FUND = ["last_funding_rate"]
POSITION = ["oi_change", "count_long_short_ratio"]


def asof(raw, index, max_age):
    """Use the latest observation at candle OPEN, an hour before prediction."""
    return raw.sort_index().reindex(index, method="ffill", tolerance=pd.Timedelta(max_age))


def inputs(hist, coin, derivatives):
    bars = hist[coin]
    x = build_features(bars, hist["BTC"], hist["ETH"]).join(flow(coin, bars))
    for name, s in zip(ACTIVITY, [bars.trades, bars.quote_volume / bars.trades.replace(0, np.nan)]):
        x[name] = s / s.rolling(168).mean()
    if derivatives:
        for kind, age in [("fundingRate", "10h"), ("metrics", "2h")]:
            raw = pd.read_csv(ROOT / f"{coin}_{kind}.csv", parse_dates=True, index_col="time")
            x = x.join(asof(raw, bars.index, age))
        x["oi_change"] = x.pop("sum_open_interest").pct_change(24, fill_method=None)
    x["label"] = make_labels(bars)
    x = x.loc[FIRST:END].replace([np.inf, -np.inf], np.nan)
    # One daily forecast, four-hourly training samples. Same rows across feature sets.
    return x.loc[(x.index.hour % 4 == 3) & (x.index < END)]


def training_mask(index, at, months):
    lower = at - pd.DateOffset(months=months) if months else FIRST
    return (index >= lower) & (index + pd.Timedelta(hours=HORIZON + 1) < at)


def classifier(name):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=60, num_leaves=9, learning_rate=.04, min_child_samples=80,
                              n_jobs=1, random_state=0, verbosity=-1)
    return XGBClassifier(n_estimators=60, learning_rate=.04, max_depth=3, min_child_weight=30,
                         n_jobs=1, random_state=0)


def variants(derivatives):
    base = FEATURES
    full = base + ACTIVITY + FLOW
    # name, model, columns, months (0 expands), pooled
    yield "shared", "xgb", base, 0, True
    yield "separate", "xgb", base, 0, False
    yield "flow", "xgb", base + FLOW, 0, False
    yield "activity", "xgb", base + ACTIVITY, 0, False
    yield "spot", "xgb", full, 0, False
    if derivatives:
        yield "funding", "xgb", full + FUND, 0, False
        yield "position", "xgb", full + POSITION, 0, False
        full = full + FUND + POSITION
        yield "all", "xgb", full, 0, False
    for months in (3, 6, 12, 24):
        yield f"rolling_{months}", "xgb", full, months, False
    yield "base_12", "xgb", base, 12, False
    for model in ("logistic", "lightgbm"):
        yield model, model, full, 0, False


def fit_month(task):
    (name, model, cols, months, pooled), at, frames = task
    predictions, audit = [], []
    for coins in ([ML_COINS] if pooled else [[c] for c in ML_COINS]):
        parts = []
        for c in coins:
            x = frames[c]
            parts.append(x.loc[training_mask(x.index, at, months)].dropna())
        train = pd.concat(parts)
        if train.label.nunique() != 3:
            raise ValueError(f"Incomplete training labels {name} {coins} {at}")
        estimator = classifier(model).fit(train[cols], train.label.astype(int))
        availability = train.index.max() + pd.Timedelta(hours=HORIZON + 1)
        for c in coins:
            x = frames[c]
            test = x.loc[(x.index >= at) & (x.index < at + pd.offsets.MonthBegin()) & (x.index.hour == 3)]
            ok = test.notna().all(axis=1)
            p = pd.DataFrame(index=test.index, columns=["down", "sideways", "up"], dtype=float)
            if ok.any():
                values = estimator.predict_proba(test.loc[ok, cols]).astype(float)
                p.loc[ok] = values / values.sum(axis=1, keepdims=True)
            predictions.append(p.assign(coin=c, variant=name, actual=test.label))
            audit.append(dict(variant=name, coin=c, fit_at=at, train_start=train.index.min(),
                              last_label_available=availability, train_rows=len(train), forecasts=int(ok.sum())))
    return predictions, audit


def evaluate(coin, bars, group):
    pred = group.sort_index()
    daily = pd.date_range(START, END, inclusive="left", freq="D") + pd.Timedelta(hours=3)
    if not pred.index.equals(daily):
        raise ValueError("Incomplete daily schedule")
    hourly = bars.loc[START:END + pd.Timedelta(hours=3)]
    if hourly[["open", "low", "close"]].isna().any().any() or len(hourly) != len(daily)*24 + 4:
        raise ValueError("Incomplete paper history")
    candles = hourly.resample("4h").agg({"open":"first", "low":"min", "close":"last"}).reset_index()
    probs = pred[["down", "sideways", "up"]]
    good = probs.notna().all(axis=1) & pred.actual.notna()
    actions = probs.fillna(0).to_numpy().argmax(1)
    actions[~good.to_numpy()] = 1
    def decide(i, ledger):
        side = actions[i // backtest.STEP]
        held = ledger.qty[coin] > 0
        return backtest.signal(coin, "BUY" if side == 2 and not held else "SELL" if side == 0 and held else "HOLD")
    curve, trades, exposure, win = backtest.simulate(coin, candles, 0, decide)
    daily_returns = pd.Series(curve[::backtest.STEP]).pct_change().dropna()
    sharpe = np.sqrt(365) * daily_returns.mean() / daily_returns.std() if daily_returns.std() else None
    passive = backtest.buy_and_hold(candles, 0, MAX_PCT_PER_TRADE)
    y = pred.actual[good]
    return dict(coin=coin, variant=pred.variant.iloc[0], days=len(pred), scored=int(good.sum()),
                accuracy=accuracy_score(y, actions[good]), balanced=balanced_accuracy_score(y, actions[good]),
                loss=log_loss(y, probs[good], labels=[0, 1, 2]), sideways=(y == 1).mean(),
                return_pct=(curve[-1]/curve[0]-1)*100, drawdown=backtest.max_drawdown(curve),
                macro_f1=f1_score(y, actions[good], average="macro"), sharpe=sharpe,
                invested=exposure, trades=trades, passive_pct=(passive[-1]/passive[0]-1)*100)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--derivatives", action="store_true")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()
    hist = load_history()
    frames = {c: inputs(hist, c, args.derivatives) for c in ML_COINS}
    prefix = "walk_futures" if args.derivatives else "walk_spot"
    tasks = [(v, at, frames) for v in variants(args.derivatives)
             for at in pd.date_range(START, END, inclusive="left", freq="MS")]
    preds, records = [], []
    with threadpool_limits(limits=1), ThreadPoolExecutor(args.workers) as pool:
        for p, a in pool.map(fit_month, tasks):
            preds.extend(p)
            records.extend(a)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    audit = pd.DataFrame(records)
    assert (audit.last_label_available < audit.fit_at).all()
    audit.to_csv(OUTPUT / f"{prefix}_audit.csv", index=False)
    table = pd.concat(preds)
    table.to_csv(OUTPUT / f"{prefix}_predictions.csv", index_label="hour_open")
    results = pd.DataFrame([evaluate(c, hist[c], g) for (c, _), g in table.groupby(["coin", "variant"])])
    results.to_csv(OUTPUT / f"{prefix}.csv", index=False)
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
