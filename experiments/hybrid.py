"""Offline MA entry/exit ablation study. See HYBRID.md for the fixed protocol."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import DATA, FEE, SLIPPAGE, STOP_LOSS_PCT, MAX_PCT_PER_TRADE, START_CASH
from trading import ledger
from trading.ml.features import hourly
from experiments.walk_checks import paired_interval

OUTPUT = DATA / "output" / "hybrid"
BAR = pd.Timedelta(hours=4)
FEATURES = ["gap", "distance", "ret1", "ret7", "atr_pct", "volatility", "volume_ratio", "slope"]
PERIODS = {"stress22": ("2022-01-01", "2023-01-01"), "stress23": ("2023-06-01", "2024-01-01"),
           "main": ("2025-01-01", "2026-12-01"), "earlier": ("2024-01-01", "2025-01-01"),
           "recent": ("2026-12-01", "2026-12-21")}


def candles(bars):
    groups = bars.resample("4h")
    frame = groups.agg(dict(open="first", high="max", low="min", close="last", volume="sum"))
    frame.loc[groups.count().min(axis=1) != 4] = np.nan
    return frame


def indicators(b):
    close = b.close
    fast, slow = close.rolling(20).mean(), close.rolling(50).mean()
    long_ma = close.rolling(300).mean()
    tr = pd.concat([b.high - b.low, (b.high - close.shift()).abs(),
                    (b.low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    x = pd.DataFrame(dict(gap=fast / slow - 1, distance=close / long_ma - 1,
                          ret1=close / close.shift(6) - 1, ret7=close / close.shift(42) - 1,
                          atr_pct=atr / close, volatility=close.pct_change(fill_method=None).rolling(42).std(),
                          volume_ratio=b.volume.rolling(6).mean() / b.volume.rolling(42).mean(),
                          slope=long_ma / long_ma.shift(42) - 1))
    x["atr"] = atr
    x["long"] = fast > slow
    x["trend"] = (x.distance > 0) & (x.slope > 0)
    return x.replace([np.inf, -np.inf], np.nan)


def opportunities(b, x):
    """Counterfactual baseline BUY for each eligible daily signal. Timestamp labels at exit."""
    o, low = b.open.to_numpy(), b.low.to_numpy()
    valid = b[["open", "high", "low", "close"]].notna().all(axis=1).to_numpy()
    long = x.long.to_numpy()
    daily = b.index.hour == 0
    complete = x[FEATURES].notna().all(axis=1).to_numpy()
    outcomes = []
    for i in np.flatnonzero(daily & long & complete & (b.index.year >= 2018)):
        if i + 1 >= len(b):
            break
        buy = o[i + 1] * (1 + SLIPPAGE)
        stop = buy * (1 - STOP_LOSS_PCT / 100)
        for j in range(i + 1, len(b)):
            if not valid[j]:
                break
            if daily[j - 1] and not long[j - 1]:
                sell = o[j]
            elif low[j] <= stop:
                sell = min(stop, o[j])
            else:
                continue
            net = sell * (1 - SLIPPAGE) * (1 - FEE)**2 / buy - 1
            outcomes.append((b.index[i], b.index[j] + BAR, net))
            break
    return pd.DataFrame(outcomes, columns=["bar", "known_at", "net"]).set_index("bar")


def fit_month(x, labels, at):
    done = labels.loc[labels.known_at < at]
    target = (done.net > 0).astype(int)
    if len(done) < 100 or target.nunique() < 2:
        raise ValueError(f"Insufficient closed opportunities for {at}")
    gain = done.net[target == 1].mean()
    loss = -done.net[target == 0].mean()
    model = make_pipeline(StandardScaler(), LogisticRegression(alpha=10, max_iter=500))
    model.fit(x.loc[done.index, FEATURES], target)
    return model, dict(fit_at=at, latest_outcome=done.known_at.max(), count=len(done),
                       profitable_share=target.mean(), cutoff=loss / (gain + loss))


def monthly(x, labels):
    p = pd.Series(np.nan, index=x.index)
    audit = []
    for at in pd.date_range("2022-01-01", "2026-12-01", freq="MS", tz="UTC"):
        model, record = fit_month(x, labels, at)
        audit.append(record)
        rows = (x.index >= at) & (x.index < at + pd.offsets.MonthBegin()) & (x.index.hour == 0)
        test = x.loc[rows & x.long, FEATURES].dropna()
        if len(test):
            p.loc[test.index] = model.predict_proba(test)[:, 1]
    return p, pd.DataFrame(audit)


class TrailLedger(ledger.PaperLedger):
    """The current candle can tighten the stop only after its close."""
    trail = None
    peak = None

    def stop_price(self, coin):
        fixed = super().stop_price(coin)
        return fixed if fixed is None or self.trail is None else max(fixed, self.trail)

    def observe_close(self, close, atr):
        self.peak = close if self.peak is None else max(self.peak, close)
        self.trail = max(self.trail or 0, self.peak - 3 * atr)

    def execute(self, rec, prices, now=None, why="signal"):
        super().execute(rec, prices, now, why)
        if rec["action"] == "SELL":
            self.peak = self.trail = None


def replay(coin, frame, meta, trend, trail, *, payoff=False, size=MAX_PCT_PER_TRADE):
    account = TrailLedger(coins=[coin])
    pending = None
    curve, exposure = [], []
    for i, bar in enumerate(frame.itertuples()):
        now = bar.Index.to_pydatetime()
        if pending:
            prices = {coin: bar.open}
            if account.risk_check(pending, prices, now)[0]:
                account.execute(pending, prices, now)
            pending = None
        stop = account.stop_price(coin)
        if stop and bar.low <= stop:
            account.stop_loss(coin, {coin: min(bar.open, stop)}, now)
        held = account.qty[coin] > 0
        if held and trail:
            account.observe_close(bar.close, bar.atr)
        equity = account.equity({coin: bar.close})
        curve.append(equity)
        exposure.append(1 - account.cash / equity)
        if i == len(frame) - 1 or i % 6 != 0:
            continue
        allow = (not trend or bar.trend) and (not meta or bar.prob >= .5)
        if payoff:
            allow = allow and bar.prob > bar.cutoff
        if held and not bar.long:
            side = "SELL"
        elif not held and bar.long and allow:
            side = "BUY"
        else:
            continue
        pending = dict(coin=coin, action=side, size_pct=size, confidence=100)
    curve = np.asarray(curve)
    exits = [t for t in account.trades if t["action"] == "SELL"]
    stats = dict(return_pct=100 * (curve[-1]/START_CASH - 1),
                 drawdown_pct=100 * (curve/np.maximum.accumulate(curve)-1).min(),
                 exposure_pct=100 * np.mean(exposure), entries=len(account.trades)-len(exits),
                 exits=len(exits), stops=sum(t["why"] == "stop-loss" for t in exits))
    return stats, curve[::6], account.trades


def time_check(coin, data):
    """Rotate only the daily observation time. Hold the number of days fixed."""
    rows = []
    for period in ("stress22", "stress23", "earlier", "main"):
        start, end = (pd.Timestamp(t, tz="UTC") for t in PERIODS[period])
        for offset in range(6):
            frame = data.loc[start + offset * BAR:end + offset * BAR]
            if len(frame) != 6 * (end - start).days + 1 or frame[["low", "open", "close", "gap", "slope"]].isna().any().any():
                raise ValueError("Missing phase data")
            for name, trend, size in [("baseline", False, MAX_PCT_PER_TRADE),
                                      ("half_size", False, MAX_PCT_PER_TRADE / 2),
                                      ("trend", True, MAX_PCT_PER_TRADE)]:
                stats, _, _ = replay(coin, frame, False, trend, False, size=size)
                rows.append(dict(coin=coin, period=period, hour_utc=(offset * 4 + 4) % 24, variant=name, **stats))
    pd.DataFrame(rows).to_csv(OUTPUT / f"{coin}_timing.csv", index=False)


def study(coin):
    bars = hourly(pd.read_csv(DATA / "history" / f"{coin}USDT_1h.csv", parse_dates=["time"]))
    b = candles(bars)
    x = indicators(b)
    labels = opportunities(b, x)
    x["prob"], audit = monthly(x, labels)
    audit.to_csv(OUTPUT / f"{coin}_fits.csv", index=False)
    x["cutoff"] = audit.set_index("fit_at").cutoff.reindex(x.index, method="ffill")
    daily = x.loc[(x.index.year >= 2022) & (x.index.hour == 0) & (x.index <= pd.Timestamp("2026-12-20", tz="UTC"))]
    daily.to_csv(OUTPUT / f"{coin}_signals.csv", index_label="bar")
    time_check(coin, b.join(x))
    rows, fills = [], []
    for period, (start, end) in PERIODS.items():
        frame = b.join(x).loc[pd.Timestamp(start, tz="UTC"):pd.Timestamp(end, tz="UTC")]
        if len(frame) != (pd.Timestamp(end)-pd.Timestamp(start)).days * 6 + 1 or frame[["open","low","close","atr","gap","slope"]].isna().any().any():
            raise ValueError("Incomplete replay data")
        for cost in ([1, 2] if period == "main" else [1]):
            with patch.multiple(ledger, FEE=FEE * cost, SLIPPAGE=SLIPPAGE * cost):
                plans = [(flags, {}) for flags in product([False, True], repeat=3)]
                plans += [((False, False, False), {"size": MAX_PCT_PER_TRADE / 2}),
                          ((False, False, False), {"payoff": True})]
                for flags, options in plans:
                    name = "+".join(k for k, use in zip(("meta", "trend", "trail"), flags) if use) or "baseline"
                    if options:
                        name = "payoff" if "payoff" in options else "half_size"
                    stats, curve, trades = replay(coin, frame, *flags, **options)
                    key = dict(coin=coin, period=period, cost=cost, variant=name)
                    fills.extend(dict(**t, period=period, cost=cost, variant=name) for t in trades)
                    returns = np.diff(curve)/curve[:-1]
                    if name == "baseline":
                        base_returns = returns
                        base = stats
                    lo, hi = paired_interval(returns - base_returns)
                    rows.append(dict(**key, **stats, delta_pp=stats["return_pct"] - base["return_pct"],
                                     dd_delta_pp=stats["drawdown_pct"] - base["drawdown_pct"],
                                     daily_delta_low_bp=lo*100, daily_delta_high_bp=hi*100))
    pd.DataFrame(fills).to_csv(OUTPUT / f"{coin}_fills.csv", index=False)
    return pd.DataFrame(rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        results = pd.concat(pool.map(study, ["BTC", "ETH"]), ignore_index=True)
    results.to_csv(OUTPUT / "results.csv", index=False)
    print(results.loc[(results.period == "main") & (results.cost == 1)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
