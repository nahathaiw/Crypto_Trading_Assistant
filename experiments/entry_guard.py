"""Evaluate a trend veto on the saved ensemble. No LLM or persistent trading state."""
import numpy as np
import pandas as pd
import torch

import backtest
from config import MAX_PCT_PER_TRADE
from experiments.hybrid import OUTPUT, BAR, candles, indicators
from predict import predict_frame
from trading.ml.features import VAL_END, build_features, load_history


def entry_allowed(bars, decision):
    """Use 342 consecutive closed 4h bars, ending at or before decision (UTC)."""
    eligible = bars.loc[bars.index + BAR <= decision].tail(342)
    if len(eligible) != 342 or eligible.index[-1] + BAR != decision:
        raise ValueError("Missing or stale decision history")
    if not eligible.index.equals(pd.date_range(end=decision - BAR, periods=342, freq=BAR)):
        raise ValueError("Gap in decision history")
    if not np.isfinite(eligible.close).all() or (eligible.close <= 0).any():
        raise ValueError("Invalid prices")
    current = eligible.close.iloc[-300:].mean()
    previous = eligible.close.iloc[:300].mean()
    return bool(eligible.close.iloc[-1] > current > previous)


def evaluate(coin, bars, features, start, end):
    history = candles(bars)
    frame = history.loc[start:end].rename_axis("time").reset_index()
    if frame.isna().any().any() or len(frame) != (end - start).days * 6 + 1:
        raise ValueError("Incomplete replay")
    dates = pd.date_range(start, end, inclusive="left", freq="D")
    rows = features.index.get_indexer(dates + pd.Timedelta(hours=3))
    if (rows < 0).any() or start < VAL_END:
        raise ValueError("Invalid test period")
    predictions = np.mean(list(predict_frame(features, rows).values()), axis=0)
    if not np.isfinite(predictions).all():
        raise ValueError("Missing prediction")
    allowed = np.array([entry_allowed(history, t + BAR) for t in dates])
    assert np.array_equal(allowed, indicators(history).loc[dates, "trend"].values)
    side = predictions.argmax(1)
    for mode in ("original", "half_size", "trend"):
        def decide(i, account):
            j = i // 6
            action = "HOLD"
            if account.qty[coin] > 0 and side[j] == 0:
                action = "SELL"
            elif account.qty[coin] == 0 and side[j] == 2 and (mode != "trend" or allowed[j]):
                action = "BUY"
            size = MAX_PCT_PER_TRADE / 2 if mode == "half_size" else MAX_PCT_PER_TRADE
            return backtest.signal(coin, action, size)

        result = backtest.stats(*backtest.simulate(coin, frame, 0, decide))
        del result["curve"]
        yield dict(coin=coin, start=start, end=end, mode=mode, days=len(side),
                   up_calls=int((side == 2).sum()), up_in_trend=int(((side == 2) & allowed).sum()), **result)


def main():
    torch.set_num_threads(4)
    history = load_history()
    rows = []
    split = pd.Timestamp("2026-12-01", tz="UTC")
    for coin, bars in history.items():
        features = build_features(bars, history["BTC"], history["ETH"])
        for start, end in [(VAL_END, split), (split, pd.Timestamp("2026-12-21", tz="UTC"))]:
            rows.extend(evaluate(coin, bars, features, start, end))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT / "saved_ensemble.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
