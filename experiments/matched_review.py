"""Replay daily ML signals on the overlap between saved forecasts and post-validation dates."""
import numpy as np
import pandas as pd
import torch

import backtest
from config import DATA, MAX_PCT_PER_TRADE, START_CASH, FEE, SLIPPAGE
from experiments.train_separate import ROOT
from experiments.walk_forward import START
from predict import MODELS, predict_frame
from trading.ml.features import VAL_END, build_features, load_history


def main():
    torch.set_num_threads(4)
    hist = load_history()
    saved = pd.read_csv(DATA / "output/walk_futures_predictions.csv", index_col=0, parse_dates=True)
    print("Longer MA control, Jan 2025 through Nov 2026, return% and drawdown%")
    for coin, bars in hist.items():
        sample = bars.loc[START - pd.Timedelta(hours=200):saved.index.max()+pd.Timedelta(hours=24)]
        assert sample.close.notna().all()
        candles = sample.resample("4h").agg({"open":"first", "low":"min", "close":"last"}).reset_index()
        curve = backtest.simulate(coin, candles, 50, backtest.ma_decider(coin, candles))[0]
        print(coin, round(100*(curve[-1]/START_CASH-1), 3), round(backtest.max_drawdown(curve), 3))
    times = pd.date_range(VAL_END + pd.Timedelta(hours=3), saved.index.max(), freq="24h")
    print(times[0], times[-1], len(times), "daily decisions at hourly close")
    print("coin strategy return% drawdown% trades exposure% up_calls mean_net_24h_after_up%")
    for coin, bars in hist.items():
        features = build_features(bars, hist["BTC"], hist["ETH"])
        segment = bars.loc[VAL_END - pd.Timedelta(hours=200):times[-1] + pd.Timedelta(hours=24)]
        assert segment.close.notna().all()
        candles = segment.resample("4h").agg({"open":"first", "low":"min", "close":"last"}).reset_index()
        start = candles.time.searchsorted(VAL_END)
        assert len(candles) == start + 1 + len(times) * backtest.STEP

        def report(name, curve, trades, exposure, diagnostic=""):
            print(coin, name, round(100*(curve[-1]/START_CASH-1), 3),
                  round(backtest.max_drawdown(curve), 3), trades, round(exposure, 2), diagnostic or "- -")

        report("cash", [START_CASH], 0, 0)
        passive = backtest.buy_and_hold(candles, start, MAX_PCT_PER_TRADE)
        report("passive", passive, 1, 100*np.mean(1-START_CASH*(1-MAX_PCT_PER_TRADE/100)/np.array(passive)))
        report("MA20/50", *backtest.simulate(coin, candles, start, backtest.ma_decider(coin, candles))[:3])
        signals = {}
        for name, path in [("original", MODELS), ("separate", ROOT/"fixed"/coin)]:
            p = predict_frame(features, features.index.get_indexer(times), path)
            signals[name] = np.mean(list(p.values()), axis=0)
        for name in ["shared", "separate", "rolling_3", "rolling_12", "all"]:
            frame = saved[(saved.coin == coin) & (saved.variant == name)]
            signals["monthly_"+name] = frame.loc[times, ["down","sideways","up"]].values
        # Diagnostic only: buy next open and sell 24h later, with both fills charged.
        opens = bars.open.reindex(times + pd.Timedelta(hours=1)).values
        exits = bars.open.reindex(times + pd.Timedelta(hours=25)).values
        net = exits/opens*(1-FEE)**2*(1-SLIPPAGE)/(1+SLIPPAGE) - 1
        for name, probs in signals.items():
            assert np.isfinite(probs).all()
            sides = probs.argmax(1)
            def decide(i, ledger):
                side = sides[(i-start)//backtest.STEP]
                held = ledger.qty[coin] > 0
                action = "BUY" if side == 2 and not held else "SELL" if side == 0 and held else "HOLD"
                return backtest.signal(coin, action)
            up = sides == 2
            diagnostic = f"{up.sum()} {net[up].mean()*100:.3f}" if up.any() else "0 NA"
            report(name, *backtest.simulate(coin, candles, start, decide)[:3], diagnostic)


if __name__ == "__main__":
    main()
