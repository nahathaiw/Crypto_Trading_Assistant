"""Offline daily decision and transaction cost comparison. No model fitting."""
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import backtest
from experiments.evaluate_separate import paper
from experiments.train_separate import ROOT
from predict import MODELS, predict_frame
from trading import ledger
from trading.ml.features import ML_COINS, VAL_END, build_features, load_history, make_labels


def main():
    torch.set_num_threads(4)
    hist = load_history()
    print("Returns use fee/slippage bps per fill: 0/0, 10/5, 20/10")
    for coin in ML_COINS:
        bars = hist[coin]
        features = build_features(bars, hist["BTC"], hist["ETH"])
        labels = make_labels(bars)
        # Hour opening at 03 UTC closes at the replay decision time of 04 UTC.
        times = labels.loc[VAL_END:].dropna().index
        times = times[times.hour == 3]
        actual = labels.loc[times].to_numpy()
        print(coin, len(times), "decisions, always sideways", f"{(actual == 1).mean():.2%}")
        for mode in ("pooled", "fixed", "tuned"):
            directory = MODELS if mode == "pooled" else ROOT / mode / coin
            probs = predict_frame(features, features.index.get_indexer(times), directory)
            frame = pd.DataFrame(np.mean(list(probs.values()), axis=0), index=times)
            assert np.isfinite(frame.values).all()
            pred = frame.values.argmax(1)
            returns = []
            for factor in (0, 1, 2):
                costs = dict(FEE=.001 * factor, SLIPPAGE=.0005 * factor)
                with patch.multiple(ledger, **costs), patch.multiple(backtest, **costs):
                    result = paper(coin, bars, frame)
                assert result["days"] == len(times)
                returns.append(float(result["return_pct"]))
            print(mode, "accuracy", f"{(pred == actual).mean():.2%}", "non-sideways",
                  int((pred != 1).sum()), "returns %", returns)


if __name__ == "__main__":
    main()
