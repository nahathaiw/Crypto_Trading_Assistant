"""Score saved pooled and separate models offline on common hours and paper trades."""
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss

import backtest
from config import DATA, MAX_PCT_PER_TRADE
from experiments.train_separate import MODES, ROOT, labels, threshold
from predict import MODELS, NAMES, predict_frame
from trading.ml.features import ML_COINS, VAL_END, build_features, load_history, split_mask


def scores(y, p):
    pred = p.argmax(1)
    return dict(accuracy=accuracy_score(y, pred), balanced=balanced_accuracy_score(y, pred),
                log_loss=log_loss(y, p, labels=[0, 1, 2]))


def blend(probs, weights, temperature):
    result = np.average(probs, axis=0, weights=weights).clip(1e-12) ** (1 / temperature)
    return result / result.sum(axis=1, keepdims=True)


def calibrate(probs, y):
    """Small validation-only search, including the original equal average."""
    candidates = []
    for weights in ([1, 1, 1], [2, 1, 1], [1, 2, 1], [1, 1, 2]):
        for temp in (1., .8, 1.2, 1.5):
            p = blend(probs, weights, temp)
            candidates.append((log_loss(y, p, labels=[0, 1, 2]), weights, temp))
    _, weights, temp = min(candidates, key=lambda item: item[0])
    return dict(weights=weights, temperature=temp)


def paper(coin, bars, probabilities):
    """Each daily decision uses the last hour of the first closed 4h candle of that day."""
    hourly = bars.loc[VAL_END:]
    sample = hourly.resample("4h")
    candles = sample.agg({"open": "first", "close": "last", "low": "min"})
    if sample.close.count().iloc[-1] < 4:
        candles = candles.iloc[:-1]
    if (sample.close.count().loc[candles.index] != 4).any():
        raise ValueError("Incomplete paper history")
    candles = candles.iloc[:1 + ((len(candles) - 1) // backtest.STEP) * backtest.STEP].rename_axis("time").reset_index()
    def decide(i, ledger):
        at = candles.time.iloc[i] + pd.Timedelta(hours=3)
        side = int(probabilities.loc[at].to_numpy().argmax())
        held = ledger.qty[coin] > 0
        action = "BUY" if side == 2 and not held else "SELL" if side == 0 and held else "HOLD"
        return backtest.signal(coin, action)

    result = backtest.stats(*backtest.simulate(coin, candles, 0, decide))
    del result["curve"]
    passive = backtest.buy_and_hold(candles, 0, MAX_PCT_PER_TRADE)
    result["passive_pct"] = round(100 * (passive[-1] / passive[0] - 1), 3)
    result["days"] = (len(candles) - 1) // backtest.STEP
    return result


def evaluate(coin, bars, features):
    val = split_mask(features.index, "val")
    test = split_mask(features.index, "test")
    rows = np.flatnonzero((val | test) & labels(bars, "volatility").notna().to_numpy())
    groups = {}
    for mode in ("pooled", *MODES):
        directory = MODELS if mode == "pooled" else ROOT / mode / coin
        raw = predict_frame(features, rows, directory)
        groups[mode] = np.stack([raw[name] for name in NAMES]).astype(float)
    good = np.isfinite(np.vstack(list(groups.values()))).all(axis=(0, 2))
    use_val, use_test = val[rows] & good, test[rows] & good
    times = features.index[rows[use_test]]
    result = {"rows": len(times), "first": str(times[0]), "last": str(times[-1]), "models": {}}
    for mode, probs in groups.items():
        y = labels(bars, mode).iloc[rows].to_numpy()
        actual = y[use_test].astype(int)
        selected = calibrate(probs[:, use_val], y[use_val])
        test_probs = probs[:, use_test]
        test_probs /= test_probs.sum(axis=2, keepdims=True)
        metrics = {name: scores(actual, p) for name, p in zip(NAMES, test_probs)}
        item = dict(individual=metrics, calibration=selected, sideways=float((actual == 1).mean()))
        if mode == "volatility":
            item["median_threshold_pct"] = float(100 * threshold(bars).loc[times].median())
        for key, p in (("equal", test_probs.mean(0)), ("calibrated", blend(test_probs, **selected))):
            item[key] = scores(actual, p)
            item[key]["paper"] = paper(coin, bars, pd.DataFrame(p, index=times))
            trade = item[key]["paper"]
            print(f"{coin} {mode:11} {key:10} {item[key]['accuracy']:7.2%} {item[key]['log_loss']:.5f}"
                  f" {trade['return_pct']:7.2f} {trade['max_drawdown_pct']:7.2f} {trade['trades']:4}")
        result["models"][mode] = item
    return result


def main():
    torch.set_num_threads(4)
    hist = load_history()
    results = {}
    print("Coin mode      ensemble   accuracy logloss return%   DD% trades")
    for coin in ML_COINS:
        results[coin] = evaluate(coin, hist[coin], build_features(hist[coin], hist["BTC"], hist["ETH"]))
    (DATA / "separate_results.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
