"""Load the trained models and predict the next 24 hours.

python predict.py        show the live predictions for BTC and ETH
"""
import functools

import joblib
import numpy as np
import pandas as pd
import torch
from xgboost import XGBClassifier

from config import COINS, ROOT
from trading.ml.features import CLASSES, FEATURES, ML_COINS, build_features, hourly
from trading.ml.lstm_model import PriceLSTM, softmax_predict, windows
from trading.market import get_candles

MODELS = ROOT / "models"
NAMES = ["random_forest", "xgboost", "lstm"]


@functools.cache
def load(directory=MODELS):
    rf = joblib.load(directory / "random_forest.joblib")
    rf.n_jobs = 1
    xgb = XGBClassifier()
    xgb.load_model(directory / "xgboost.json")
    d = torch.load(directory / "lstm.pt", weights_only=True)
    net = PriceLSTM(len(FEATURES))
    net.load_state_dict(d["state"])
    return rf, xgb, net, d["mean"].numpy(), d["std"].numpy()


def predict_frame(features, rows, directory=MODELS):
    """Probabilities for the given row numbers: {model: array (n, 3)}. Rows with missing data are NaN."""
    rf, xgb, net, mean, std = load(directory)
    rows, out = np.asarray(rows), {n: np.full((len(rows), 3), np.nan) for n in NAMES}
    x = features.iloc[rows]
    ok = x.notna().all(axis=1).to_numpy()
    if ok.any():
        out["random_forest"][ok] = rf.predict_proba(x[ok])
        out["xgboost"][ok] = xgb.predict_proba(x[ok])
    w, used = windows(((features - mean) / std).clip(-5, 5).to_numpy(), rows)
    out["lstm"][np.isin(rows, used)] = softmax_predict(net, w)
    return out


def as_block(probs, k=0):
    """The JSON block for the LLM, or None if any model has no prediction."""
    if any(np.isnan(p[k]).any() for p in probs.values()):
        return None
    return {"horizon": "24h", **{n: {c: round(float(p[k][i]), 2) for i, c in enumerate(CLASSES)} for n, p in probs.items()}}


def average(block):
    """Average probability per class over the three models."""
    return {c: sum(block[n][c] for n in NAMES) / len(NAMES) for c in CLASSES}


def predict_live():
    """{coin: block}. Coins without a trained model are missing."""
    raw = {c: hourly(get_candles(COINS[c], "1h", 999)) for c in ML_COINS}
    out = {}
    for c in ML_COINS:
        f = build_features(raw[c], raw["BTC"], raw["ETH"])
        out[c] = as_block(predict_frame(f, [len(f) - 1]))
    return out


def predict_at(hist, coin, times):
    """Backtest: {time: block} for hourly candles that OPEN at the given times."""
    f = build_features(hist[coin], hist["BTC"], hist["ETH"])
    probs = predict_frame(f, f.index.get_indexer(pd.DatetimeIndex(times)))
    return {t: as_block(probs, k) for k, t in enumerate(times)}


if __name__ == "__main__":
    for coin, block in predict_live().items():
        print(coin, block)
