"""Isolated per-asset experiments. Run with python -m experiments.train_separate."""
import argparse
import copy
import json

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from torch import nn
from xgboost import XGBClassifier

from predict import MODELS, load
from trading.ml.features import (FEATURES, HORIZON, ML_COINS, build_features,
                                 load_history, make_labels, split_mask)
from trading.ml.lstm_model import PriceLSTM, softmax_predict, windows
from train_lstm import MAX_EPOCHS, PATIENCE, STRIDE

ROOT = MODELS / "experiments"
MODES = ("fixed", "tuned", "volatility")
JOBS = 6
# Best epoch recorded in data/output/train_lstm.txt for the original pooled fit.
POOLED_EPOCH = 4


def threshold(bars):
    """Half a day's expected standard deviation, estimated from 7 days of hourly returns."""
    hourly = bars.close.pct_change(fill_method=None)
    return (0.5 * np.sqrt(HORIZON) * hourly.rolling(168).std()).clip(.005, .03)


def labels(bars, mode):
    if mode != "volatility":
        return make_labels(bars)
    band = threshold(bars)
    move = bars.close.shift(-HORIZON) / bars.close - 1
    return ((move >= -band).astype(int) + (move > band).astype(int)).where(move.notna() & band.notna())


def fit_lstm(features, y, train, val, fixed):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    raw = features.to_numpy()
    mean, std = raw[train].mean(0), raw[train].std(0)
    scaled = ((raw - mean) / std).clip(-5, 5)
    x, tr = windows(scaled, np.flatnonzero(train)[::STRIDE])
    v, va = windows(scaled, np.flatnonzero(val))
    target = torch.as_tensor(y[tr], dtype=torch.long)
    net = PriceLSTM(len(FEATURES))
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    best = np.inf
    for epoch in range(1, (POOLED_EPOCH if fixed else MAX_EPOCHS) + 1):
        net.train()
        for ix in np.array_split(rng.permutation(len(x)), max(1, len(x) // 256)):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(net(torch.from_numpy(x[ix])), target[ix])
            loss.backward()
            optimizer.step()
        score = log_loss(y[va], softmax_predict(net, v), labels=[0, 1, 2])
        if fixed or score < best:
            best, chosen = score, epoch
            state = copy.deepcopy(net.state_dict())
        if epoch - chosen >= PATIENCE:
            break
    return dict(state=state, mean=torch.tensor(mean), std=torch.tensor(std)), chosen


def train(coin, bars, features, mode):
    fixed = mode == "fixed"
    directory = ROOT / mode / coin
    directory.mkdir(parents=True, exist_ok=True)
    y = labels(bars, mode).to_numpy()
    valid = np.isfinite(y) & features.notna().all(axis=1).to_numpy()
    train_mask = split_mask(features.index, "train") & valid
    val_mask = split_mask(features.index, "val") & valid
    x, t = features.loc[train_mask], y[train_mask].astype(int)
    v, z = features.loc[val_mask], y[val_mask].astype(int)
    pooled_rf, pooled_xgb = load()[:2]
    best = np.inf
    for leaf in ([pooled_rf.min_samples_leaf] if fixed else [100, 400]):
        model = RandomForestClassifier(200, max_depth=8, min_samples_leaf=leaf,
                                       n_jobs=JOBS, random_state=0).fit(x, t)
        score = log_loss(z, model.predict_proba(v))
        if score < best:
            best, forest = score, model
    joblib.dump(forest, directory / "random_forest.joblib", compress=3)
    best = np.inf
    for depth in ([pooled_xgb.max_depth or 4] if fixed else [3, 4, 5]):
        model = XGBClassifier(n_estimators=pooled_xgb.best_iteration + 1 if fixed else 1000,
                              learning_rate=.03, max_depth=depth, min_child_weight=50, subsample=.7,
                              colsample_bytree=.7, early_stopping_rounds=None if fixed else 40,
                              eval_metric="mlogloss", n_jobs=JOBS, random_state=0)
        model.fit(x, t, eval_set=[(v, z)], verbose=False)
        score = log_loss(z, model.predict_proba(v))
        if score < best:
            best, booster = score, model
    booster.save_model(directory / "xgboost.json")
    checkpoint, epoch = fit_lstm(features, y, train_mask, val_mask, fixed)
    torch.save(checkpoint, directory / "lstm.pt")
    info = dict(coin=coin, mode=mode, features=FEATURES, train_rows=len(x), validation_rows=len(v),
                leaf=forest.min_samples_leaf, depth=booster.max_depth,
                trees=booster.n_estimators if fixed else booster.best_iteration + 1, epoch=epoch)
    (directory / "settings.json").write_text(json.dumps(info, indent=2))
    print(coin, mode, {k: v for k, v in info.items() if k != "features"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coins", nargs="+", choices=ML_COINS, default=ML_COINS)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    torch.set_num_threads(JOBS)
    hist = load_history()
    for coin in args.coins:
        features = build_features(hist[coin], hist["BTC"], hist["ETH"])
        for mode in args.modes:
            print("Training", coin, mode, flush=True)
            train(coin, hist[coin], features, mode)


if __name__ == "__main__":
    main()
