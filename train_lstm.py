"""Train a small LSTM on the last 48 hours of features. Same labels and split as train_ml.py."""
import copy
import os
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, log_loss
from torch import nn

from trading.ml.features import FEATURES, ML_COINS, build_features, load_history, make_labels, split_mask
from trading.ml.lstm_model import PriceLSTM, softmax_predict, windows
from train_ml import MODELS

STRIDE = 3            # neighbouring hours are almost the same, so train on every 3rd
MAX_EPOCHS, PATIENCE, MAX_SECONDS = 12, 3, 240


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    hist = load_history()
    feats = {c: build_features(hist[c], hist["BTC"], hist["ETH"]) for c in ML_COINS}
    train = np.concatenate([f[split_mask(f.index, "train")].dropna().to_numpy() for f in feats.values()])
    mean, std = train.mean(0), train.std(0)          # scaling uses training data only

    def part(name, stride):
        xs, ys = [], []
        for c, f in feats.items():
            y = make_labels(hist[c]).to_numpy()
            rows = np.flatnonzero(split_mask(f.index, name) & ~np.isnan(y))[::stride]
            w, rows = windows(((f - mean) / std).clip(-5, 5).to_numpy(), rows)
            xs.append(w)
            ys.append(y[rows].astype("int64"))
        return np.concatenate(xs), np.concatenate(ys)

    (x, y), (xv, yv) = part("train", STRIDE), part("val", 1)
    print(f"LSTM: {len(x):,} training windows, {len(xv):,} validation windows")
    model = PriceLSTM(len(FEATURES))
    opt, loss_fn = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2), nn.CrossEntropyLoss()
    best, state, bad, start = 9.0, None, 0, time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for idx in np.array_split(rng.permutation(len(x)), len(x) // 256):
            opt.zero_grad()
            loss_fn(model(torch.from_numpy(x[idx])), torch.from_numpy(y[idx])).backward()
            opt.step()
        p = softmax_predict(model, xv)
        loss = log_loss(yv, p)
        print(f"  epoch {epoch}: validation log loss {loss:.4f}, accuracy {accuracy_score(yv, p.argmax(1)):.1%}")
        if loss < best:
            best, state, bad = loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if bad == PATIENCE or time.time() - start > MAX_SECONDS:
            break
    MODELS.mkdir(exist_ok=True)
    torch.save({"state": state, "mean": torch.tensor(mean), "std": torch.tensor(std)}, MODELS / "lstm.pt")
    print(f"Kept the epoch with validation log loss {best:.4f}")


if __name__ == "__main__":
    main()
