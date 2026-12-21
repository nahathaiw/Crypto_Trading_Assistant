"""Measure the models on the test period, which was never used for training or tuning."""
import json
from datetime import datetime, timezone

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss

from config import DATA
from trading.ml.features import CLASSES, HORIZON, ML_COINS, THRESHOLD, build_features, dataset, load_history, make_labels, split_mask
from predict import NAMES, predict_frame

ML_FILE = DATA / "ml_results.json"


def main():
    _, y_train, _ = dataset("train")
    prior = np.bincount(y_train, minlength=3) / len(y_train)
    hist, ys, ps, times = load_history(), [], {n: [] for n in NAMES}, []
    for coin in ML_COINS:
        f, y = build_features(hist[coin], hist["BTC"], hist["ETH"]), make_labels(hist[coin])
        rows = np.flatnonzero(split_mask(f.index, "test") & y.notna())
        p = predict_frame(f, rows)
        ok = ~np.isnan(np.concatenate(list(p.values()), axis=1)).any(axis=1)
        ys.append(y.to_numpy()[rows][ok].astype(int))
        times += list(f.index[rows][ok])
        for n in NAMES:
            ps[n].append(p[n][ok])
    y, ps = np.concatenate(ys), {n: np.concatenate(v) for n, v in ps.items()}
    ps["average_of_3"] = np.mean([ps[n] for n in NAMES], axis=0)
    rows = {"always_up": np.tile(prior, (len(y), 1)), "always_sideways": np.tile([.01, .98, .01], (len(y), 1)), **ps}
    days = (max(times) - min(times)).days
    print(f"Test: {min(times):%Y-%m-%d} to {max(times):%Y-%m-%d}, {len(y):,} hourly rows (BTC and ETH)")
    print("Actual classes:", {c: f"{(y == i).mean():.0%}" for i, c in enumerate(CLASSES)})
    print(f"\n{'Model':22}{'Accuracy':>10}{'Balanced':>10}{'Log loss':>10}{'Up/down hit':>13}{'Calls':>8}")
    out = {}
    for n, p in rows.items():
        pred = p.argmax(1)
        call = pred != 1                               # it said up or down (always_up: most common class in training)
        moved = call & (y != 1)                        # and the price really moved more than 1%
        hit = float((pred[moved] == y[moved]).mean()) if moved.any() and n in ps else None
        out[n] = {"accuracy": round(accuracy_score(y, pred), 4), "balanced_accuracy": round(balanced_accuracy_score(y, pred), 4),
                  "log_loss": round(log_loss(y, p / p.sum(1, keepdims=True), labels=[0, 1, 2]), 4) if n != "always_sideways" else None, "direction_hit": hit and round(hit, 4), "calls": int(call.sum())}
        r = out[n]
        print(f"{n:22}{r['accuracy']:>10.1%}{r['balanced_accuracy']:>10.1%}{r['log_loss'] or '-':>10}"
              f"{'-' if hit is None else f'{hit:.1%}':>13}{r['calls']:>8}")
    print("\nBalanced accuracy of pure guessing is 33.3%. Lower log loss is better.")
    print(f"Neighbouring hours overlap, so this is closer to {days} independent days per coin than {len(y):,} samples.")
    ML_FILE.write_text(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "start": str(min(times))[:10],
                                   "end": str(max(times))[:10], "rows": len(y), "days": days, "horizon_h": HORIZON,
                                   "threshold": THRESHOLD, "actual": {c: round(float((y == i).mean()), 4) for i, c in enumerate(CLASSES)},
                                   "models": out}, indent=2))


if __name__ == "__main__":
    main()
