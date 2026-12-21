"""Replay saved predictions with transaction cost stress and paired uncertainty checks."""
import argparse
from unittest.mock import patch

import numpy as np
import pandas as pd

import backtest
from experiments.walk_forward import OUTPUT, evaluate
from trading import ledger
from trading.ml.features import load_history


def paired_interval(delta, block=14, repeats=2000):
    """Circular block bootstrap of paired daily accuracy differences, in points."""
    rng = np.random.default_rng(0)
    starts = rng.integers(0, len(delta), size=(repeats, int(np.ceil(len(delta) / block))))
    indices = (starts[:, :, None] + np.arange(block)).reshape(repeats, -1)[:, :len(delta)]
    means = np.asarray(delta)[indices % len(delta)].mean(axis=1)
    return np.quantile(means * 100, [.025, .975])


def correctness(df):
    p = df[["down", "sideways", "up"]]
    return (p.values.argmax(1) == df.actual).astype(float).where(p.notna().all(axis=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--derivatives", action="store_true")
    args = parser.parse_args()
    prefix = "walk_futures" if args.derivatives else "walk_spot"
    hist = load_history()
    pred = pd.read_csv(OUTPUT / f"{prefix}_predictions.csv", parse_dates=True, index_col="hour_open")
    audit = pd.read_csv(OUTPUT / f"{prefix}_audit.csv", parse_dates=["fit_at", "last_label_available"])
    assert (audit.last_label_available < audit.fit_at).all()
    rows = []
    for coin, group in pred.groupby("coin"):
        baseline = correctness(group[group.variant == "shared"])
        for name, g in group.groupby("variant"):
            diff = correctness(g) - baseline
            lo, hi = paired_interval(diff.dropna())
            row = dict(coin=coin, variant=name, paired_days=diff.count(),
                       accuracy_delta_pp=100 * diff.mean(), low_pp=lo, high_pp=hi)
            for factor in (0, 1, 2):
                costs = dict(FEE=.001 * factor, SLIPPAGE=.0005 * factor)
                with patch.multiple(ledger, **costs), patch.multiple(backtest, **costs):
                    row[f"return_{factor}x"] = evaluate(coin, hist[coin], g)["return_pct"]
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT / f"{prefix}_checks.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
