# Improving the crypto trading assistant

[Project setup](../README.md) · [Architecture](ARCHITECTURE.md) · [Reading list](REF_PAPERS.md) · [Experiment history](LOG.md)

**Start with probability calibration.** The assistant passes three models' probabilities into a trader. If a model often assigns 70% probability to an upward move, check how frequently those moves actually occur. You can run that experiment locally before paying for more LLM calls.

## What the saved models achieved

The [saved evaluation](../data/ml_results.json) covers 8,278 hourly BTC and ETH observations from July 1 through December 20, 2026. Each label describes the following 24 hours. Moves above +1% count as up, below −1% as down, and everything else as sideways.

| Predictor | Accuracy | Balanced accuracy | Log loss ↓ |
|---|---:|---:|---:|
| Always sideways | 43.85% | 33.33% | — |
| Random forest | 45.39% | 39.25% | 1.0484 |
| XGBoost | 46.22% | 40.21% | 1.0486 |
| LSTM | 45.30% | 39.88% | 1.0499 |
| Equal average | **46.50%** | **40.42%** | **1.0456** |

The ensemble gained 2.65 percentage points over always predicting sideways and 0.28 points over XGBoost. Adjacent labels share 23 hours of price movement. Treat these scores as descriptive and check whether gains persist across separate weeks and coins. A correct direction can still lose money after costs.

## First experiment you can run today

From the repository root, activate the virtual environment and run this read-only check. It requires the local hourly files in `data/history/`. If missing, use `python download_history.py` first. The check uses the validation period and the saved models. It groups forecasts by the predicted probability of an upward move, even when up was not the winning class.

```bash
source .venv/bin/activate
python - <<'PY'
import numpy as np
import pandas as pd
from predict import predict_frame
from trading.ml.features import build_features, load_history, make_labels, split_mask

hist = load_history()
for coin, bars in hist.items():
    features = build_features(bars, hist["BTC"], hist["ETH"])
    labels = make_labels(bars)
    rows = np.flatnonzero(split_mask(features.index, "val") & labels.notna())
    estimates = predict_frame(features, rows)
    up = np.mean(list(estimates.values()), axis=0)[:, 2]
    sample = pd.DataFrame({"forecast": up, "actual": labels.iloc[rows].to_numpy() == 2}).dropna()
    bins = pd.cut(sample.forecast, np.linspace(0, 1, 11), include_lowest=True)
    print(coin, sample.groupby(bins, observed=True).agg(
        count=("actual", "size"), predicted=("forecast", "mean"), observed=("actual", "mean")
    ).round(3), sep="\n")
PY
```

Read across each row. With the saved models and local validation data, the 40–50% bucket contained 265 BTC forecasts averaging 43.1% against 30.6% observed. For ETH, 1,196 forecasts averaged 43.3% against 38.9% observed. Both gaps suggest overconfidence in that range. Check the count and repeat by month before acting on a gap. The LLM's self-reported confidence is a separate quantity. Check it with [outcomes.py](../outcomes.py), which scores direction before fees.

## Turn papers into controlled experiments

These are proposed extensions. The links lead to the original work. The specific tests below are suggestions for this project.

### 1. Do calibrated probabilities help?

[Guo et al., On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html) studies temperature scaling. In [predict.py](../predict.py), try a single positive temperature for LSTM logits before softmax. Fit it by minimizing log loss on an earlier calibration window. Freeze it and score a later window. Compare against temperature 1, keeping the trees and ensemble weights fixed.

Record log loss, balanced accuracy and calibration by class in [evaluate_ml.py](../evaluate_ml.py). Keep the simpler version if improvements disappear across folds. The existing validation window already influenced model selection, so reserve fresh data for a final check.

### 2. Does the gain survive different market periods?

Use [Hyndman and Athanasopoulos, time series cross-validation](https://otexts.com/fpp3/tscv.html) to design rolling evaluations. In [features.py](../trading/ml/features.py), extend the current fixed date split to several chronological folds. Train on earlier data, tune on the next window and score the following month. Move forward one month and repeat. Fit scaling and models anew inside each fold. Leave the existing 24-hour label gap before every boundary. Never score a historical fold with weights trained on later dates.

Compare XGBoost alone with the equal average on identical rows. Record per-coin scores and the number of folds each wins. Save each fold's models separately because the current training commands overwrite the files in `models/`.

### 3. Does the trader benefit from memory?

[CryptoTrade](https://aclanthology.org/2024.emnlp-main.63/) motivates reflection. [FinMem](https://arxiv.org/abs/2311.13743) explores layered memory. First compare the existing three-decision reflection against the same strategy without reflection. Then try adding a weekly summary of completed decisions in [research.py](../trading/research.py). Build it separately for each coin and strategy. At each decision, use only outcomes already known. Keep the model, position limits and other inputs fixed.

```bash
python tests.py
python backtest.py BTC ETH --days 30 --end "2026-12-19 20:00" --ablate
```

The second command downloads candles and can incur many model calls. Add `--cached` to prohibit new model calls. Check `unfinished` before comparing results. Save a copy of the generated `data/*_ablation.json` before rerunning with different dates. This historical example is for development.

Compare **Research** with **Without reflection** in each coin's `strategies`. Check net return, maximum drawdown, average exposure, trades and daily excess by regime. Few observations in a regime make its average unreliable. The chain comparison needs published snapshots. A zero sample count means the experiment cannot tell you whether that input helps.

## Before keeping a change

Choose one primary metric and a drawdown limit in advance. Record every attempted variant, including failures. Keep paper trading and the [ledger rules](../trading/ledger.py) in place. Once you have used a period to choose an approach, reserve a later unseen period for confirmation.

Copy this entry into [LOG.md](LOG.md) for each run.

```text
Question and paper
One change and baseline
Commit, model version, data snapshot and UTC range
Training, calibration and evaluation dates
Primary metric and acceptance rule
Per-coin result, sample count and costs
Drawdown, exposure and missing inputs
Decision, limitations and next experiment
```
