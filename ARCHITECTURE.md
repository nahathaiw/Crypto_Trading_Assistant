# Architecture

**Main idea: the LLM suggests, the code decides.** The LLM never touches the balance. It returns a JSON suggestion, and fixed Python rules decide whether a paper trade is allowed.

## The live flow

One run of `python run_cycle.py` does this:

```
   Binance public data                 News RSS feeds
   (BTC, ETH, SOL)                     (CoinDesk, Cointelegraph)
          |                                   |
          v                                   |
 1. STOP-LOSS CHECK                           |
    sell anything 5% below its buy price      |
          |                                   |
          v                                   v
 2. INDICATORS (Python)              3. NEWS SENTIMENT (LLM call 1)
    SMA20, SMA50, RSI14,                positive / neutral / negative
    24h and 7d % change                 + one-sentence summary
          |                                   |
          +-----------------+-----------------+
                            v
              4. RECOMMENDATION (LLM call 2)
                 JSON: action, size, confidence, reasons
                            |
                            v
              5. VALIDATION (Python)
                 bad JSON or bad numbers -> HOLD
                 size cut to 10% at most
                            |
                            v
              6. RISK RULES (Python) ---- blocked ----+
                            | allowed                 |
                            v                         |
              7. MODE                                 |
                 approval: I answer y or n -- n ------+
                 auto: continues by itself            |
                            | yes                     |
                            v                         |
              8. PAPER TRADE                          |
                 live price + fee + slippage          |
                            |                         |
                            v                         v
              9. LOG: every decision goes to decision_log.csv
```

**Machine learning (new).** Between steps 2 and 4, three models estimate the chance that BTC or ETH moves up or down more than 1% in the next 24 hours. The LLM sees these numbers, plus whether the coin is already held, as extra input to step 4. SOL gets no prediction, because the models only learned from BTC and ETH.

Step 1 runs once per cycle, before anything else that can fail. Steps 2 to 9 repeat for each coin. The price is fetched again just before step 8, because the LLM or the approval can take minutes.

**Risk monitor.** `python monitor.py` repeats step 1 every 5 minutes on its own, and saves new headlines every hour. A file lock stops it and `run_cycle.py` from changing the ledger at the same time.

## Who does what

| Job | Done by | Why |
|---|---|---|
| Indicators | Python | Exact and repeatable |
| 24-hour predictions | Random Forest, XGBoost, LSTM | Learned from 8 years of hourly prices |
| Reading headlines | LLM | Good at language |
| Suggesting a trade, with reasons | LLM | Combines numbers and news, explains in plain English |
| Checking the answer, limits, stop-loss | Python | The LLM cannot change or talk its way around it |
| Final yes or no in approval mode | Me | A person stays in control |

## Risk rules

All limits are in `config.py`.

| Rule | Value |
|---|---|
| Largest buy | 10% of the total balance |
| Most in one coin | 20% of the total balance; a buy is cut to fit |
| Buys per day | 3 (selling is never blocked by this) |
| Wait after a stop-loss | 24 hours before buying that coin again |
| Lowest confidence accepted | 60 |
| Stop-loss | 5% below the average buy price |
| SELL | Only if the coin is held; closes the whole position |
| Invalid LLM answer | Becomes HOLD |
| Costs per trade | 0.1% fee and 0.05% slippage |

## Files

```
config.py             settings and risk limits, used by every file
market.py             prices, headlines, indicators            (steps 2, 3)
llm.py                the two prompts, and answer validation   (steps 3, 4, 5)
ledger.py             balance, risk rules, stop-loss, trades   (steps 1, 6, 8)
run_cycle.py          runs the whole flow                      (all steps)
journal.py            decision log and the stop-loss check     (steps 1, 9)
monitor.py            repeats step 1 every 5 minutes
news.py               saves headlines for future tests
outcomes.py           compares each decision with the price 24 hours later

features.py           ML inputs (15 ratios and % changes) and labels
train_ml.py           trains Random Forest and XGBoost
train_lstm.py         trains the LSTM (lstm_model.py holds the network)
predict.py            loads the models and predicts, live or for the backtest
evaluate_ml.py        scores the models on the test period

tests.py              checks the code offline, without the LLM
scenarios.py          gives the LLM invented situations with a known expected answer
backtest.py           replays 60 past days against simple baselines
download_history.py   downloads hourly BTC and ETH prices since 2017

build_site.py         turns the saved results into docs/index.html

models/               the three trained models
data/                 ledger, decision log and results
docs/                 the website that GitHub Pages shows
.groq_env             my Groq key; git ignores it
```

## The machine-learning flow

```
download_history.py -> hourly BTC and ETH candles since 2017
        -> features.py -> train_ml.py and train_lstm.py -> models/
                                                             |
              evaluate_ml.py (test score) <------------------+-----> predict.py -> LLM prompt
```

| Part | Period | Used for |
|---|---|---|
| Training | Aug 2017 to June 2025 | Learning |
| Validation | July 2025 to June 2026 | Choosing settings, when to stop |
| Test | From July 2026 | Final score only; contains the backtest |

- Inputs only use past candles. Only the training label looks 24 hours ahead.
- 24 hours are left out between the parts, so no label reaches into the next part.
- `tests.py` checks both of these.

## The backtest flow

```
past 4h candles -> once a day: indicators -> LLM (news set to "neutral")
                -> same validation and risk rules -> trade at the NEXT candle's open
                -> compare with buy and hold, MA crossover and random trading
```

- Each decision only uses candles that had already closed.
- The live run and the backtest share the same prompt, validation, risk rules and ledger.
- Old headlines are not available, so the backtest measures the LLM on prices only.
- LLM answers are saved, so an interrupted run can continue without asking again.

## From results to website

```
run_cycle.py  -> data/decision_log.csv, data/ledger.json --+
scenarios.py  -> data/scenarios.json ----------------------+-> build_site.py -> docs/index.html -> GitHub Pages
backtest.py   -> data/backtest.json -----------------------+
```

The website is a static page. It shows saved results and cannot trade or call the LLM, so the Groq key is never on it.

## Known limits

- The stop-loss is only checked while `monitor.py` or `run_cycle.py` runs on my computer. It is a trigger, not a guaranteed maximum loss.
- The file lock needs Linux or macOS.
- The models are only slightly better than guessing.
- Groq's free plan allows 100 LLM calls per day for this model.
