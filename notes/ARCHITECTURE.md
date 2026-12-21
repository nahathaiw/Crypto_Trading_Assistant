# Architecture

**Main idea: the LLM suggests, the code decides.** The LLM never touches the balance. It returns a JSON suggestion, and fixed Python rules decide whether a paper trade is allowed.

## The parts

```
  run_cycle.py                                  monitor.py
  I start it. Asks the LLM, may trade.          Keeps running. Never uses the LLM.
       |                                             |
       |                                             +--> stop-loss check, every 5 minutes
       |                                             +--> save new headlines, every hour
       v                                             v
  +--------------------------------------------------------+
  |  FILE LOCK: only one program changes the files at once |
  +--------------------------------------------------------+
       |                       |                      |
       v                       v                      v
  ledger.json           decision_log.csv        headlines.csv
  balance, trades       every decision          news history
```

The stop-loss does not depend on the LLM, the ML models or the news, so a problem with those cannot stop it.

## The live flow

One run of `python run_cycle.py` does this:

```
 1. STOP-LOSS CHECK, before anything else that can fail
    sell any position 5% below its average buy price
                            |
                            v
 2. SHARED INPUTS, fetched once
    headlines (CoinDesk, Cointelegraph), also saved for later
    ML predictions for the next 24 hours (BTC and ETH only)
                            |
          +-----------------+------------------+      steps 3 to 11 repeat for each coin
          v                 v                  v
 3. INDICATORS       4. NEWS SENTIMENT   5. ACCOUNT
    SMA20, SMA50,       LLM call 1          held or not, share of balance,
    RSI14, 24h and      positive, neutral   profit or loss, cash left
    7d % change         or negative
          |                 |                  |
          +-----------------+------------------+
                            v
 6. RECOMMENDATION (LLM call 2), also sees the ML predictions
    JSON: action, size, confidence, reasons
                            |
                            v
 7. VALIDATION (Python)
    bad JSON or bad numbers -> HOLD; size cut to 10% at most
                            |
                            v
 8. RISK RULES (Python) ------------ blocked ---------+
                            | allowed                 |
                            v                         |
 9. MODE                                              |
    approval: I answer y or n ------ no --------------+
    auto: continues by itself                         |
                            | yes                     |
                            v                         |
10. FRESH PRICE, RISK RULES AGAIN -- blocked ---------+
    the LLM or my answer may have taken minutes       |
                            | allowed                 |
                            v                         |
    PAPER TRADE: fresh price + fee + slippage         |
                            |                         |
                            v                         v
11. LOG: the decision, its reasons and what the LLM was told
```

## When something fails

| Problem | What happens |
|---|---|
| Binance does not answer | Three tries. After that, `run_cycle.py` skips the coin, or stops if it was the first stop-loss check. The monitor tries again 5 minutes later |
| A news feed fails | Warning; the other feed is used |
| The ML models fail | Warning; the LLM is told there is no prediction |
| The LLM does not answer, or answers badly | HOLD |
| The program crashes while saving | The old ledger stays complete, because the new one is swapped in at the end |

## Who does what

| Job | Done by | Why |
|---|---|---|
| Indicators | Python | Exact and repeatable |
| 24-hour predictions | Random Forest, XGBoost, LSTM | Learned from almost 8 years of hourly prices |
| Reading headlines | LLM | Good at language |
| Suggesting a trade, with reasons | LLM | Combines numbers and news, explains in plain English |
| Checking the answer, limits, stop-loss | Python | The LLM cannot change or talk its way around it |
| Watching the stop-loss between runs | `monitor.py` | Works without me starting a cycle |
| Final yes or no in approval mode | Me | A person stays in control |

## Risk rules

All limits are in `config.py`.

| Rule | Value |
|---|---|
| Largest buy | 10% of the total balance |
| Most in one coin | 20% of the total balance; a buy is cut to fit |
| Buys per day | 3 for all coins together; sells do not count |
| Wait after a stop-loss | 24 hours before buying that coin again |
| Lowest confidence accepted | 60, for both BUY and SELL |
| Stop-loss | 5% below the average buy price; needs no approval and no LLM |
| SELL | Only if the coin is held; closes the whole position |
| Invalid LLM answer | Becomes HOLD |
| Costs per trade | 0.1% fee and 0.05% slippage |

## Files

```
config.py             settings and risk limits, used by every file
trading/market.py         prices, headlines, indicators            (steps 2, 3)
trading/research.py       optional analyst reports and sizing
trading/llm.py            the prompts, and answer validation       (steps 4, 6, 7)
trading/ledger.py         balance, risk rules, trades, file lock   (steps 1, 5, 8, 10)
trading/journal.py        decision log and the stop-loss check     (steps 1, 11)
run_cycle.py          runs the whole flow                      (all steps)
monitor.py            repeats step 1 every 5 minutes
news.py               saves headlines for future tests         (step 2)

trading/ml/features.py    ML inputs (15 ratios and % changes) and labels
train_ml.py           trains Random Forest and XGBoost
train_lstm.py         trains the LSTM (trading/ml/lstm_model.py holds the network)
predict.py            loads the models and predicts, live or for the backtest
evaluate_ml.py        scores the models on the test period

tests.py              checks the code offline, without the LLM
scenarios.py          gives the LLM invented situations with a known expected answer
backtest.py           replays past days against simple baselines
outcomes.py           compares each BUY or SELL answer with the price 24 hours later
download_history.py   downloads hourly BTC and ETH prices since 2017

build_site.py         turns the saved results into docs/index.html

models/               the three trained models
data/                 ledger, decision log and results
docs/                 the website that GitHub Pages shows
.env_openai           my OpenAI key; git ignores it (.groq_env: the earlier Groq key)
```

## The machine-learning flow

```
download_history.py -> hourly BTC and ETH candles since 2017
        -> trading/ml/features.py -> train_ml.py and train_lstm.py -> models/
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

## Testing the strategies

```
past 4h candles -> one decision per day -> same validation and risk rules
                -> trade at the NEXT candle's open -> compare the strategies
```

| Strategy | How it decides |
|---|---|
| AI trader | The LLM with indicators only (the first prompt, before ML was added) |
| AI + ML | The LLM with indicators, ML predictions and the account: the prompt the live run uses |
| ML only | Average of the three models, no LLM |
| MA crossover, random, buy and hold | Simple baselines |

| Backtest | Period | LLM | Saved in |
|---|---|---|---|
| Main | 60 days | Yes; not finished, see `LOG.md` | `backtest.json` |
| Longer (`--no-ai`) | 172 days, all in the ML test period | No, it would need too many calls | `backtest_long.json` |

- Each decision only uses candles that had already closed.
- Old headlines are not available, so the LLM gets "neutral" news and is tested on prices only. `news.py` now saves headlines, so a later test can use them.
- LLM answers are saved, so an interrupted run can continue. `--cached` uses only saved answers.
- `outcomes.py` checks if a higher confidence means the LLM is right more often. It needs about 100 answers to say anything.

## From results to website

```
run_cycle.py, monitor.py -> decision_log.csv, ledger.json ----+
scenarios.py             -> scenarios.json -------------------+
evaluate_ml.py           -> ml_results.json ------------------+-> build_site.py -> docs/index.html -> GitHub Pages
backtest.py              -> backtest.json, backtest_long.json +
```

The website is a static page. It shows saved results and cannot trade or call the LLM, so no API key is ever on it.

## Known limits

- The stop-loss is only checked while `monitor.py` or `run_cycle.py` runs on my computer. It is a trigger, not a guaranteed maximum loss.
- The file lock needs Linux or macOS.
- The models are only slightly better than guessing, and no strategy has shown real skill yet.
- `scenarios.py` and the live run have not used the real LLM since the newer rules were added.
- The LLM is `gpt-6.1-terra` from OpenAI. The first runs used `gpt-oss-120b` on Groq, whose free plan allows only 100 calls per day.
