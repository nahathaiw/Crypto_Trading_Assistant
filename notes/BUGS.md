# Bugs and fixes

Found while turning the Colab prototype into scripts (2026-12-21).

| # | Problem | Cause | Fix |
|---|---|---|---|
| 1 | A confidence of NaN would pass the "at least 60" rule | Python's JSON parser accepts NaN, and `NaN < 60` is False | Non-finite numbers now become HOLD (`llm.py`, tested) |
| 2 | Indicators could change between runs in the same 4 hours | Binance also returns the candle still in progress | Only closed candles are used (`market.py`) |
| 3 | One failed LLM call or news feed stopped the whole cycle | No error handling in the prototype | Retry, then HOLD; a failed feed prints a warning |
| 4 | The LLM called the averages "20-day" and "50-day" (seen in the 2026-11-12 Colab run) | The indicator names did not give the candle length | Renamed to `sma20_4h_candles` and so on (`market.py`) |
| 5 | The stop-loss was only a number in the LLM's answer | The prototype never used it | Fixed 5% stop-loss in code (`ledger.py`, tested) |
| 6 | Paper results were slightly too good | Slippage was not counted | 0.05% slippage on every trade (`ledger.py`) |

Found during the real runs (2026-12-21).

| # | Problem | Cause | Status |
|---|---|---|---|
| 7 | The CoinDesk feed failed in both live runs | HTTP 429: CoinDesk was rate limiting us | Not fixed. The run warned and used Cointelegraph only |
| 8 | One of six live answers (ETH, auto run) was not valid JSON | Unknown: the raw text was not saved | The HOLD fallback worked. Invalid answers are now printed |
| 9 | The AI's reasons could look wrong next to the printed price | It analyses the last closed candle (SOL 59.18), while the screen showed the live price (57.89) | Both prices are now printed |
| 10 | The backtest stopped part-way through ETH | Groq's free plan allows 100 calls per day for this model | Answers are saved, and unfinished strategies are left out and named |
| 11 | The first ML baseline made the models look too good | It always said "up" (26.5% right), but "sideways" was more common in the test period | Added an "always sideways" baseline (43.9%) |

Found while reviewing the design (2026-12-21).

| # | Problem | Cause | Fix |
|---|---|---|---|
| 12 | A news or ML error could skip the stop-loss | They were loaded before the stop-loss check | The stop-loss runs first; the cycle continues without ML (`run_cycle.py`, tested) |
| 13 | A trade could use a price that was minutes old | Prices were fetched once, before the LLM and the approval | Prices are fetched again just before the trade (tested) |
| 14 | One coin could take up almost the whole balance | Only the size of each buy was limited | At most 20% per coin (`ledger.py`, tested) |
| 15 | A normal SELL could be blocked after 3 trades in a day | The daily limit counted sells too | The limit is for buys only (tested) |
| 16 | The scenarios tested an older prompt than the live run uses | The new prompt was not added to `scenarios.py` | Fixed, but not run with the real LLM yet |

| # | Problem | Cause | Fix |
|---|---|---|---|
| - | OpenAI refused the first call (error 400) | `gpt-6.1-terra` only accepts its default temperature, and the code asked for 0.2 | The setting is left out for GPT-6 models (`llm.py`) |
| - | "AI + ML" would have crashed in the backtest after its first buy | "holding" was a NumPy true/false, which cannot be written as JSON | Converted to a normal true/false (`ledger.py`, tested) |
| - | One test kept trying to reach the LLM | It stopped the cycle by breaking the news step, which CPI mode skips | The test now breaks a later step, and no test can call the LLM |
