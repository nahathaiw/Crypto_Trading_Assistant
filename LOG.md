# Project log

Times are Taipei time. Raw terminal output is in `data/output/`.

## 2026-11-12: prototype
- Ran the first notebook in Google Colab with real data and the real LLM. Every step worked.
- BTC got SELL and was blocked (nothing to sell). ETH and SOL got HOLD.
- Same BTC input 5 times: SELL 4, HOLD 1.
- Found that the LLM called the 4-hour averages "20-day" and "50-day".

## 2026-12-21: final build and runs
- **19:15-19:22** Claude turned the notebook into scripts and added tests, scenarios, a backtest, a saved ledger, a stop-loss, slippage and this website. The original prompts and risk limits were kept.
- **19:22** Dropped the planned Gradio interface. Approval is y/n in the terminal, and results are on the website.
- **19:28** `run_cycle.py --reset` (approval mode): BTC, ETH and SOL all HOLD at confidence 55. No approval question was asked, because no trade was proposed.
- **19:29** `run_cycle.py --auto`: all HOLD again. The ETH answer was not valid JSON, so the code used HOLD.
- **19:30** `scenarios.py`: the LLM matched the expected action in 5 of 5 invented situations, including a prompt injection. The risk rules passed 6 of 6. Same input 5 times: HOLD 5.
- CoinDesk was rate limiting us (HTTP 429), so both live runs used Cointelegraph headlines only.
- **19:31** Started the 60-day backtest for BTC and ETH (`backtest.py`). Results are added when it finishes.
- **19:32** Downloaded all hourly BTC and ETH prices from Binance's public archive (`download_history.py`): 81,792 candles per coin, 2017-08-17 to 2026-12-21, 127 hours missing. Saved in `data/history/`, which is not pushed to GitHub.
- **19:33** Wrote `ARCHITECTURE.md`.
- **19:34** Pushed the project to GitHub.
- **19:39** Added three ML models (my idea: Random Forest, XGBoost, LSTM). Trained on prices up to June 2025, tested from July 2026. The average of the three was right 46.5% of the time, and always saying "sideways" 43.9%. Direction was right 52.7% of the time.
- **19:39** Groq's limit of 100 calls per day stopped the backtest.
- **19:40** Backtest, 2026-10-22 to 2026-12-21. BTC: AI trader -1.10%, ML only -2.41%, 10% buy and hold -4.42%, MA crossover -0.26%, random -3.85%. ETH: ML only -2.34%, 10% buy and hold -3.74%, MA crossover -1.72%, random -4.28%. The AI trader lost less than buy and hold mainly because it stayed almost fully in cash; none of its closed trades made money.
- **Not finished:** AI trader on ETH, and AI + ML on both coins.

## 2026-12-21, evening: safer rules, no LLM calls
- Reviewed the design and chose new limits before looking at any new results: 20% per coin, 24 hours without a buy after a stop-loss, and the daily limit for buys only.
- Added `monitor.py`, `news.py` and `outcomes.py`. Tests: 31 of 31 passed. A full cycle with a fake LLM and a temporary ledger worked. The real LLM has not been used with the new rules yet.
- 60-day backtest again with the new rules and saved answers. BTC: AI trader -1.10%, ML only -2.28%, 10% buy and hold -4.42%, MA crossover -0.26%, random -3.00%. ETH: ML only -2.45%, 10% buy and hold -3.74%, MA crossover -1.80%, random -3.54%.
- New 172-day backtest without the LLM, 2026-07-02 to 2026-12-21. BTC: ML only -2.28%, 10% buy and hold -2.37%, MA crossover +1.78%, random -1.86%. ETH: ML only +1.99%, 10% buy and hold -0.58%, MA crossover +0.47%, random -2.23%. The BTC MA crossover only matched the top edge of the range that 90% of the random traders reached (+1.78%), and the other ML and MA results are inside it, so this does not show skill.
- Confidence check on the 13 BUY and SELL answers for BTC: 60-69 was right 5 of 10 times, 70-79 2 of 3. Too few to conclude anything.
- **Not finished:** AI trader on ETH, and AI + ML on both coins (needs Groq).

## 2026-12-21, 20:07-20:12: OpenAI model
- Groq could not be upgraded, so the default model is now `gpt-6.1-terra` from OpenAI. `gpt-oss-120b` results are kept.
- Scenarios with the new model: 5 of 5 as expected, risk rules 8 of 8, same input 5 times: HOLD 5.
- First live run with the ML predictions (approval mode): BTC, ETH and SOL all HOLD at confidence 70-72. No approval question was asked. CoinDesk was still rate limiting us.
- The 60-day AI + ML backtest is paused at my request, to save credit. Finished answers are saved.
- **20:18** Replaced the news headlines with US CPI (inflation) reports, my idea: CoinDesk kept blocking us, SOL had no headlines, and CPI has a history, so it also works in the backtest. The news code is kept (`EVENTS` in `config.py`). Tested with a fake LLM only.
