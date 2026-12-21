# AI Crypto Trading Assistant

An LLM reads crypto prices and news and suggests BUY, SELL or HOLD with reasons. Fixed rules in code decide whether the trade is allowed. **Paper money only.** A student project, not financial advice.

How it works: [ARCHITECTURE.md](ARCHITECTURE.md). Results: see the [website](https://nahathaiw.github.io/Crypto_Trading_Assistant/). History: [LOG.md](LOG.md). Problems and fixes: [BUGS.md](BUGS.md). Related research: [REF_PAPERS.md](REF_PAPERS.md).

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=...          # never commit it (CRYPTO_MODEL picks another model, for example on Groq)

python download_history.py         # price history for training
python train_ml.py && python train_lstm.py && python evaluate_ml.py   # optional, models/ is included

python tests.py                    # offline tests, no key needed
python run_cycle.py --reset        # approval mode: asks y/n before a trade
python run_cycle.py --auto         # auto mode
python monitor.py                  # checks the stop-loss every 5 minutes, saves headlines every hour
python outcomes.py                 # was the LLM right, and does its confidence mean anything?
python scenarios.py                # test situations and consistency check
python backtest.py BTC ETH         # 60 days against simple baselines
python backtest.py BTC ETH --no-ai --days 172   # longer, without the LLM
python build_site.py               # rebuild docs/index.html
```

## Files

| File | Job |
|---|---|
| `config.py` | Settings and risk limits |
| `market.py` | Binance prices, RSS news, indicators |
| `llm.py` | The two prompts, and checks on the LLM's answers |
| `ledger.py` | Paper ledger, risk rules, stop-loss |
| `run_cycle.py` | One live cycle |
| `monitor.py` | Checks the stop-loss on its own |
| `journal.py` | Decision log, and the stop-loss check that both programs use |
| `news.py`, `outcomes.py` | Saves headlines, and what the price did after each decision |
| `scenarios.py`, `backtest.py`, `tests.py` | Evaluation |
| `download_history.py` | Downloads hourly price history |
| `features.py`, `train_ml.py`, `train_lstm.py`, `lstm_model.py` | ML inputs and training |
| `predict.py`, `evaluate_ml.py` | ML predictions and their test score |
| `build_site.py` | Builds the website from `data/` |

## AI use

Claude (an AI assistant) helped with the proposal and the prototype notebook, and wrote most of the final code and the website.
