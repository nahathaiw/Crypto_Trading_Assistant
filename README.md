# AI Crypto Trading Assistant

An LLM reads crypto prices, machine-learning predictions and US inflation (CPI) reports, and suggests BUY, SELL or HOLD with reasons. Fixed rules in code decide whether the trade is allowed. **Paper money only.** A student project, not financial advice.

How it works: [ARCHITECTURE.md](notes/ARCHITECTURE.md). Results: see the [website](https://nahathaiw.github.io/Crypto_Trading_Assistant/). History: [LOG.md](notes/LOG.md). Problems and fixes: [BUGS.md](notes/BUGS.md). Related research: [REF_PAPERS.md](notes/REF_PAPERS.md).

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

## Benchmark 1 and the paper trading trend filter

Git tag `benchmark-1` preserves the assistant before the entry filter. The filter is on by default for approval, `--auto` and `--research` paper runs. Use `python run_cycle.py --no-trend-filter` for Benchmark 1 entry behavior on a single run. Both modes share the existing ledger.

The LLM must recommend BUY and the ensemble's average up probability must exceed both other classes. The last closed four-hour price must exceed the 50-day average, and that average must exceed its value a week earlier. The check requires 342 consecutive closed candles. Missing predictions (including SOL), ties, invalid history and expired approvals block buys. The decision journal records the reason. Sells and stops retain their existing rules.

## Project layout

Start with the [model improvement guide](notes/README.md) for the saved baseline, experiments from research papers and a comparison checklist.

Run commands from the repository root. The root holds executable scripts and settings. Shared code lives in [trading/](trading/) and [trading/ml/](trading/ml/). Project notes live in [notes/](notes/). The website uses [docs/](docs/), trained weights live in [models/](models/) and inputs, journals and results stay in [data/](data/).


| File | Job |
|---|---|
| `config.py` | Settings and risk limits |
| `trading/market.py` | Binance prices, RSS news, indicators |
| `trading/llm.py` | The two prompts, and checks on the LLM's answers |
| `trading/research.py` | Optional market reports, reflection and sizing |
| `trading/ledger.py` | Paper ledger, risk rules, stop-loss |
| `run_cycle.py` | One live cycle |
| `monitor.py` | Checks the stop-loss on its own |
| `trading/journal.py` | Decision log, and the stop-loss check that both programs use |
| `news.py`, `outcomes.py` | Saves headlines, and what the price did after each decision |
| `scenarios.py`, `backtest.py`, `tests.py` | Evaluation |
| `download_history.py` | Downloads hourly price history |
| `trading/ml/features.py`, `train_ml.py`, `train_lstm.py`, `trading/ml/lstm_model.py` | ML inputs and training |
| `predict.py`, `evaluate_ml.py` | ML predictions and their test score |
| `build_site.py` | Builds the website from `data/` |

## AI use

Claude (an AI assistant) helped with the proposal and the prototype notebook, and wrote most of the final code and the website.

## Optional CryptoTrade experiments

The [CryptoTrade paper](https://aclanthology.org/2024.emnlp-main.63/) inspired a separate market analyst and a review of recent decisions. These commands use the existing paper ledger and risk limits. Backtests simulate their own accounts.

```bash
python run_cycle.py --research                   # paper cycle with approval
python backtest.py BTC --days 7 --research       # compare with original strategies
python backtest.py BTC --days 7 --ablate         # also remove one component at a time
```

Each research decision can add two model calls. Ablation runs several strategies and can cost considerably more. Use the same UTC `--end` for repeatable dates. Add `--cached` to forbid new model calls. Candle downloads still require network access. Missing answers leave strategies unfinished. Research and ablation results use separate `_research.json` and `_ablation.json` suffixes.

- **Market report.** The analyst sees indicators, daily closes and seven days of 4h volume. The existing CPI or news input stays separate. News mode still uses neutral historical news.
- **Reflection.** Up to three completed decisions per coin are reviewed after 24 hours. Only valid HOLDs and executed signals qualify. Each BUY is compared with keeping cash, each SELL with keeping the coin, including one fee and slippage. HOLD scores zero. This measures a hypothetical signal per unit, ignoring subsequent stops and position size. The ledger measures actual portfolio results. Live review includes prior ordinary paper decisions and uses minute prices. Backtests use only that strategy's own past decisions.
- **Sizing.** A BUY at confidence 70 can use at most 7% of equity. Smaller requests stay smaller. Existing confidence, exposure, cooldown and cash checks still apply. SELL still closes the position.
- **Optional on-chain data.** Supply a UTC publication timestamp per snapshot in `data/onchain.csv` with columns `coin,available_at,total_transactions,unique_addresses`. Use the time the statistics became available, not the start of the measured day. Only the latest seven snapshots in the previous week can enter a report. No feed is bundled. Check `chain_samples` before interpreting the chain comparison.
- **Comparisons.** Each omission removes the market report (including its on-chain inputs), only chain inputs, reflection, or confidence sizing. The original strategies remain available. Compare return, drawdown and exposure together. Excess return is measured in percentage points against 10% buy-and-hold. Regime tables group the next day's excess by the trailing seven-day move at decision time. Above +5% is bull, below −5% is bear, otherwise sideways. These are experimental thresholds. Check the day counts before drawing conclusions.

## Compare pooled and separate BTC and ETH models

Run from the root with the virtual environment activated and hourly history available.

```bash
python -m experiments.train_separate
python -m experiments.evaluate_separate
```

The first command rebuilds the experimental weights under `models/experiments/<mode>/<coin>/`. Use `--coins ETH --modes tuned` to retrain just one set. Evaluation needs every set plus the original pooled models. It writes [per-coin results](data/separate_results.json), including individual classifier scores, equal averages, validation-selected weights and temperatures, and daily ML-only paper replays. The normal trader still uses the pooled models.

- **fixed** trains separately using the original pooled settings, including the four-epoch LSTM.
- **tuned** selects forest leaf size, XGBoost depth and tree count, and LSTM epoch independently by validation log loss.
- **volatility** repeats tuning with a moving threshold. Use half the trailing seven-day hourly return standard deviation scaled by √24, bounded between 0.5% and 3%. Its class scores measure a different task.

See the [project log](notes/LOG.md) for dates and limitations. No exchange orders or paid model calls are involved.

## Monthly walk-forward evaluation

From the root, activate the virtual environment and install the project requirements (including LightGBM). Use the local hourly BTC and ETH spot history from `python download_history.py`. Each run saves a summary, training audit and daily forecasts in `data/output/`. Only the two download steps and missing spot order-flow archives need internet access.

```bash
python -m experiments.derivatives             # public funding, open interest and positioning
python -m experiments.walk_forward            # spot-only comparison
python -m experiments.walk_checks             # paired accuracy intervals and costs
python -m experiments.walk_forward --derivatives
python -m experiments.walk_checks --derivatives
```

Run spot evaluation while downloading futures files. Wait for the downloader to finish before using `--derivatives`. Change concurrency with `--workers 4`. The models are temporary. The paper ledger, model weights and LLM are untouched.

| Summary | What to compare |
|---|---|
| [Spot](data/output/walk_spot.csv) | Shared vs separate XGBoost on the original inputs. Compare activity, order flow and their combination against separate. |
| [With futures data](data/output/walk_futures.csv) | Compare spot with funding alone added, positioning alone added and both added. All variants in this file use the same available rows. |
| [Spot stress tests](data/output/walk_spot_checks.csv) and [futures stress tests](data/output/walk_futures_checks.csv) | Zero, standard and double costs plus paired accuracy differences against shared XGBoost. |

**Timing.** The experiment starts training in January 2023. Each UTC month from January 2025 through November 2026 starts with a fresh fit. The target is the next 24h move beyond ±1%. The newest eligible label must be known strictly before the month begins. Training samples are four hours apart. Each forecast uses the hourly bar closing at 04:00 UTC and a fill at the next open. The ledger runs continuously through the test with four-hour stop checks. The final mark is December 1, 2026 at 04:00 UTC.

**Inputs.** Trade activity compares the hourly trade count and average quote amount per trade with their seven-day means. Flow uses one-, four- and 24-hour taker-buy shares. Binance perpetual futures inputs include funding rate, 24h open interest change and the long/short account ratio. They are signals for spot trades only. Historical event timestamps stand in for availability. The cutoff is one hour before the forecast, with maximum ages of ten hours for funding and two hours for positioning at that cutoff. No backward filling. A missing test input produces HOLD and is excluded from classification metrics. Compare coverage before comparing across files.

**Interpretation.** Rolling variants use the full input set in their file for the previous 3, 6, 12 or 24 months. The base_12 control uses the original inputs. Other models use expanding history. Sharpe uses daily returns, zero cash yield and √365 annualization. Intervals use 2,000 paired resamples with 14-day circular blocks. They describe accuracy differences without adjusting for multiple comparisons. These are exploratory historical results. Confirm any selected settings on unseen dates.
