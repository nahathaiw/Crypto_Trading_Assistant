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

## 2026-12-21 evening — CryptoTrade review and assistant changes

Working tree based on `2b0b5cb`. No paid LLM calls, live orders, ledger resets or replacement of saved models during this work.

- Reviewed [CryptoTrade](https://aclanthology.org/2024.emnlp-main.63/) at commit `210da73`. Its four prompts cover market, news, reflection and trading. ETH wording persists across assets. The final prompt omits account state. Cross-trial memory appears disconnected. The MACD rule is contrarian.
- Replayed Oct 1–Dec 1, 2023 in that repository. Passive 50/50 portfolios returned 19.93% BTC, 11.39% ETH and 88.46% SOL, all above its 10% success threshold. The text “hold, price rose 10.5%” triggered a 50% buy. Full buys left negative cash after costs. These observations concern the reference simulator only.
- Added opt-in `--research` to the assistant. Market analysis, timestamped optional chain inputs, three completed decisions with 24h opportunity costs, and a confidence-based BUY cap supplement existing portfolio and risk checks. Analyst reports are recorded in the decision log. Signal scores ignore subsequent stops and position size.
- Added `--ablate` comparisons for market, chain, reflection and sizing plus trailing seven-day regimes and excess returns against 10% buy-and-hold. Separate research output files preserve original results. No chain feed was installed. No new real-LLM performance claim. The earlier paused AI + ML run remains paused.
- Moved shared code into `trading/` and `trading/ml/`, project documents into `notes/`, updated imports and links and retained root scripts, settings, models, website and data paths. Added the [research guide](README.md). All CLI modules imported successfully. [38/38 offline tests passed](../data/output/tests_20261221.txt), including simulated ablations, cache replay, publication time checks and reflection filtering.
- Saved ensemble accuracy was 46.50% vs 43.85% always sideways. Validation calibration check for 40–50% chance of an upward move showed BTC 43.1% predicted vs 30.6% observed (265 rows), ETH 43.3% vs 38.9% (1,196). These are forecasts, separate from LLM confidence. Calibration remains an experiment to try.

### Shared versus separate BTC and ETH models

All three saved models pool BTC and ETH examples without a coin ID. LSTM windows are built within each asset before pooling. All variants retain the BTC–ETH correlation feature. Compared the saved shared XGBoost to temporary in-memory fits with an ETH indicator or separate training rows per coin. Same validation dates and early stopping rules. Run `python -m experiments.compare_pooling` from the root with the environment activated. [Full results](../data/output/coin_compare_20261221.txt).

| July 1–Dec 20, 2026 UTC | BTC accuracy | ETH accuracy | BTC log loss | ETH log loss |
|---|---:|---:|---:|---:|
| Shared XGBoost | 49.19% | 43.25% | 1.02844 | 1.06874 |
| Shared with coin ID | 48.73% | 43.05% | 1.02862 | 1.06967 |
| Separate XGBoost | 48.47% | 41.82% | 1.02968 | 1.07546 |

Keep shared training for now. Each coin contributed 4,139 hourly observations with overlapping 24h labels. The already reviewed test window serves as exploratory evidence. Repeat on rolling windows before changing the architecture. Separate random forests and LSTMs remain untested. No trading returns measured here.

### Do the two coins move differently?

[Monthly breakdown](../data/output/coin_movement_20261221.txt) from the same fixed XGBoost fits. Across 4,139 aligned hourly observations, trailing 24h returns had correlation 0.887, standard deviations of 2.68% BTC and 3.12% ETH, opposite signs 13.0% of the time and different ±1% classes 23.5% of the time. Separate BTC had lower log loss in October and November, separate ETH in zero of six months. December is partial. These are overlapping observations and monthly slices of a single test, without monthly retraining.

### 2026-12-21 — Separate models trained and replayed

Saved 18 experimental models (two coins × three algorithms × three variants). Verified all three original weights by SHA-256. Each coin supplied 64,114 training and 8,736 validation rows before LSTM windowing. The [training log](../data/output/separate_training.txt) records selected settings. The validation grid also tried doubling one model's ensemble weight and temperature scaling. [All scores](../data/separate_results.json) and [console summary](../data/output/separate_evaluation.txt).

Equal-weight results across 4,139 hourly forecasts per coin from July 1 through December 20, 2026. The 173-day ML-only replay starts July 1 and ends December 21 at 04:00 UTC. It decides at 04:00 UTC each day, uses the next open, includes costs and checks stops on four-hour candles. Each asset has its own simulated account.

| Model | BTC accuracy | ETH accuracy | BTC return / drawdown | ETH return / drawdown |
|---|---:|---:|---:|---:|
| Shared | 49.43% | 43.56% | −2.82% / −4.66% | +0.66% / −4.91% |
| Separate fixed | 48.63% | 42.16% | −1.74% / −2.62% | +0.99% / −4.33% |
| Separate tuned | 48.71% | 42.33% | −2.40% / −2.97% | +0.99% / −4.33% |
| Separate moving threshold | 47.86% | 51.34% | −0.52% / −0.67% | −1.56% / −2.28% |

Passive 10% exposure returned −2.31% BTC and −0.58% ETH. Moving thresholds changed the labels and led to just two BTC and six ETH trades. Calibration and weighting yielded mixed results. The fixed separate ensemble improved returns and drawdowns in this sample despite weaker classification. These dates were previously examined. Keep pooled defaults pending rolling and fresh-period evaluation. No LLM or real-money trading.

A replay test exposed an assumption that the hourly index was named time. Set the name explicitly. All 41 offline tests passed and rerunning evaluation reproduced the console scores.

### 2026-12-21 — Review of five local clones in ~/btc-research

Read source and published result files at the revisions below. No third-party scripts were run or integrated. Figures here are reported by the repositories.

| Clone and revision | Files to study | Application to the assistant |
|---|---|---|
| btc-systematic-trading-research ce2aa63 | research.py, results/RESULTS.md | Compare monthly expanding refits using completed labels. Test costs per fill. Its 2021 logistic return fell from +19.6% at 7 bps to −1.8% at 15 bps. Its long/short execution differs from ours. |
| btc-prediction-benchmark 5aa6e80 | results/v19/t05_direction.csv, t06_trading.csv | Distinguish changes in successive forecasts from trade direction. XGB-price scored 48.60% vs 52.39% under those definitions. Our labels are three-class. Score them at the 04:00 UTC decision and report actionable signal coverage separately. |
| crypto-forecasting-benchmark 36cabd95a | src/experiment/train_test.py | Compare fixed-length rolling windows against expanding history. Fit scaling on each training window and preserve our 24-hour boundary gap. |
| Awesome-TradingAI ad68abd | src/quant_bench/evaluation/metrics.py, runtime/core/paper_broker.py under src/quant_bench | Track turnover, signal quality, execution audit records and processing of duplicate trading dates. |
| freqtrade 43d87a6 | freqtrade/optimize/analysis/lookahead.py | Extend existing feature causality tests to compare complete predictions and decisions with truncated history. |

Priority experiment: pooled vs separate models on the same daily decisions and dates, with each fold trained and tuned on earlier observations only. Include a simple baseline, exposure, drawdown, turnover and cost sensitivity. Previous hourly scores and daily replay outcomes alone cannot establish a persistent advantage.

### 2026-12-21 — Follow-up evaluation of the five btc-research repositories

This follow-up runs selected checks on the revisions listed above. [Repository check output](../data/output/repository_checks_20261221.txt). The ranking reflects usefulness for deciding between shared and separate BTC/ETH training. The projects have different targets, periods and trading rules, so their reported returns do not form a leaderboard.

| Priority and repository | What was checked | What to adopt or avoid |
|---|---|---|
| 1. btc-systematic-trading-research | All five temporal integrity and accounting tests passed. All 36 saved logistic monthly audits for 2021–23 showed the last training label available before refitting. Recomputed annual logistic returns from saved equity of +19.60%, −6.69%, +12.20%. | Use an expanding monthly evaluation with a label availability audit and explicit costs. The 2023 logistic strategy only traded 13 intervals. The published results are retrospective. No raw-price retraining performed. |
| 2. btc-prediction-benchmark | Read v19 direction, trading and calibrated test tables. XGB-price signal accuracy was 52.39%. Its nominal p-value was 0.00651, calibrated 0.01564 and Holm-adjusted across 16 tests 0.23460. | Report forecast definition, coverage and multiple comparisons. The adjusted result fails a 5% threshold. Provider data and local forecasts needed for independent verification are absent. |
| 3. crypto-forecasting-benchmark | Averaged the five saved log-return RMSE values per model for 13 models. Daily leaders were TCN for BTC (0.033054) and TBATS for ETH (0.042035). At 4h LightGBM led both (0.010697 and 0.011778). | Test fixed-length windows as a control for expanding refits. The best daily method varies by asset. The narrow differences and different regression task do not demonstrate a trading advantage. No new Darts fits. |
| 4. freqtrade | Tested the isolated analyze_indicators method with full vs shortened history. It flagged a one-bar future shift and left a trailing mean alone. | Add prediction and decision truncation tests. Its own documentation warns of untriggered signals and false positives. No engine or exchange launched. |
| 5. Awesome-TradingAI | Full import lacked platformdirs. Exercised the isolated evaluation metric with cash → full BTC → unchanged → cash at flat prices. Turnover was 0.5, 0, 0.5. A 15 bp one-way setting charged 7.5 bp on each transition. | Borrow separate signal and portfolio reports, but preserve the assistant's per-fill costs. This finding concerns the evaluation helper only. No paper broker or live adapter was run. |

#### Applying the checks to our own models

Run `python -m experiments.decision_audit` from the project root. [Saved output](../data/output/decision_audit_20261221.txt). Each equal-weight ensemble used the same 173 daily decisions at 04:00 UTC, July 1–December 20, 2026. The three-class ±1% label uses 24h close changes. Returns use next-open fills and existing ledger rules. Non-sideways forecasts include signals the account cannot execute. Each cost column reruns the full simulation with fee/slippage in basis points per fill.

| Asset and training | Accuracy | Non-sideways | 0/0 | 10/5 | 20/10 |
|---|---:|---:|---:|---:|---:|
| BTC shared | 51.45% | 37 | −2.55% | −2.82% | −3.08% |
| BTC separate fixed | 52.02% | 29 | −1.44% | −1.74% | −2.05% |
| BTC separate tuned | 52.02% | 28 | −2.10% | −2.40% | −2.70% |
| ETH shared | 43.93% | 65 | +1.15% | +0.66% | +0.17% |
| ETH separate fixed | 42.20% | 67 | +1.46% | +0.99% | +0.53% |
| ETH separate tuned | 42.20% | 67 | +1.46% | +0.99% | +0.53% |

Always sideways scored 51.45% BTC and 41.04% ETH. The separate BTC ensembles got 90/173 right versus 89/173 for that baseline. Every BTC variant lost even with zero costs. Separate fixed beat pooled on paper return across the three cost settings for both assets. This reuses the same reviewed period. Keep defaults unchanged and compare monthly rolling and expanding fits on additional periods before selection. Volatility labels were excluded to keep targets identical. All 41 assistant tests passed.

### 2026-12-21 — Data sources and matched order-flow experiment

- crypto-forecasting-benchmark uses Binance USDT klines (1,000 rows per checked BTC timeframe). Freqtrade can use several exchanges and includes a Binance archive adapter. Our checksum-verified [Binance archive](https://github.com/binance/binance-public-data) plus recent spot API candles remains the primary feed.
- Awesome-TradingAI pulls [OKX](https://www.okx.com/docs-v5/en/) public market data through CCXT. Some methods separately use RSS or CryptoCompare. OKX DNS failed locally, so no cross-exchange quality claim.
- btc-prediction-benchmark uses CoinMarketCap daily exports and [FRED TB3MS](https://fred.stlouisfed.org/series/TB3MS). [CMC historical API limits](https://coinmarketcap.com/api/resources/cmc-api-historical-data-whats-available-how-far-back-and-how-to-access-it/) make a free multi-year hourly OHLCV replacement unsuitable. FRED is useful for a monthly rate benchmark. CSV retrieval returned HTTP 403. Use published values only after release.
- btc-systematic-trading-research uses a course CSV with unverified venue, time convention and redistribution rights. Excluded.
- Local hourly grid per coin spans 2017-08-17 04:00 through 2026-12-21 10:00 UTC, with 170 missing grid hours, none after March 2023. First join exposed 43 off-grid February 2018 timestamps per coin. Excluded them without rounding or imputing. Verified aligned close and volume for 81,258 rows per coin from 224 checksum-checked monthly archives through November 2026.
- Run `python -m experiments.order_flow` with the assistant environment. Filtered monthly data are cached under ignored data/history/research. Compare separate XGBoost fits adding taker buy share over 1, 4 and 24 hours. Matched rows and existing split, five seeds, July–November 2026, 3,672 hourly forecasts and 153 daily decisions per coin. [Raw scores](../data/output/order_flow_20261221.txt).
- Mean daily accuracy BTC 53.99% → 53.33%, ETH 43.01% → 45.49%. Daily log loss BTC 0.99240 → 0.99011, ETH 1.05734 → 1.05463. Hourly accuracy BTC 50.41% → 50.67%, ETH 42.51% → 42.80%. Seeds reuse the same dates. Prioritize fresh-period ETH testing before adoption. No saved models or live settings changed. 41 tests passed.

### 2026-12-21 — Public derivatives and monthly walk-forward evaluation

Downloaded and verified 94 Binance USD-M monthly funding archives and 2,860 daily metrics archives covering Jan 2023 through Nov 2026. No missing files. Per coin, 4,290 funding observations. Retained 411,348 BTC and 411,602 ETH timestamped positioning rows after removing invalid observations and duplicate times. The longest gap in the filtered series was 10h30. Inputs are lagged one hour and expire. [Download summary](../data/output/derivatives.txt). FRED returned 403/timeouts and OKX DNS failed again, so both are excluded. No LLM calls, exchange orders or changes to the production models. Installed LightGBM 4.7.0 in the local environment.

[Commands and assumptions](../README.md#monthly-walk-forward-evaluation). Evaluated 23 monthly refits from Jan 2025 through Nov 2026. Each fit sees only earlier completed labels. Unlike the previous 173-day ensemble replay, this uses a 4-hour sampling stride for training and standalone classifiers. No comparison to the previous period is implied. The 699 UTC decision times per asset share one continuous paper account per variant and asset.

[Spot results](../data/output/walk_spot.csv) and [cost checks](../data/output/walk_spot_checks.csv). Shared vs separate baseline XGBoost paper returns were −3.62% vs −4.09% BTC and −8.12% vs −2.12% ETH. Paired 95% block-bootstrap accuracy differences in percentage points were BTC +0.72 [−0.57, +1.86] and ETH +0.86 [−2.00, +3.43]. Neither excludes zero. The ETH rolling 12-month spot variant earned +0.42% with costs vs −3.21% at double costs. Do not promote based on a selected window.

[Matched futures comparison](../data/output/walk_futures.csv) and [stress checks](../data/output/walk_futures_checks.csv). All 699 decisions per variant had usable inputs. Against the activity and flow control, adding positioning changed BTC from −7.90% to −4.79% and ETH from −4.82% to −2.68%. Adding funding alone hurt both. Combining all features returned −3.50% BTC and −6.13% ETH with expanding training. Matched control fits can differ from spot-only runs because unavailable historical inputs remove training rows across the comparison.

The highest observed full-feature rolling returns were −1.10% for BTC (3 months) and +0.72% for ETH (12 months). ETH fell to −1.76% at double costs. All BTC variants lost. The 10% passive comparisons returned −3.56% BTC and −4.92% ETH. Cash returned zero. The apparent winners were selected after comparing many variants. Keep the pooled default. Test on new dates before any deployment. No TCN or agent integration in this milestone.

Verified 1,242 coin/variant/month audit rows, 37,746 daily prediction rows and all 45 offline tests. Corrected small floating point probability normalization warnings before saving the final results. No paid data purchased.

### 2026-12-21 — Did the changes improve the original model?

Ran `python -m experiments.matched_review`. [Results](../data/output/matched_review.txt). Used July 1–November 30, 2026, the 153 common daily decisions after the original validation cutoff with archived walk-forward predictions. Same next-open execution, fees, stops and position limits for active strategies. This compares ML policies without the LLM. The original ensemble returned −1.66% BTC / +0.14% ETH. The fixed separate ensemble returned −1.79% / +0.47%. The monthly three-month BTC and twelve-month ETH models with derivatives returned −0.28% / +1.27% with smaller drawdowns. The simple 20/50 four-hour moving-average crossover earned +1.56% / +1.41%. Its longer 699-day result was +0.29% / −1.45%. Avoid choosing a strategy from this reused sample.

Diagnostic round trips on every up forecast with a fixed 24h exit after costs averaged −0.405% across nine BTC calls for the three-month model and −0.051% across eighteen ETH calls for the twelve-month model. These hypothetical trades exclude the ledger's stops and holding rules. Next compare entry filters and exit policies separately on forward paper data. No production change.

### 2026-12-21 — Benchmark 1

Local Git tag `benchmark-1` preserves the paper assistant before integrating an entry filter. It includes the earlier [hybrid study](../experiments/HYBRID.md), the [results](../data/output/hybrid/results.csv) and [saved ensemble comparison](../data/output/hybrid/saved_ensemble.csv). Ignored download caches and environment files remain outside the snapshot. The tracked paper ledger is unchanged. No new trading experiments were run for this release.

From July through November 2026 the trend gate on the saved ML ensemble changed BTC from −1.66% to −0.52% and ETH from +0.14% to +3.87%. Only 2 BTC and 10 ETH fills occurred with the gate. In the December check it blocked all buys and missed ETH gains. The simpler trend rule also lagged the moving-average baseline in 2024. No claim of persistent profitability or full LLM validation.

### 2026-12-21 — Optional paper trend filter after Benchmark 1

Added `--trend-filter` on top of `benchmark-1` (cd829f6). Requires a clear upward ensemble vote and a close above a rising 50-day average for paper buys. The paper cycle uses the existing rounded ML probabilities. Missing forecasts, including SOL, block entry. The check expires at the next four-hour boundary. Existing sells, stops and default commands are unchanged. Only software checks were run for this integration.

### 2026-12-21 — Paper trading default

Enabled the trend filter by default for approval, auto and research paper cycles. Use `--no-trend-filter` for the original entry behavior. Tag `benchmark-1` remains at cd829f6. SOL purchases are blocked while no SOL forecast exists. No model calls, ledger resets, new trading experiments or scheduled runs.

### 2026-12-21 — Real AI in a falling and a rising market

`gpt-6.1-terra`, CPI prompts, one decision per day, normal backtest rules without the trend filter. Falling: 60 days to 21 December. Rising: 90 days to 1 October, chosen because prices rose from July to September. The CPI table has no report for those dates, so the AI saw "not available". Total cost about $1.36, including Research in the falling market.

| Return | BTC falling | ETH falling | BTC rising | ETH rising |
|---|---:|---:|---:|---:|
| AI trader | -0.26% | -0.16% | +1.78% | +0.68% |
| AI + ML | 0.00% | 0.00% | 0.00% | 0.00% |
| Research | 0.00% | 0.00% | not run | not run |
| Buy and hold 10% | -4.42% | -3.74% | +3.49% | +5.56% |
| Random (average) | -3.00% | -3.54% | +1.63% | +2.55% |

AI + ML and Research answered HOLD every day. The AI trader's rising-market results are inside the random range, so they do not show skill. With the trend filter applied to the same answers, every AI buy was blocked in both markets ([output](../data/output/trend_filter_ai_20261221.txt)). The filter is still on by default in the paper cycle. One change to `trading/research.py`: an unusable analyst report no longer stops the run.
