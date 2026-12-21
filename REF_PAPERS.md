# Reference papers

50 papers related to this project, collected on 2026-12-21 from arXiv and web search.

- Notes are based on abstracts, not the full papers. For papers marked †, only search excerpts were read. Check a paper before citing it.
- Most are arXiv preprints, which may not be peer reviewed. For arXiv papers, the year is when the first version was posted.
- **Read first:** 10, 14, 16, 25, 36.

## A. LLM trading assistants

| # | Paper | Authors | Year | Why it fits |
|---|---|---|---|---|
| 1 | [A Reflective LLM-based Agent to Guide Zero-shot Cryptocurrency Trading](https://arxiv.org/abs/2407.09546) | Yuan Li et al. | 2024 | Daily LLM crypto trading using news and on-chain data |
| 2 | [LLM-Powered Multi-Agent System for Automated Crypto Portfolio Management](https://arxiv.org/abs/2501.00826) | Yichen Luo et al. | 2025 | Separate market, news and trading agents |
| 3 | [An Adaptive Multi Agent Bitcoin Trading System](https://arxiv.org/abs/2510.08068) | Aadi Singhi | 2025 | Feeds written critiques back into prompts |
| 4 | [SwingGuard: Risk-Conditioned Multi-Agent Swing Trading with Dual-Timescale Governance](https://arxiv.org/abs/2610.12988) | Junzhou Su et al. | 2026 | BTC/ETH swing trading with a 5-minute risk controller |
| 5 | [Can AI Make Money in Crypto? Measuring the Gap from Backtests to Real Markets](https://arxiv.org/abs/2609.34510) | Xingtong Yu et al. | 2026 | Compares backtest, paper and real-money trading |
| 6 | [Multi-Agent Analysis of Off-Exchange Public Information for Cryptocurrency Market Trend Prediction](https://arxiv.org/abs/2510.08268) | Kairan Hong et al. | 2025 | Combines news and indicators; targets sideways markets |
| 7 | [TradingAgents: Multi-Agents LLM Financial Trading Framework](https://arxiv.org/abs/2412.20138) | Yijia Xiao et al. | 2024 | Analyst, trader and risk roles |
| 8 | [FinMem: A Performance-Enhanced LLM Trading Agent with Layered Memory and Character Design](https://arxiv.org/abs/2311.13743) | Yangyang Yu et al. | 2023 | Gives an LLM trader memory |
| 9 | [FinPos: A Position-Aware Trading Agent System for Real Financial Markets](https://arxiv.org/abs/2510.27251) | Bijia Liu, Ronghao Dang | 2025 | Tells the agent its position, like our new prompt |
| 10 | [AllPath: Layered Verification for a Deployed, Self-Revising LLM Trading Agent under Human-Gated and Autonomous Regimes](https://arxiv.org/abs/2610.26662) | Tian Zhang, Meng Li | 2026 | Code rules, LLM and human approval on paper money; the closest to our design |

## B. Testing LLM traders fairly

| # | Paper | Authors | Year | Why it fits |
|---|---|---|---|---|
| 11 | [When Agents Trade: Live Multi-Market Trading Benchmark for LLM Agents](https://arxiv.org/abs/2510.11695) | Lingfei Qian et al. | 2025 | Live crypto and stock benchmark |
| 12 | [LiveTradeBench: Seeking Real-World Alpha with Large Language Models](https://arxiv.org/abs/2511.03628) | Haofei Yu, Fenghai Li, Jiaxuan You | 2025 | 50-day live test of 21 LLMs |
| 13 | [StockBench: Can LLM Agents Trade Stocks Profitably In Real-world Markets?](https://arxiv.org/abs/2510.02209) | Yanxu Chen et al. | 2025 | Most LLMs struggle to beat buy and hold |
| 14 | [LLM Trading Agents Earn Beta, Not Alpha: A Look-Ahead-Free Benchmark](https://arxiv.org/abs/2611.19530) | Jackson Wang | 2026 | No significant alpha in 91 runs of six models |
| 15 | [The Alpha Illusion: Reported Alpha from LLM Trading Agents Should Not Be Treated as Deployment Evidence](https://arxiv.org/abs/2605.16895) | Yuxuan Ye et al. | 2026 | Says LLM confidence is not a tradable probability |
| 16 | [Short Windows, Unmodelled Costs, Unknown Cutoffs: A Pre-Registered Evidence Audit of 91 LLM Trading Papers](https://arxiv.org/abs/2611.18934) | Henry Zhang | 2026 | 51% of the papers with a trading test deduct no costs |
| 17 | [Writing Rules and Returns-Only Inputs for Better Evaluation of LLM Trading Agents in Financial Backtests across Three Markets](https://arxiv.org/abs/2612.17914) | Hanyue Shen et al. | 2026 | LLM-written rules beat daily decisions in 27 of 36 cases |
| 18 | [The Only Edge Was Memorized in Training: LLM Trading Agents Around Earnings and Bad News](https://arxiv.org/abs/2611.22177) | Jackson Wang | 2026 | The only gains came from memorized data |
| 19 | [What survives honest evaluation? Leakage-safe, search-aware assessment of LLM-driven trading strategy discovery](https://arxiv.org/abs/2608.27734) | Eray Gençay | 2026 | Every LLM-found strategy was rejected |
| 20 | [Look-Ahead Bias and Point-in-Time Modeling in LLM-Based Financial Forecasting: A Survey](https://arxiv.org/abs/2612.13003) | Yuetong Wu, Yi Yang | 2026 | How to detect and reduce future leakage |

## C. News and sentiment

| # | Paper | Authors | Year | Why it fits |
|---|---|---|---|---|
| 21 | [FinBERT: Financial Sentiment Analysis with Pre-trained Language Models](https://arxiv.org/abs/1908.10063) | Dogu Araci | 2019 | Standard financial sentiment baseline |
| 22 | [Can ChatGPT Forecast Stock Price Movements? Return Predictability and Large Language Models](https://arxiv.org/abs/2304.07619) | Alejandro Lopez-Lira, Yuehua Tang | 2023 | LLM headline scores predict later drift |
| 23 | [Assessing Look-Ahead Bias in Stock Return Predictions Generated By GPT Sentiment Analysis](https://arxiv.org/abs/2309.17322) | Paul Glasserman, Caden Lin | 2023 | Tests hiding company names in headlines |
| 24 | [Deep Learning and NLP in Cryptocurrency Forecasting: Integrating Financial, Blockchain, and Social Media Data](https://arxiv.org/abs/2311.14759) | Vincent Gurgul, Stefan Lessmann, Wolfgang Karl Härdle | 2023 | Text data improved BTC/ETH forecasts |
| 37 | [FinBERT-BiLSTM: A Deep Learning Model for Predicting Volatile Cryptocurrency Market Prices Using Market Sentiment Dynamics](https://arxiv.org/abs/2411.12748) | Mabsur Fatin Bin Hossain et al. | 2024 | Adds sentiment to BTC/ETH forecasts |
| 38 | [Can ChatGPT Compute Trustworthy Sentiment Scores from Bloomberg Market Wraps?](https://arxiv.org/abs/2401.05447) | Baptiste Lefort et al. | 2024 | Sentiment helps short term, then reverses |
| 39 | [Using Sentiment and Technical Analysis to Predict Bitcoin with Machine Learning](https://arxiv.org/abs/2410.14532) | Arthur Emanuel de Oliveira Carosia | 2024 | Fear & Greed Index plus indicators |

## D. Machine-learning prediction

| # | Paper | Authors | Year | Why it fits |
|---|---|---|---|---|
| 25 | [Machine Learning-Based Bitcoin Trading Under Transaction Costs: Evidence From Walk-Forward Forecasting](https://arxiv.org/abs/2606.00060) | Andrei Bysik, Robert Ślepaczuk | 2026 | Hourly BTC with XGBoost and LSTM; the closest to our ML part. Simple up/down trading failed after 0.1% costs |
| 26 | [Anticipating cryptocurrency prices using machine learning](https://arxiv.org/abs/1805.08550) | Laura Alessandretti et al. | 2018 | ML strategies on 1,681 coins |
| 27 | [A Comprehensive Analysis of Machine Learning Models for Algorithmic Trading of Bitcoin](https://arxiv.org/abs/2407.18334) | Abdul Jabbar, Syed Qaisar Jalil | 2024 | 41 models compared; Random Forest among the best |
| 28 | [Forecasting Economically Significant Bitcoin Moves: A Multi-Scale TCN with Profit-Optimized Thresholds](https://arxiv.org/abs/2608.26174) | Parsa Yousefnezhad, Gholamreza Mansourfar, Mohammadreza Feizi Derakhshi | 2026 | Predicts moves above a threshold, like our labels |
| 29 | [Cryptocurrency Price Forecasting Using XGBoost Regressor and Technical Indicators](https://arxiv.org/abs/2407.11786) | Abdelatif Hafid et al. | 2024 | Uses EMA and MACD features |
| 30 | [crypto price prediction using lstm+xgboost](https://arxiv.org/abs/2506.22055) | Mehul Gautam | 2025 | Combines two of our models |
| 31 | [Technical Analysis Meets Machine Learning: Bitcoin Evidence](https://arxiv.org/abs/2511.00665) | José Ángel Islas Anguiano, Andrés García-Medina | 2025 | LSTM against EMA crossover and buy and hold |
| 32 | [Stock Price Prediction Using Triple Barrier Labeling and Raw OHLCV Data: Evidence from Korean Markets](https://arxiv.org/abs/2504.02249) | Sungwoo Kang | 2025 | Alternative to our +/-1% labels |
| 33 | [Forecasting and Trading Cryptocurrencies with Machine Learning Under Changing Market Conditions](https://pmc.ncbi.nlm.nih.gov/articles/PMC7785332/) † | Helder Sebastião, Pedro Godinho | 2021 | Model ensemble with costs, including ETH |
| 34 | [Short-term bitcoin market prediction via machine learning](https://publikationen.bibliothek.kit.edu/1000150665/149388567) † | Patrick Jaquart, David Dann, Christof Weinhardt | 2021 | Profits disappeared after costs |
| 35 | [Prediction of cryptocurrency returns using machine learning](https://repository.bilkent.edu.tr/bitstream/11693/77044/1/Prediction_of_cryptocurrency_returns_using_machine_learning.pdf) † | Erdinc Akyildirim, Ahmet Goncu, Ahmet Sensoy | 2020 | Compares SVM, Random Forest and others |
| 36 | [Bitcoin Price Prediction: Peer-Reviewed Evidence and Social Media Discourse](https://arxiv.org/abs/2606.00071) | Carlos Baquero | 2026 | No study robustly beats a naive baseline at short-to-medium horizons; recommends stricter testing |

## E. Backtesting, stop-loss and market efficiency

| # | Paper | Authors | Year | Why it fits |
|---|---|---|---|---|
| 40 | [Determining Optimal Trading Rules without Backtesting](https://arxiv.org/abs/1408.1159) | Peter P. Carr, Marcos Lopez de Prado | 2014 | Avoids overfitting trading rules |
| 41 | [The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality](https://papers.ssrn.com/abstract=2460551) † | David H. Bailey, Marcos López de Prado | 2014 | Corrects for trying many strategies |
| 42 | [Deep Reinforcement Learning for Cryptocurrency Trading: Practical Approach to Address Backtest Overfitting](https://arxiv.org/abs/2209.05559) | Berend Jelmer Dirk Gort et al. | 2022 | Rejects overfitted agents |
| 43 | [Optimal Stop-Loss and Take-Profit Parameterization for Autonomous Trading Agent Swarm](https://arxiv.org/abs/2604.27150) | Nathan Li, Aikins Laryea, Yigit Ihlamur | 2026 | Tests exits on 900+ trades |
| 44 | [Determining Optimal Stop-Loss Thresholds via Bayesian Analysis of Drawdown Distributions](https://arxiv.org/abs/1609.00869) | Antoine Emil Zambelli | 2016 | A method for choosing our 5% stop |
| 45 | [On the Evolution of Cryptocurrency Market Efficiency](https://arxiv.org/abs/1904.09403) | Akihiko Noda | 2019 | BTC is usually more efficient than ETH |
| 46 | [Technical trading and cryptocurrencies](https://link.springer.com/article/10.1007/s10479-019-03357-1) † | Robert Hudson, Andrew Urquhart | 2019 | About 15,000 rules; none predicted BTC out of sample |

## F. Safety and confidence

| # | Paper | Authors | Year | Why it fits |
|---|---|---|---|---|
| 47 | [TradeTrap: Are LLM-based Trading Agents Truly Reliable and Faithful?](https://arxiv.org/abs/2512.02261) | Lewen Yan et al. | 2025 | Small faults can cause large losses |
| 48 | [FinVault: Benchmarking Financial Agent Safety in Execution-Grounded Environments](https://arxiv.org/abs/2601.07853) | Zhi Yang et al. | 2026 | Tests prompt injection on financial agents |
| 49 | [Calibrating Verbalized Probabilities for Large Language Models](https://arxiv.org/abs/2410.06707) | Cheng Wang et al. | 2024 | Relevant to our confidence >= 60 rule |
| 50 | [Wired for Overconfidence: A Mechanistic Perspective on Inflated Verbalized Confidence in LLMs](https://arxiv.org/abs/2604.01457) | Tianyi Zhao et al. | 2026 | Why LLMs state inflated confidence |

## What this suggests for the project

1. Act on ML signals only when the predicted probability is clearly high (25).
2. Do not present confidence 60 as a 60% chance of being right (15, 49, 50).
3. Keep trading costs and simple baselines in every test (16).
4. A 60-day backtest is too short to prove skill. Test more coins and periods (14, 16).
