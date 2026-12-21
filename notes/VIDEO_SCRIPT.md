# Demo video script (target 2:40, limit 3:00)

Before recording: open the website, the slides, and a terminal in the project folder. Run `source .env_openai` **before** you start recording, and never open that file on screen. Make the terminal text large.

| Time | Show | Say |
|---|---|---|
| 0:00–0:20 | Website, top of the page | "Hi, this is my AI Crypto Trading Assistant. It reads market data, suggests a trade and explains why. Fixed safety rules decide if the trade is allowed. It only uses paper money." |
| 0:20–0:45 | Slide 4, the flow | "Python gets real prices from Binance and calculates the indicators. Three machine learning models estimate the next 24 hours. The language model reads those, plus the latest US inflation report, and answers buy, sell or hold." |
| 0:45–1:35 | Terminal: `.venv/bin/python run_cycle.py` | "Here is a live run. For each coin I see the numbers, the decision, the confidence and the reasons. If the rules allow a trade, I answer y or n. Every decision is saved in a log." |
| 1:35–1:55 | Slide 7, the rules | "The AI cannot change these rules. It can use at most ten percent per buy, and there is a five percent stop-loss. If its answer is not valid, the code changes it to hold." |
| 1:55–2:30 | Slide 11, falling and rising market | "I tested it in two markets. When prices fell, the AI bought only once per coin and lost less than half a percent. When prices rose, it bought more often and made one point eight percent on Bitcoin and zero point seven percent on Ethereum. That is still less than simply holding ten percent." |
| 2:30–2:40 | Slide 14, trade-offs | "So it works as a careful assistant that explains itself. It has not shown that it can beat the market. Thank you." |

If the live run is slow, cut the waiting time in the edit. If all three answers are HOLD, say: "Today it chose to hold, and here is why." Do not wait for a trade.
