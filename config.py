"""Settings and risk rules. They live in code, so the LLM cannot change them."""
from pathlib import Path

MODEL = "groq:openai/gpt-oss-120b"
COINS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "SOL": "SOLUSDT"}
INTERVAL = "4h"
DATA_API = "https://data-api.binance.vision/api/v3"
FEEDS = ["https://www.coindesk.com/arc/outboundfeeds/rss/", "https://cointelegraph.com/rss"]
KEYWORDS = {"BTC": ["bitcoin", "btc"], "ETH": ["ethereum", "eth", "ether"], "SOL": ["solana", "sol"]}

START_CASH = 10_000        # fake USDT
FEE = 0.001                # 0.1% per trade
SLIPPAGE = 0.0005          # 0.05%: buys fill a little higher, sells a little lower
STOP_LOSS_PCT = 5          # sell if a position falls this far below its average buy price
MAX_PCT_PER_TRADE = 10     # % of total equity
MAX_TRADES_PER_DAY = 3
MIN_CONFIDENCE = 60

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DOCS = ROOT / "docs"
LEDGER_FILE = DATA / "ledger.json"
LOG_FILE = DATA / "decision_log.csv"
SCENARIO_FILE = DATA / "scenarios.json"
BACKTEST_FILE = DATA / "backtest.json"
CACHE_FILE = DATA / "backtest_llm_cache.json"
