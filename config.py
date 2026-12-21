"""Settings and risk rules. They live in code, so the LLM cannot change them."""
import os
from pathlib import Path

MODEL = os.environ.get("CRYPTO_MODEL", "openai:gpt-6.1-terra")      # another model writes its own result files
COINS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "SOL": "SOLUSDT"}
INTERVAL = "4h"
EVENTS = "cpi"             # "cpi": US inflation reports only. "news": RSS headlines, rated by the LLM
DATA_API = "https://data-api.binance.vision/api/v3"
FEEDS = ["https://www.coindesk.com/arc/outboundfeeds/rss/", "https://cointelegraph.com/rss"]
KEYWORDS = {"BTC": ["bitcoin", "btc"], "ETH": ["ethereum", "eth", "ether"], "SOL": ["solana", "sol"]}

START_CASH = 10_000        # fake USDT
FEE = 0.001                # 0.1% per trade
SLIPPAGE = 0.0005          # 0.05%: buys fill a little higher, sells a little lower
STOP_LOSS_PCT = 5          # sell if a position falls this far below its average buy price
MAX_PCT_PER_TRADE = 10     # % of total equity
MAX_COIN_PCT = 20          # most of the total equity that one coin may take up
MAX_TRADES_PER_DAY = 3     # buys only: selling is never blocked by this limit
COOLDOWN_HOURS = 24        # no new buy of a coin for this long after its stop-loss
MIN_CONFIDENCE = 60

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DOCS = ROOT / "docs"
LEDGER_FILE = DATA / "ledger.json"
LOG_FILE = DATA / "decision_log.csv"
SCENARIO_FILE = DATA / "scenarios.json"
_TAG = "" if MODEL.startswith("groq:openai/gpt-oss-120b") else "_" + MODEL.replace(":", "-").replace("/", "-")
BACKTEST_FILE = DATA / f"backtest{_TAG}.json"
LONG_BACKTEST_FILE = DATA / "backtest_long.json"
CPI_FILE = DATA / "cpi_releases.csv"
HEADLINE_FILE = DATA / "headlines.csv"
OUTCOME_FILE = DATA / "outcomes.csv"
CACHE_FILE = DATA / f"backtest_llm_cache{_TAG}.json"
