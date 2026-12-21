"""The decision log, and the stop-loss check shared by run_cycle.py and monitor.py. No LLM or ML here,
so a problem with those cannot stop the stop-loss."""
import json
from datetime import datetime, timezone

import pandas as pd

from config import COINS, DATA, LEDGER_FILE, LOG_FILE, STOP_LOSS_PCT
from trading.ledger import PaperLedger, locked
from trading.market import get_price


def live_prices():
    return {c: get_price(s) for c, s in COINS.items()}


def append_csv(path, rows):
    """Rewrite the file, so rows from before a new column keep their values and get a blank."""
    DATA.mkdir(exist_ok=True)
    new = pd.DataFrame(rows)
    if path.exists():
        new = pd.concat([pd.read_csv(path, dtype=str, keep_default_na=False), new])
    tmp = path.with_suffix(".tmp.csv")
    new.to_csv(tmp, index=False)
    tmp.replace(path)


def make_row(mode, coin, price, rec, why, decision, ind=None, sent=None, n_heads=0, ml=None, position=None):
    """One line of the log. ml: average probability per class. position: what the LLM was told about the account."""
    ind, sent = ind or {}, sent or {}
    return {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": mode, "coin": coin, "price": price,
            "rsi14": ind.get("rsi14_4h_candles"), "sma20": ind.get("sma20_4h_candles"), "sma50": ind.get("sma50_4h_candles"),
            "change_24h_pct": ind.get("change_24h_pct"), "change_7d_pct": ind.get("change_7d_pct"), "headlines": n_heads,
            "sentiment": sent.get("sentiment", ""), "news_summary": sent.get("summary", ""),
            "action": rec["action"], "size_pct": rec["size_pct"], "confidence": rec["confidence"],
            "stop_loss_pct": rec["stop_loss_pct"], "valid_llm_output": rec["valid"],
            "reasons": " | ".join(rec["reasons"]), "risk_check": why, "decision": decision,
            **({"trend_filter": rec["trend_filter"]} if "trend_filter" in rec else {}),
            **({"analysts": json.dumps(rec["analysts"])} if "analysts" in rec else {}),
            **{f"ml_{c}": round(p, 2) for c, p in (ml or {}).items()},
            **{f"account_{k}": v for k, v in (position or {}).items()}}


def check_stops(mode):
    """Sell every position at or below its stop, in both modes, without asking. Returns [(coin, price)]."""
    prices, sold = live_prices(), []
    with locked(LEDGER_FILE):
        ledger = PaperLedger.load(LEDGER_FILE)
        for coin in COINS:
            if ledger.stop_loss(coin, prices):
                ledger.save(LEDGER_FILE, prices)
                rec = {"action": "SELL", "size_pct": 0, "confidence": 0, "stop_loss_pct": STOP_LOSS_PCT, "valid": True,
                       "reasons": [f"price fell {STOP_LOSS_PCT}% below the average buy price"]}
                append_csv(LOG_FILE, [make_row(mode, coin, prices[coin], rec, "stop-loss", "executed")])
                sold.append((coin, prices[coin]))
    return sold
