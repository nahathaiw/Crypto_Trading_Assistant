"""One full cycle: prices -> indicators -> news -> LLM -> risk check -> approval -> paper trade -> log.

python run_cycle.py            approval mode (asks y/n before each trade)
python run_cycle.py --auto     auto mode (paper trades by itself)
python run_cycle.py --reset    start again with a fresh ledger and log (old files go to data/backup)
"""
import argparse
from datetime import datetime, timezone

import pandas as pd

import llm
import predict
from config import COINS, DATA, LEDGER_FILE, LOG_FILE, START_CASH, STOP_LOSS_PCT
from ledger import PaperLedger
from market import get_all_headlines, get_candles, get_price, headlines_for, indicators


def reset():
    backup = DATA / "backup" / datetime.now().strftime("%Y%m%d-%H%M%S")
    for f in (LEDGER_FILE, LOG_FILE):
        if f.exists():
            backup.mkdir(parents=True, exist_ok=True)
            f.rename(backup / f.name)


def live_prices():
    return {c: get_price(s) for c, s in COINS.items()}


def log(row):
    DATA.mkdir(exist_ok=True)
    new = pd.DataFrame([row])
    if LOG_FILE.exists():      # rewrite, so rows from before a new column keep their values and get a blank
        new = pd.concat([pd.read_csv(LOG_FILE, dtype=str, keep_default_na=False), new])
    new.to_csv(LOG_FILE, index=False)


def make_row(mode, coin, price, rec, why, decision, ind=None, sent=None, n_heads=0, ml=None):
    ind, sent = ind or {}, sent or {}
    return {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": mode, "coin": coin, "price": price,
            "rsi14": ind.get("rsi14_4h_candles"), "sma20": ind.get("sma20_4h_candles"), "sma50": ind.get("sma50_4h_candles"),
            "change_24h_pct": ind.get("change_24h_pct"), "change_7d_pct": ind.get("change_7d_pct"), "headlines": n_heads,
            "sentiment": sent.get("sentiment", ""), "news_summary": sent.get("summary", ""),
            "action": rec["action"], "size_pct": rec["size_pct"], "confidence": rec["confidence"],
            "stop_loss_pct": rec["stop_loss_pct"], "valid_llm_output": rec["valid"],
            "reasons": " | ".join(rec["reasons"]), "risk_check": why, "decision": decision,
            **{f"ml_{c}": round(p, 2) for c, p in (predict.average(ml) if ml else {}).items()}}


def check_stops(ledger, prices, mode):
    """The stop-loss is a fixed rule: it sells in both modes, without asking."""
    sold = []
    for coin in COINS:
        if ledger.stop_loss(coin, prices):
            ledger.save(LEDGER_FILE, prices)
            rec = {"action": "SELL", "size_pct": 0, "confidence": 0, "stop_loss_pct": STOP_LOSS_PCT, "valid": True,
                   "reasons": [f"price fell {STOP_LOSS_PCT}% below the average buy price"]}
            log(make_row(mode, coin, prices[coin], rec, "stop-loss", "executed"))
            sold.append(coin)
    return sold


def analyse(coin, news, ml, position):
    """Return (indicators, sentiment, recommendation, number of headlines, ML prediction) for one coin."""
    ind, heads = indicators(get_candles(COINS[coin])), headlines_for(coin, news)
    try:
        sent = llm.news_sentiment(coin, heads)
        rec, raw = llm.recommend(coin, ind, sent, ml, position)
        if not rec["valid"]:
            print(f"\nInvalid LLM answer for {coin}: {raw[:500]!r}")
    except llm.LLMError as e:
        print(f"\nLLM unavailable: {e}")
        sent, rec = {"sentiment": "neutral", "summary": "LLM unavailable."}, llm.fallback(coin, "LLM unavailable")
    return ind, sent, rec, len(heads), ml


def settle(ledger, mode, coin, analysis, prices, approved):
    """Risk check, then trade if approved, then log. Returns (risk result, decision)."""
    ind, sent, rec, n, ml = analysis
    ok, why = ledger.risk_check(rec)
    decision = "skipped" if not ok else "executed" if approved else "rejected by me"
    if decision == "executed":
        ledger.execute(rec, prices)
    ledger.save(LEDGER_FILE, prices)
    log(make_row(mode, coin, prices[coin], rec, why, decision, ind, sent, n, ml))
    return why, decision


def ask():
    try:
        return input("Approve this trade? (y/n) ").strip().lower() == "y"
    except EOFError:
        return False


def run_cycle(ledger, mode):
    news, prices, ml_all = get_all_headlines(), live_prices(), predict.predict_live()
    print(f"Mode: {mode} | {len(news)} headlines | equity {ledger.equity(prices):.2f} USDT")
    for coin in check_stops(ledger, prices, mode):
        print(f"STOP-LOSS: sold {coin} at {prices[coin]}")
    for coin in COINS:
        analysis = ind, sent, rec, n, ml = analyse(coin, news, ml_all.get(coin), ledger.position(coin, prices))
        ok, why = ledger.risk_check(rec)
        print(f"\n=== {coin} @ {prices[coin]} (last closed candle {ind['price']}) | RSI {ind['rsi14_4h_candles']} | SMA20 {ind['sma20_4h_candles']}"
              f" | SMA50 {ind['sma50_4h_candles']} | 24h {ind['change_24h_pct']}% | 7d {ind['change_7d_pct']}%")
        print(f"News ({n} headlines): {sent['sentiment']} - {sent['summary']}")
        if ml:
            print("ML next 24h: " + " | ".join(f"{m} up {ml[m]['up']:.0%} side {ml[m]['sideways']:.0%} down {ml[m]['down']:.0%}"
                                              for m in predict.NAMES))
        else:
            print("ML next 24h: no prediction for this coin")
        print(f"LLM: {rec['action']} {rec['size_pct']:g}%  confidence {rec['confidence']:g}")
        for r in rec["reasons"]:
            print("  -", r)
        print("Risk check:", why)
        approved = ok and (mode == "auto" or ask())
        print("Decision:", settle(ledger, mode, coin, analysis, prices, approved)[1])
    print(f"\nEquity now: {ledger.equity(prices):.2f} USDT | cash {ledger.cash:.2f} | log: {LOG_FILE.name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--auto", action="store_true")
    p.add_argument("--reset", action="store_true")
    a = p.parse_args()
    llm.require_key()
    if a.reset:
        reset()
        print(f"Ledger reset to {START_CASH} USDT (paper money)")
    run_cycle(PaperLedger.load(LEDGER_FILE), "auto" if a.auto else "approval")
