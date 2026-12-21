"""One full cycle: stop-loss -> prices -> indicators -> news -> LLM -> risk check -> approval -> paper trade -> log.

python run_cycle.py            approval mode (asks y/n before each trade)
python run_cycle.py --auto     auto mode (paper trades by itself)
python run_cycle.py --reset    start again with a fresh ledger and log (old files go to data/backup)
"""
import argparse
from datetime import datetime, timezone

import requests

import cpi
from trading import llm
from trading import research, trend
from config import COINS, DATA, EVENTS, LEDGER_FILE, LOG_FILE, START_CASH
from trading.journal import append_csv, check_stops, live_prices, make_row
from trading.ledger import PaperLedger, locked
from trading.market import get_candles, get_news, headlines_for, indicators
from news import save_headlines


def reset():
    backup = DATA / "backup" / datetime.now().strftime("%Y%m%d-%H%M%S")
    with locked(LEDGER_FILE):
        for f in (LEDGER_FILE, LOG_FILE):
            if f.exists():
                backup.mkdir(parents=True, exist_ok=True)
                f.rename(backup / f.name)


def ml_predictions():
    """The ML predictions are extra input, so any problem with them only means the cycle runs without them."""
    try:
        import predict
        return predict.predict_live()
    except Exception as e:
        print(f"WARNING: no ML predictions ({type(e).__name__}: {e})")
        return {}


def analyse(coin, news, ml, position, enhanced=False, trend_filter=True):
    """Return (indicators, sentiment, recommendation, number of headlines, ML prediction) for one coin."""
    bars = get_candles(COINS[coin], limit=trend.HISTORY if trend_filter else 200)
    ind, heads = indicators(bars.tail(200)), headlines_for(coin, news)
    try:
        if EVENTS == "cpi":
            event = cpi.latest()
            sent = {"sentiment": "CPI " + event["result"] if event else "no CPI", "summary": cpi.describe(event)}
        else:
            event = sent = llm.news_sentiment(coin, heads)
        if enhanced:
            history = research.live_history(coin, datetime.now(timezone.utc))
            reports = research.reports(coin, bars.tail(200), ind, history, llm.reply)
            print(coin, reports)
            rec, raw = research.recommend(coin, ind, event, ml, position, reports, llm.reply)
        else:
            rec, raw = llm.recommend(coin, ind, event, ml, position)
        if not rec["valid"]:
            print(f"\nInvalid LLM answer for {coin}: {raw[:500]!r}")
    except llm.LLMError as e:
        print(f"\nLLM unavailable: {e}")
        sent, rec = {"sentiment": "neutral", "summary": "LLM unavailable."}, llm.fallback(coin, "LLM unavailable")
    if trend_filter and rec["action"] == "BUY":
        probabilities = None
        if ml:
            import predict
            probabilities = predict.average(ml)
        at, reason = trend.check_buy(bars, probabilities, datetime.now(timezone.utc))
        rec = rec.copy()
        rec["trend_filter"] = reason or "passed"
        rec["trend_expires"] = (at + trend.BAR).to_pydatetime()
    return ind, sent, rec, len(heads), ml


def settle(mode, coin, analysis, approved, position=None):
    """Fresh prices, risk check, then trade if approved, then log. Returns (risk result, decision, price)."""
    ind, sent, rec, n, ml = analysis
    prices = live_prices()      # the LLM or the approval may have taken minutes
    with locked(LEDGER_FILE):   # load again: monitor.py may have sold something in the meantime
        ledger = PaperLedger.load(LEDGER_FILE)
        ok, why = ledger.risk_check(rec, prices)
        decision = "skipped" if not ok else "executed" if approved else "rejected by me"
        if decision == "executed":
            ledger.execute(rec, prices)
        ledger.save(LEDGER_FILE, prices)
        if ml:
            import predict
            ml = predict.average(ml)
        append_csv(LOG_FILE, [make_row(mode, coin, prices[coin], rec, why, decision, ind, sent, n, ml, position)])
    return why, decision, prices[coin]


def ask():
    try:
        return input("Approve this trade? (y/n) ").strip().lower() == "y"
    except EOFError:
        return False


def run_coin(coin, mode, news, ml, enhanced=False, trend_filter=True):
    prices, ledger = live_prices(), PaperLedger.load(LEDGER_FILE)
    position = ledger.position(coin, prices)
    analysis = ind, sent, rec, n, ml = analyse(coin, news, ml, position, enhanced, trend_filter)
    ok, why = ledger.risk_check(rec, prices)
    print(f"\n=== {coin} @ {prices[coin]} (last closed candle {ind['price']}) | RSI {ind['rsi14_4h_candles']} | SMA20 {ind['sma20_4h_candles']}"
          f" | SMA50 {ind['sma50_4h_candles']} | 24h {ind['change_24h_pct']}% | 7d {ind['change_7d_pct']}%")
    print(f"Account: {position}")
    print(f"US CPI: {sent['summary']}" if EVENTS == "cpi" else f"News ({n} headlines): {sent['sentiment']} - {sent['summary']}")
    if ml:
        print("ML next 24h: " + " | ".join(f"{m} up {p['up']:.0%} side {p['sideways']:.0%} down {p['down']:.0%}"
                                          for m, p in ml.items() if m != "horizon"))
    else:
        print("ML next 24h: no prediction for this coin")
    print(f"LLM: {rec['action']} {rec['size_pct']:g}%  confidence {rec['confidence']:g}")
    for r in rec["reasons"]:
        print("  -", r)
    print("Risk check:", why)
    approved = ok and (mode == "auto" or ask())
    why, decision, price = settle(mode, coin, analysis, approved, position)
    print(f"Decision: {decision} at {price} ({why})")


def run_cycle(mode, enhanced=False, trend_filter=True):
    for coin, price in check_stops(mode):      # first, before anything that can fail
        print(f"STOP-LOSS: sold {coin} at {price}")
    news = [] if EVENTS == "cpi" else get_news()
    if news:
        save_headlines(news)
    print("Paper BUY trend filter:", "on" if trend_filter else "off (Benchmark 1)")
    ml_all = ml_predictions()
    print(f"Mode: {mode} | " + ("US CPI reports, no news" if EVENTS == "cpi" else f"{len(news)} headlines"))
    for coin in COINS:
        try:
            run_coin(coin, mode, [x["title"] for x in news], ml_all.get(coin), enhanced, trend_filter)
        except requests.RequestException as e:
            print(f"\nWARNING: skipped {coin}, no market data ({type(e).__name__})")
    prices, ledger = live_prices(), PaperLedger.load(LEDGER_FILE)
    print(f"\nEquity now: {ledger.equity(prices):.2f} USDT | cash {ledger.cash:.2f} | log: {LOG_FILE.name}")


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--auto", action="store_true")
    p.add_argument("--reset", action="store_true")
    p.add_argument("--research", action="store_true", help="add market analysis, reflection and confidence sizing")
    p.add_argument("--trend-filter", action=argparse.BooleanOptionalAction, default=True,
                   help="require an upward ML forecast and a rising 50-day trend for buys (default on)")
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    llm.require_key()
    if a.reset:
        reset()
        print(f"Ledger reset to {START_CASH} USDT (paper money)")
    run_cycle("auto" if a.auto else "approval", a.research, a.trend_filter)
