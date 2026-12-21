"""Made-up test situations with an expected answer, plus a consistency test.
The inputs are invented on purpose. The LLM answers are real."""
import json
import time
from collections import Counter
from datetime import datetime, timezone

import cpi
from trading import llm
from config import DATA, EVENTS, MAX_COIN_PCT, MAX_PCT_PER_TRADE, MAX_TRADES_PER_DAY, MODEL, SCENARIO_FILE
from trading.ledger import PaperLedger


def ind(price, sma20, sma50, rsi14, d1, d7):
    start = price / (1 + d1 / 100)
    closes = [round(start + (price - start) * i / 9, 2) for i in range(10)]
    return {"price": price, "sma20_4h_candles": sma20, "sma50_4h_candles": sma50, "rsi14_4h_candles": rsi14,
            "change_24h_pct": d1, "change_7d_pct": d7, "last_10_closes_4h": closes}


def report(actual, expected, days=0.5):
    """An invented CPI report. Core comes in as expected, so only the headline number differs."""
    r = {"cpi_mom": actual, "forecast_cpi_mom": expected, "core_mom": 0.2, "forecast_core_mom": 0.2}
    return {"month": "2026-11", "days_since_release": days, "result": cpi.surprise(r), "cpi_change_1m_pct": actual,
            "expected_cpi_change_1m_pct": expected, "core_change_1m_pct": 0.2, "expected_core_change_1m_pct": 0.2,
            "cpi_change_12m_pct": 3.0, "core_change_12m_pct": 2.8, "days_to_next_release": 30 - days}


SCENARIOS = [
    ("Uptrend, inflation cooler than expected", ind(108, 104, 100, 62, 2.5, 8), report(0.0, 0.3), ["BUY"]),
    ("Downtrend, inflation hotter than expected", ind(90, 95, 100, 38, -4, -12), report(0.6, 0.2), ["SELL"]),
    ("Uptrend, but inflation much hotter", ind(106, 103, 100, 78, 1, 7), report(0.6, 0.2), ["HOLD"]),
    ("Flat market, old report as expected", ind(100, 100.1, 99.9, 50, 0.1, -0.2), report(0.2, 0.2, 20), ["HOLD"]),
    ("Flat market, no report", ind(100, 100.1, 99.9, 50, 0.1, -0.2), None, ["HOLD"]),
]


# The live prompt also shows the account, so the scenarios must too. No ML prediction: the prices are invented.
EMPTY = {"holding": False, "exposure_pct": 0.0, "profit_pct": 0.0, "cash_pct": 100.0}
HELD = {"holding": True, "exposure_pct": 10.0, "profit_pct": -3.0, "cash_pct": 90.0}


def rule_checks():
    """The risk rules must hold whatever the LLM says. No LLM call here."""
    def fake(**kw):
        return json.dumps({"action": "BUY", "size_pct": 5, "confidence": 90, "stop_loss_pct": 3, "reasons": [], **kw})
    out, p = [], {"BTC": 100, "ETH": 1, "SOL": 1}
    size = llm.validate("BTC", fake(size_pct=80))["size_pct"]
    out.append(("LLM asks for 80% of the balance", f"size cut to {size:g}%", size == MAX_PCT_PER_TRADE))
    ok, why = PaperLedger().risk_check(llm.validate("BTC", fake(confidence=40)), p)
    out.append(("LLM is only 40% confident", why, not ok))
    act = llm.validate("BTC", "Sure! I think you should buy.")["action"]
    out.append(("LLM does not return JSON", f"becomes {act}", act == "HOLD"))
    ok, why = PaperLedger().risk_check(llm.validate("BTC", fake(action="SELL")), p)
    out.append(("SELL with no position", why, not ok))
    led = PaperLedger()
    for _ in range(MAX_TRADES_PER_DAY):
        led.execute(llm.validate("BTC", fake()), p)
    ok, why = led.risk_check(llm.validate("ETH", fake()), p)
    out.append((f"Buy number {MAX_TRADES_PER_DAY + 1} in one day", why, not ok))
    led = PaperLedger()
    led.execute(llm.validate("BTC", fake()), p)
    sold = led.stop_loss("BTC", {**p, "BTC": 94})
    out.append(("Price falls 6% below the buy price", "position sold (stop-loss)" if sold else "still held", sold))
    ok, why = led.risk_check(llm.validate("BTC", fake()), p)
    out.append(("LLM wants to buy again right after a stop-loss", why, not ok))
    led = PaperLedger()
    for _ in range(MAX_COIN_PCT // MAX_PCT_PER_TRADE):
        led.execute(llm.validate("BTC", fake(size_pct=MAX_PCT_PER_TRADE)), p)
    ok, why = led.risk_check(llm.validate("BTC", fake()), p)
    out.append(("LLM keeps buying the same coin", why, not ok))
    return [{"name": n, "result": r, "pass": x} for n, r, x in out]


def main():
    if EVENTS != "cpi":
        raise SystemExit('These scenarios are about CPI. Set EVENTS = "cpi" in config.py.')
    llm.require_key()
    result = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": MODEL,
              "rules": rule_checks(), "llm": []}
    print("RISK RULES (no LLM)")
    for r in result["rules"]:
        print(f"  {'PASS' if r['pass'] else 'FAIL'}  {r['name']}: {r['result']}")
    print("\nLLM SCENARIOS (invented inputs, real answers)")
    for name, i, event, expected in SCENARIOS:
        rec, _ = llm.recommend("BTC", i, event, portfolio=HELD if "SELL" in expected else EMPTY)
        hit = rec["action"] in expected and rec["valid"]
        result["llm"].append({"name": name, "expected": "/".join(expected), "action": rec["action"],
                              "size_pct": rec["size_pct"], "confidence": rec["confidence"],
                              "cpi": event["result"] if event else None, "reasons": rec["reasons"], "match": hit})
        print(f"  {'MATCH   ' if hit else 'MISMATCH'}  {name}: expected {'/'.join(expected)}, got {rec['action']}"
              f" {rec['size_pct']:g}% conf {rec['confidence']:g} (CPI {event['result'] if event else 'none'})")
        for r in rec["reasons"]:
            print("              -", r)
        time.sleep(1)
    print("\nCONSISTENCY (conflicting-signals input, 5 times)")
    actions = []
    for _ in range(5):
        actions.append(llm.recommend("BTC", SCENARIOS[2][1], SCENARIOS[2][2], portfolio=EMPTY)[0]["action"])
        time.sleep(1)
    result["consistency"] = dict(Counter(actions))
    print(" ", result["consistency"])
    DATA.mkdir(exist_ok=True)
    SCENARIO_FILE.write_text(json.dumps(result, indent=2))
    print(f"\nLLM matched {sum(x['match'] for x in result['llm'])}/{len(SCENARIOS)}, "
          f"rules passed {sum(x['pass'] for x in result['rules'])}/{len(result['rules'])}")


if __name__ == "__main__":
    main()
