"""Was the LLM right, and does a higher confidence mean it is right more often? No LLM and no key needed.

python outcomes.py

For every BUY or SELL answer, also the blocked ones, compare the price 24 hours later. A BUY is right if the price
went up, a SELL if it went down. Fees are not counted: this scores the opinion, not the trade.
"""
import json

import pandas as pd

from config import BACKTEST_FILE, COINS, LOG_FILE, OUTCOME_FILE
from trading.market import get_candles

HOURS = 24
ENOUGH = 100      # answers needed before the table means much


def by_confidence(rows):
    """Group finished BUY and SELL answers by confidence, in steps of 10."""
    groups = {}
    for r in rows:
        if r["action"] in ("BUY", "SELL") and r["next_24h_pct"] is not None:
            low = int(r["confidence"] // 10 * 10)
            groups.setdefault(low, []).append(r["next_24h_pct"] * (1 if r["action"] == "BUY" else -1))
    return [{"confidence": f"{low}-{low + 9}", "answers": len(g), "right": sum(x > 0 for x in g),
             "avg_gain_pct": round(sum(g) / len(g), 2)} for low, g in sorted(groups.items())]


def live_rows():
    """Logged LLM decisions, with the price change over the next 24 hours once that time has passed."""
    if not LOG_FILE.exists():
        return []
    log = pd.read_csv(LOG_FILE)
    log = log[(log["risk_check"] != "stop-loss") & log["valid_llm_output"].astype(bool)]
    known = pd.read_csv(OUTCOME_FILE) if OUTCOME_FILE.exists() else pd.DataFrame(columns=["time", "coin", "next_24h_pct"])
    known = {(r.time, r.coin): r.next_24h_pct for r in known.itertuples()}
    rows = []
    for r in log.itertuples():
        due, change = pd.Timestamp(r.time) + pd.Timedelta(hours=HOURS), known.get((r.time, r.coin))
        if change is None and due < pd.Timestamp.now(tz="UTC"):
            later = get_candles(COINS[r.coin], "1m", 1, end=due - pd.Timedelta(minutes=1))["close"].iloc[-1]
            change = round((later / r.price - 1) * 100, 2)
        rows.append({"time": r.time, "coin": r.coin, "action": r.action, "confidence": r.confidence, "next_24h_pct": change})
    done = [r for r in rows if r["next_24h_pct"] is not None]
    if done:
        pd.DataFrame(done).to_csv(OUTCOME_FILE, index=False)
    print(f"Live decisions: {len(rows)}, of which {len(done)} are at least {HOURS} hours old")
    return done


def show(name, rows):
    table = by_confidence(rows)
    n = sum(t["answers"] for t in table)
    print(f"\n{name}: {n} finished BUY or SELL answers")
    for t in table:
        print(f"  confidence {t['confidence']}: right {t['right']} of {t['answers']}, average gain {t['avg_gain_pct']:+.2f}%")
    if n < ENOUGH:
        print(f"  Too few to conclude anything (aim for {ENOUGH} or more).")


def main():
    show("Live", live_rows())
    if BACKTEST_FILE.exists():
        coins = json.loads(BACKTEST_FILE.read_text())["coins"]
        for name in ("AI trader", "AI + ML"):
            rows = [d for c in coins.values() for d in c.get("decisions", {}).get(name, [])]
            if rows:
                show(f"Backtest, {name}", rows)


if __name__ == "__main__":
    main()
