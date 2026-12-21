"""Backtest the LLM trader against simple baselines on recent real Binance candles.

python backtest.py BTC ETH [--days 60] [--end "2026-12-21 04:00"]    saves backtest.json
python backtest.py BTC ETH --cached                                  only LLM answers saved earlier, no new calls
python backtest.py BTC ETH --no-ai --days 172                        no LLM, saves backtest_long.json

- One decision per day, made on closed candles, executed at the NEXT candle's open.
- AI, MA crossover and random follow the same rules: max 10% per buy, SELL closes the position,
  5% stop-loss checked on every candle, max 20% in one coin, no buy for 24h after a stop-loss, 0.1% fee and 0.05% slippage.
- "AI + ML" is the same LLM, but it also sees the three ML predictions and its position.
- "ML only" has no LLM: buy when the models' average says up, sell when it says down.
- The ML models were trained and tuned only on data from before July 2026.
- With EVENTS = "cpi" the AI sees the US CPI reports that were already public at that moment.
  With "news" it gets "neutral" news, because no old headlines are available.
"""
import argparse
import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

import cpi
import llm
import predict
from config import CACHE_FILE, BACKTEST_FILE, COINS, DATA, EVENTS, FEE, INTERVAL, LONG_BACKTEST_FILE, MAX_PCT_PER_TRADE, MODEL, SLIPPAGE, START_CASH
from features import ML_COINS, VAL_END, load_history
from ledger import PaperLedger
from market import get_candles, indicators

STEP = 6          # 6 x 4h candles = 1 day
WINDOW = 200      # same history length as the live run
RANDOM_RUNS = 200
NO_NEWS = {"sentiment": "neutral", "summary": "No news data available."}


def signal(coin, action, size=MAX_PCT_PER_TRADE):
    return {"coin": coin, "action": action, "size_pct": size, "confidence": 100}


def simulate(coin, df, start, decide):
    """Return (equity at each close, trades, average % invested, win rate)."""
    led, curve, invested, pending = PaperLedger(coins=[coin]), [], [], None
    for i in range(start, len(df)):
        row = df.iloc[i]
        if pending:
            now = row["time"].to_pydatetime()
            if led.risk_check(pending, {coin: row["open"]}, now)[0]:
                led.execute(pending, {coin: row["open"]}, now)
            pending = None
        stop = led.stop_price(coin)
        if stop and row["low"] <= stop:      # a gap below the stop fills at the open, not at the stop
            led.stop_loss(coin, {coin: min(row["open"], stop)}, row["time"].to_pydatetime())
        eq = led.equity({coin: row["close"]})
        curve.append(eq)
        invested.append(1 - led.cash / eq)
        if (i - start) % STEP == 0 and i < len(df) - 1:
            pending = decide(i, led)
    return curve, len(led.trades), 100 * sum(invested) / len(invested), led.win_rate()


def buy_and_hold(df, start, pct):
    cost = START_CASH * pct / 100
    qty = cost * (1 - FEE) / (df["open"].iloc[start + 1] * (1 + SLIPPAGE))
    return [float(START_CASH)] + [START_CASH - cost + qty * c for c in df["close"].iloc[start + 1:]]


def max_drawdown(curve):
    peak, worst = curve[0], 0.0
    for v in curve:
        peak = max(peak, v)
        worst = min(worst, v / peak - 1)
    return worst * 100


def stats(curve, trades, invested, win_rate=None):
    return {"return_pct": round((curve[-1] / START_CASH - 1) * 100, 2), "max_drawdown_pct": round(max_drawdown(curve), 2),
            "trades": trades, "win_rate_pct": win_rate, "avg_invested_pct": round(invested, 1), "curve": [round(v, 2) for v in curve]}


def ml_predictions(coin, df, start):
    """{4h candle time: prediction}. A 4h candle opening at 04:00 closes with the hourly candle that opens at 07:00."""
    times = df["time"].iloc[start::STEP]
    blocks = predict.predict_at(load_history(), coin, [t + pd.Timedelta(hours=3) for t in times])
    return dict(zip(times, blocks.values()))


def ml_decider(coin, df, ml):
    def decide(i, led):
        block, held = ml[df["time"].iloc[i]], led.qty[coin] > 0
        avg = predict.average(block) if block else {"sideways": 1}
        side = max(avg, key=avg.get)
        return signal(coin, "BUY" if side == "up" and not held else "SELL" if side == "down" and held else "HOLD")
    return decide


def next_24h(df, i):
    """% change over the 24 hours after a decision, from the price where it would fill. None if not known yet."""
    if i + STEP >= len(df):
        return None
    return round(float(df["close"].iloc[i + STEP] / df["open"].iloc[i + 1] - 1) * 100, 2)


def ai_decider(coin, df, cache, decisions, ml=None, new_calls=True):
    """Every answer is added to decisions, with what the price did next (the LLM never sees that)."""
    system = llm.TRADER_SYSTEM if ml is None else llm.TRADER_SYSTEM_ML
    cpi_table = cpi.load()

    def decide(i, led):
        extra = () if ml is None else (ml[df["time"].iloc[i]], led.position(coin, {coin: df["close"].iloc[i]}))
        closed = df["time"].iloc[i] + pd.Timedelta(hours=4)      # the decision moment: only CPI reports already public
        event = cpi.latest(closed, cpi_table) if EVENTS == "cpi" else NO_NEWS
        prompt = llm.trader_prompt(coin, indicators(df.iloc[i - WINDOW + 1:i + 1]), event, *extra)
        key = hashlib.sha256((MODEL + system + prompt).encode()).hexdigest()
        if key not in cache:
            if not new_calls:
                raise llm.LLMError("no saved answer, and --cached allows no new calls")
            cache[key] = llm.reply(system, prompt)
            CACHE_FILE.write_text(json.dumps(cache))
        rec = llm.validate(coin, cache[key])
        label = rec["action"] if rec["valid"] else "INVALID"
        ok, why = led.risk_check(rec, {coin: df["close"].iloc[i]}, df["time"].iloc[i + 1].to_pydatetime())
        decisions.append({"time": df["time"].iloc[i].isoformat(), "action": label, "confidence": rec["confidence"],
                          "size_pct": rec["size_pct"], "risk_check": why, "next_24h_pct": next_24h(df, i)})
        print(f"  {df['time'].iloc[i]:%m-%d %H:%M}  {label:7} {rec['size_pct']:>4g}%  conf {rec['confidence']:>3g}  {why}")
        return rec
    return decide


def ma_decider(coin, df):
    sma20, sma50 = df["close"].rolling(20).mean(), df["close"].rolling(50).mean()

    def decide(i, led):
        up, held = sma20.iloc[i] > sma50.iloc[i], led.qty[coin] > 0
        return signal(coin, "BUY" if up and not held else "SELL" if held and not up else "HOLD")
    return decide


def random_result(coin, df, start):
    runs = []
    for seed in range(RANDOM_RUNS):
        rng = random.Random(seed)
        runs.append(simulate(coin, df, start, lambda i, led: signal(coin, rng.choice(["BUY", "SELL", "HOLD"]))))
    n = len(runs)
    s = stats([sum(r[0][k] for r in runs) / n for k in range(len(runs[0][0]))],
              round(sum(r[1] for r in runs) / n, 1), sum(r[2] for r in runs) / n)
    wins = [r[3] for r in runs if r[3] is not None]
    s["win_rate_pct"] = round(sum(wins) / len(wins), 1) if wins else None
    s["max_drawdown_pct"] = round(sum(max_drawdown(r[0]) for r in runs) / n, 2)
    finals = sorted((r[0][-1] / START_CASH - 1) * 100 for r in runs)
    s["range_5_95"] = [round(float(finals[int(n * q)]), 2) for q in (.05, .95)]
    return s


def count_actions(decisions):
    return dict(Counter(d["action"] for d in decisions))


def backtest(coin, days, use_ai, cache, end, new_calls=True):
    test = days * STEP
    df = get_candles(COINS[coin], limit=test + WINDOW + 1, end=end)
    start = len(df) - test - 1
    if start < WINDOW - 1:
        raise SystemExit(f"Not enough candles for {days} days")
    out, decisions, unfinished = {}, {}, []
    ml = None
    if coin in ML_COINS and df["time"].iloc[start] < VAL_END:
        print(f"{coin}: no ML, because the models were tuned on data up to {VAL_END:%Y-%m-%d}. Use fewer days.")
    elif coin in ML_COINS:
        ml = ml_predictions(coin, df, start)
    if ml:
        print(f"{coin}: ML predictions for {sum(b is not None for b in ml.values())} of {len(ml)} days")
    print(f"\n=== {coin}: {df['time'].iloc[start]:%Y-%m-%d} to {df['time'].iloc[-1]:%Y-%m-%d}")
    for name, m in [("AI trader", None), ("AI + ML", ml)] if use_ai else []:
        if name == "AI + ML" and not ml:
            continue
        print(f"  --- {name}")
        answers = []
        try:
            out[name] = stats(*simulate(coin, df, start, ai_decider(coin, df, cache, answers, m, new_calls)))
            decisions[name] = answers
        except llm.LLMError as e:
            print(f"  {name} left out, LLM stopped answering after {len(answers)} days: {e}")
            unfinished.append(name)
    if ml:
        out["ML only"] = stats(*simulate(coin, df, start, ml_decider(coin, df, ml)))
    out[f"Buy and hold {MAX_PCT_PER_TRADE}%"] = stats(buy_and_hold(df, start, MAX_PCT_PER_TRADE), 1, MAX_PCT_PER_TRADE)
    out["MA crossover"] = stats(*simulate(coin, df, start, ma_decider(coin, df)))
    out["Random (average)"] = random_result(coin, df, start)
    out["Buy and hold 100%"] = stats(buy_and_hold(df, start, 100), 1, 100)
    print(f"\n{'Strategy':20}{'Return %':>10}{'Max DD %':>10}{'Trades':>8}{'Win %':>8}{'Invested %':>12}")
    for name, s in out.items():
        print(f"{name:20}{s['return_pct']:>10}{s['max_drawdown_pct']:>10}{s['trades']:>8}{'-' if s['win_rate_pct'] is None else s['win_rate_pct']:>8}{s['avg_invested_pct']:>12}")
    print("Random 5%-95% range:", out["Random (average)"]["range_5_95"])
    if use_ai:
        print("Answers:", {n: count_actions(d) for n, d in decisions.items()})
    return {"times": [t.isoformat() for t in df["time"].iloc[start:]], "strategies": out,
            "ai_answers": count_actions(decisions.get("AI trader", [])), "ai_ml_answers": count_actions(decisions.get("AI + ML", [])),
            "decisions": decisions, "unfinished": unfinished}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("coins", nargs="*", default=["BTC", "ETH"])
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--no-ai", action="store_true")
    p.add_argument("--cached", action="store_true", help="use saved LLM answers only")
    p.add_argument("--end", type=lambda s: pd.Timestamp(s, tz="UTC"), help="open time of the last 4h candle to use (UTC)")
    a = p.parse_args()
    coins = [c.upper() for c in a.coins]
    if any(c not in COINS for c in coins):
        p.error(f"coins must be from {list(COINS)}")
    if not (a.no_ai or a.cached):
        llm.require_key()
    DATA.mkdir(exist_ok=True)
    cache = json.loads(CACHE_FILE.read_text()) if CACHE_FILE.exists() else {}
    results = {c: backtest(c, a.days, not a.no_ai, cache, a.end, not a.cached) for c in coins}
    if any(r["unfinished"] for r in results.values()):
        print("\nSome strategies are unfinished. LLM answers are saved: run again with the same --end to continue.")
    out = LONG_BACKTEST_FILE if a.no_ai else BACKTEST_FILE      # a run without the LLM never replaces the LLM results
    out.write_text(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "model": None if a.no_ai else MODEL, "days": a.days,
                               "interval": INTERVAL, "coins": results}))
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
