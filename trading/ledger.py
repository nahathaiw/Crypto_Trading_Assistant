"""Paper ledger (fake balance, real prices) and the hard-coded risk rules."""
import contextlib
import fcntl
import json
import os
from datetime import datetime, timedelta, timezone

from config import (COINS, COOLDOWN_HOURS, FEE, MAX_COIN_PCT, MAX_PCT_PER_TRADE, MAX_TRADES_PER_DAY, MIN_CONFIDENCE,
                    SLIPPAGE, START_CASH, STOP_LOSS_PCT)


@contextlib.contextmanager
def locked(path):
    """Only one program at a time may change the ledger and the log. Keep it short: never wait for a person inside."""
    path.parent.mkdir(exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


class PaperLedger:
    def __init__(self, cash=START_CASH, coins=COINS):
        self.cash = float(cash)
        self.qty = {c: 0.0 for c in coins}
        self.cost = {c: 0.0 for c in coins}    # USDT spent on the open position
        self.trades = []

    def equity(self, prices):
        return self.cash + sum(q * prices[c] for c, q in self.qty.items())

    def position(self, coin, prices):
        """What the LLM is told about the account."""
        equity, held = self.equity(prices), bool(self.qty[coin] > 0)
        profit = 100 * (self.qty[coin] * prices[coin] / self.cost[coin] - 1) if held else 0.0
        return {"holding": held, "exposure_pct": round(self.exposure(coin, prices), 1),
                "profit_pct": round(profit, 1), "cash_pct": round(100 * self.cash / equity, 1)}

    def exposure(self, coin, prices):
        """% of the total equity in this coin."""
        return 100 * self.qty[coin] * prices[coin] / self.equity(prices)

    def buys_on(self, day):
        return sum(1 for t in self.trades if t["action"] == "BUY" and datetime.fromisoformat(t["time"]).date() == day)

    def cooling_down(self, coin, now):
        return any(t["coin"] == coin and t["why"] == "stop-loss"
                   and timedelta(0) <= now - datetime.fromisoformat(t["time"]) < timedelta(hours=COOLDOWN_HOURS) for t in self.trades)

    def risk_check(self, rec, prices, now=None):
        now = now or datetime.now(timezone.utc)
        if rec["action"] == "HOLD":
            return False, "HOLD: nothing to do"
        if rec["confidence"] < MIN_CONFIDENCE:
            return False, f"confidence {rec['confidence']:g} < {MIN_CONFIDENCE}"
        if rec["action"] == "SELL" and self.qty[rec["coin"]] <= 0:
            return False, "nothing to sell"
        if rec["action"] == "BUY":
            if self.buys_on(now.date()) >= MAX_TRADES_PER_DAY:
                return False, "max buys per day reached"
            if self.cooling_down(rec["coin"], now):
                return False, f"stop-loss less than {COOLDOWN_HOURS}h ago"
            if "trend_filter" in rec:
                if rec["trend_filter"] != "passed":
                    return False, f"trend filter: {rec['trend_filter']}"
                if now >= rec["trend_expires"]:
                    return False, "trend filter: stale decision after candle close"
            if rec["size_pct"] <= 0:
                return False, "size is 0"
            if rec["size_pct"] > MAX_PCT_PER_TRADE:
                return False, f"size {rec['size_pct']:g}% > {MAX_PCT_PER_TRADE}%"
            if self.cash <= 0:
                return False, "no cash left"
            if self.exposure(rec["coin"], prices) > MAX_COIN_PCT - 1:      # less than 1% of room is not worth a trade
                return False, f"already at the {MAX_COIN_PCT}% limit for this coin"
        return True, "ok"

    def stop_price(self, coin):
        """Price that triggers the stop-loss, or None without a position."""
        if self.qty[coin] <= 0:
            return None
        return self.cost[coin] * (1 - FEE) / self.qty[coin] * (1 - STOP_LOSS_PCT / 100)

    def stop_loss(self, coin, prices, now=None):
        """Close the position if the price is at or below the stop. No approval and no daily limit."""
        stop = self.stop_price(coin)
        if stop is None or prices[coin] > stop:
            return False
        self.execute({"coin": coin, "action": "SELL"}, prices, now, why="stop-loss")
        return True

    def win_rate(self):
        """% of closed positions that made money after fees and slippage, or None if none closed."""
        pnl = [t["pnl"] for t in self.trades if t["action"] == "SELL"]
        return round(100 * sum(p > 0 for p in pnl) / len(pnl), 1) if pnl else None

    def execute(self, rec, prices, now=None, why="signal"):
        now = now or datetime.now(timezone.utc)
        coin, pnl = rec["coin"], None
        price = prices[coin] * (1 + SLIPPAGE if rec["action"] == "BUY" else 1 - SLIPPAGE)
        if rec["action"] == "BUY":
            room = max(0.0, MAX_COIN_PCT - self.exposure(coin, prices))      # a buy is cut to fit the limit per coin
            usdt = min(self.equity(prices) * min(rec["size_pct"], room) / 100, self.cash)
            qty = usdt * (1 - FEE) / price
            self.cash -= usdt
            self.qty[coin] += qty
            self.cost[coin] += usdt
        else:  # SELL always closes the whole position in this coin
            qty = self.qty[coin]
            got = qty * price * (1 - FEE)
            pnl = got - self.cost[coin]
            self.cash += got
            self.qty[coin] = self.cost[coin] = 0.0
        self.trades.append({"time": now.isoformat(), "coin": coin, "action": rec["action"],
                            "qty": qty, "price": price, "pnl": pnl, "why": why})

    def save(self, path, prices):
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(".tmp")      # write, then swap: a crash cannot leave half a ledger
        tmp.write_text(json.dumps({"cash": self.cash, "qty": self.qty, "cost": self.cost, "trades": self.trades,
                                   "last_prices": prices, "last_equity": self.equity(prices)}, indent=2))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        led = cls()
        if path.exists():
            d = json.loads(path.read_text())
            led.cash, led.trades = d["cash"], d["trades"]
            led.qty.update(d["qty"])
            led.cost.update(d["cost"])
        return led
