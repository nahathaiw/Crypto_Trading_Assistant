"""Paper ledger (fake balance, real prices) and the hard-coded risk rules."""
import json
from datetime import datetime, timezone

from config import (COINS, FEE, MAX_PCT_PER_TRADE, MAX_TRADES_PER_DAY, MIN_CONFIDENCE, SLIPPAGE, START_CASH,
                    STOP_LOSS_PCT)


class PaperLedger:
    def __init__(self, cash=START_CASH, coins=COINS):
        self.cash = float(cash)
        self.qty = {c: 0.0 for c in coins}
        self.cost = {c: 0.0 for c in coins}    # USDT spent on the open position
        self.trades = []

    def equity(self, prices):
        return self.cash + sum(q * prices[c] for c, q in self.qty.items())

    def position(self, coin, prices):
        pct = 100 * self.qty[coin] * prices[coin] / self.equity(prices)
        return {"holding": self.qty[coin] > 0, "exposure_pct": round(pct, 1)}

    def trades_on(self, day):
        return sum(1 for t in self.trades if t["why"] != "stop-loss" and datetime.fromisoformat(t["time"]).date() == day)

    def risk_check(self, rec, now=None):
        now = now or datetime.now(timezone.utc)
        if rec["action"] == "HOLD":
            return False, "HOLD: nothing to do"
        if rec["confidence"] < MIN_CONFIDENCE:
            return False, f"confidence {rec['confidence']:g} < {MIN_CONFIDENCE}"
        if self.trades_on(now.date()) >= MAX_TRADES_PER_DAY:
            return False, "max trades per day reached"
        if rec["action"] == "SELL" and self.qty[rec["coin"]] <= 0:
            return False, "nothing to sell"
        if rec["action"] == "BUY":
            if rec["size_pct"] <= 0:
                return False, "size is 0"
            if rec["size_pct"] > MAX_PCT_PER_TRADE:
                return False, f"size {rec['size_pct']:g}% > {MAX_PCT_PER_TRADE}%"
            if self.cash <= 0:
                return False, "no cash left"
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
            usdt = min(self.equity(prices) * rec["size_pct"] / 100, self.cash)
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
        path.write_text(json.dumps({"cash": self.cash, "qty": self.qty, "cost": self.cost, "trades": self.trades,
                                    "last_prices": prices, "last_equity": self.equity(prices)}, indent=2))

    @classmethod
    def load(cls, path):
        led = cls()
        if path.exists():
            d = json.loads(path.read_text())
            led.cash, led.trades = d["cash"], d["trades"]
            led.qty.update(d["qty"])
            led.cost.update(d["cost"])
        return led
