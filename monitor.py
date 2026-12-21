"""Risk monitor: checks the stop-loss on its own, so it does not depend on run_cycle.py being started.

python monitor.py           check every 5 minutes until Ctrl+C, and collect headlines every hour
python monitor.py --once    check once and stop (for cron)

It only works while this computer is on. The 5% stop is a trigger, not a guaranteed maximum loss:
the price can fall further between two checks.
"""
import argparse
import time
from datetime import datetime

from config import LEDGER_FILE
from trading.journal import check_stops
from trading.ledger import PaperLedger
from trading.market import get_news
from news import save_headlines

EVERY, NEWS_EVERY = 300, 3600      # seconds


def say(text):
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {text}", flush=True)


def check():
    held = [c for c, q in PaperLedger.load(LEDGER_FILE).qty.items() if q > 0]
    if not held:
        return "no open positions"
    sold = check_stops("monitor")
    return "; ".join(f"STOP-LOSS: sold {c} at {p}" for c, p in sold) or f"{', '.join(held)} above the stop"


def safely(job):
    """One failed check must not end the monitor."""
    try:
        return job()
    except Exception as e:
        return f"WARNING: check failed, trying again next time ({type(e).__name__}: {e})"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--once", action="store_true")
    if p.parse_args().once:
        say(check())
        return
    news_at = 0.0
    while True:
        say(safely(check))
        if time.time() - news_at >= NEWS_EVERY:
            say(safely(lambda: f"{save_headlines(get_news())} new headlines saved"))
            news_at = time.time()
        time.sleep(EVERY)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        say("stopped")
