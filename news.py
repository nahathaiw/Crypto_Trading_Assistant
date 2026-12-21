"""Save every new headline with the time we first saw it. Old headlines cannot be bought back later,
so this builds the news history that a future backtest needs. No LLM and no key needed.

python news.py        collect once (monitor.py also does this every hour)
"""
from datetime import datetime, timezone

import pandas as pd

from config import HEADLINE_FILE
from trading.journal import append_csv
from trading.ledger import locked
from trading.market import get_news


def save_headlines(items, path=HEADLINE_FILE):
    """Append headlines we do not have yet. Returns how many were new."""
    with locked(path):
        seen = set(pd.read_csv(path, dtype=str, keep_default_na=False)["title"]) if path.exists() else set()
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        new = {x["title"]: {"first_seen": now, **x} for x in reversed(items) if x["title"] and x["title"] not in seen}
        if new:
            append_csv(path, list(new.values()))
    return len(new)


if __name__ == "__main__":
    items = get_news()
    print(f"{len(items)} headlines, {save_headlines(items)} new, saved in {HEADLINE_FILE.name}")
