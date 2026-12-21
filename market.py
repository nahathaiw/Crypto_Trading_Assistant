"""Binance candles, news headlines and indicators. No LLM here."""
import re
import time

import feedparser
import pandas as pd
import requests

from config import COINS, DATA_API, FEEDS, INTERVAL, KEYWORDS


def fetch(path, tries=3, **params):
    """Binance request. A short network problem should not stop the stop-loss."""
    for attempt in range(tries):
        try:
            r = requests.get(f"{DATA_API}/{path}", params=params, timeout=15)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(1 + attempt)


def get_candles(symbol, interval=INTERVAL, limit=200, end=None):
    """Return only CLOSED candles: Binance also sends the one still in progress.
    With end, return the candles that opened at or before that time."""
    rows, stop = [], {} if end is None else {"endTime": int(end.timestamp() * 1000)}
    while len(rows) <= limit:                    # Binance sends at most 1000 at a time, so go back page by page
        page = fetch("klines", symbol=symbol, interval=interval, limit=min(limit + 1 - len(rows), 1000), **stop)
        if not page:
            break
        rows, stop = page + rows, {"endTime": page[0][0] - 1}
    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time", "qv", "n", "tb", "tq", "ig"]
    df = pd.DataFrame(rows, columns=cols)
    df = df[df["close_time"] < pd.Timestamp.now(tz="UTC").timestamp() * 1000].tail(limit)
    df["time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    return df[["time", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def get_price(symbol):
    return float(fetch("ticker/price", symbol=symbol)["price"])


def rsi(close, n=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def indicators(df):
    c = df["close"]
    return {
        "price": round(float(c.iloc[-1]), 4),
        "sma20_4h_candles": round(float(c.rolling(20).mean().iloc[-1]), 4),
        "sma50_4h_candles": round(float(c.rolling(50).mean().iloc[-1]), 4),
        "rsi14_4h_candles": round(float(rsi(c).iloc[-1]), 1),
        "change_24h_pct": round(float(c.iloc[-1] / c.iloc[-7] - 1) * 100, 2),
        "change_7d_pct": round(float(c.iloc[-1] / c.iloc[-43] - 1) * 100, 2),
        "last_10_closes_4h": [round(float(x), 2) for x in c.tail(10)],
    }


def get_news():
    """[{source, title, published, link}] from every feed that answers."""
    items = []
    for url in FEEDS:
        try:
            r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0 (RSS reader)"})
            r.raise_for_status()
            items += [{"source": url.split("/")[2].removeprefix("www."), "title": e.get("title", ""),
                       "published": e.get("published", ""), "link": e.get("link", "")} for e in feedparser.parse(r.content).entries]
        except requests.RequestException as e:
            print(f"WARNING: news feed failed: {url} ({type(e).__name__})")
    return items


def headlines_for(coin, all_items, max_n=8):
    words = KEYWORDS[coin]
    return [t for t in all_items if any(re.search(rf"\b{w}\b", t.lower()) for w in words)][:max_n]
