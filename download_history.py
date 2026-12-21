"""Download all 1-hour BTC and ETH candles from Binance's public archive into data/history/.

python download_history.py BTC ETH
"""
import hashlib
import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from config import COINS, DATA, DATA_API

BASE = "https://data.binance.vision/data/spot/monthly/klines"
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades", "tb", "tq", "ig"]
KEEP = ["time", "open", "high", "low", "close", "volume", "quote_volume", "trades"]


def month(symbol, m):
    url = f"{BASE}/{symbol}/1h/{symbol}-1h-{m}.zip"
    r = requests.get(url, timeout=30)
    if r.status_code == 404:
        return m, None
    r.raise_for_status()
    want = requests.get(url + ".CHECKSUM", timeout=30).text.split()[0]
    if hashlib.sha256(r.content).hexdigest() != want:
        raise ValueError(f"bad checksum: {url}")
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        return m, pd.read_csv(z.open(z.namelist()[0]), header=None, names=COLS)


def recent(symbol, start_ms):
    """The archive has full months only, so the current month comes from the API."""
    rows = []
    while True:
        r = requests.get(f"{DATA_API}/klines", timeout=15,
                         params={"symbol": symbol, "interval": "1h", "startTime": start_ms, "limit": 1000})
        r.raise_for_status()
        rows += r.json()
        if len(r.json()) < 1000:
            break
        start_ms = rows[-1][0] + 1
    df = pd.DataFrame(rows, columns=COLS)
    return df[df["close_time"] < pd.Timestamp.now(tz="UTC").timestamp() * 1000]


def download(coin):
    symbol = COINS[coin]
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    months = [str(p) for p in pd.period_range("2017-08", now, freq="M")][:-1]
    with ThreadPoolExecutor(8) as pool:
        parts = dict(pool.map(lambda m: month(symbol, m), months))
    missing = [m for m, d in parts.items() if d is None]
    df = pd.concat([d for d in parts.values() if d is not None])
    # The archive switched from milliseconds to microseconds in 2025.
    df["open_time"] = df["open_time"].where(df["open_time"] < 10**14, df["open_time"] // 1000)
    df = pd.concat([df, recent(symbol, int(df["open_time"].max()) + 1)])
    df["time"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    df = df[KEEP].drop_duplicates("time").sort_values("time")
    for c in KEEP[1:]:
        df[c] = df[c].astype(float)
    hours = int((df["time"].iloc[-1] - df["time"].iloc[0]).total_seconds() // 3600) + 1
    out = DATA / "history" / f"{symbol}_1h.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, date_format="%Y-%m-%d %H:%M:%S%z")
    print(f"{coin}: {len(df):,} candles, {df['time'].iloc[0]:%Y-%m-%d %H:%M} to {df['time'].iloc[-1]:%Y-%m-%d %H:%M} UTC, "
          f"{hours - len(df)} missing hours, close {df['close'].min():,.0f} to {df['close'].max():,.0f}, "
          f"{out.stat().st_size / 1e6:.1f} MB; months not in archive: {missing or 'none'}")


if __name__ == "__main__":
    for c in sys.argv[1:] or ["BTC", "ETH"]:
        download(c.upper())
