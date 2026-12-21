"""Cache checksum-verified public Binance USD-M observations for offline research."""
import hashlib
import io
import time
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
import requests

from config import DATA
from trading.ml.features import ML_COINS

ROOT = DATA / "history" / "derivatives"
BASE = "https://data.binance.vision/data/futures/um"
START, END = "2023-01-01", "2026-11-30"
LOCAL = threading.local()
FIELDS = ["sum_open_interest", "count_long_short_ratio"]


def fetch(coin, kind, date):
    symbol = coin + "USDT"
    cadence = "daily" if kind == "metrics" else "monthly"
    name = f"{symbol}-{kind}-{date}.zip"
    url = f"{BASE}/{cadence}/{kind}/{symbol}/{name}"
    path = ROOT / name
    if path.exists() and path.with_suffix(".sha256").exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() == path.with_suffix(".sha256").read_text():
            return path
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    for attempt in range(3):
        try:
            response = LOCAL.session.get(url, timeout=12)
            if response.status_code == 404:
                return None
            response.raise_for_status()
            check = LOCAL.session.get(url + ".CHECKSUM", timeout=12)
            check.raise_for_status()
            digest = hashlib.sha256(response.content).hexdigest()
            if check.text.split()[0] != digest:
                raise ValueError("checksum mismatch")
            path.write_bytes(response.content)
            path.with_suffix(".sha256").write_text(digest)
            return path
        except (requests.RequestException, ValueError, IndexError) as exc:
            if attempt == 2:
                print(name, exc, flush=True)
                return None
            time.sleep(2 ** attempt)


def read(path, coin, kind):
    with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as z:
        frame = pd.read_csv(z.open(z.namelist()[0]))
    if kind == "metrics":
        if not frame.symbol.eq(coin + "USDT").all():
            raise ValueError(path)
        frame.index = pd.to_datetime(frame.create_time, utc=True)
        values = frame[FIELDS].apply(pd.to_numeric, errors="coerce")
        return values.where(values > 0)
    frame.index = pd.to_datetime(frame.calc_time, unit="ms", utc=True)
    return frame[["last_funding_rate"]].apply(pd.to_numeric, errors="coerce")


def download(coin, kind):
    dates = pd.period_range(START, END, freq="D" if kind == "metrics" else "M")
    with ThreadPoolExecutor(8) as pool:
        paths = list(pool.map(partial(fetch, coin, kind), dates))
    missing = [str(d) for d, path in zip(dates, paths) if path is None]
    print(coin, kind, "missing", len(missing), "of", len(paths), missing[:6], flush=True)
    if not any(paths):
        raise RuntimeError("No verified files")
    df = pd.concat(read(path, coin, kind) for path in paths if path).sort_index()
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    if df.empty:
        raise ValueError("No valid derivatives observations")
    df = df.loc[~df.index.duplicated(keep="first")]
    print(coin, kind, len(df), df.index.min(), df.index.max(), flush=True)
    df.to_csv(ROOT / f"{coin}_{kind}.csv", index_label="time")


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    for kind in ("fundingRate", "metrics"):
        for coin in ML_COINS:
            download(coin, kind)
