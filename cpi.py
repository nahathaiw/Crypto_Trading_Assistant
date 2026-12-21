"""US CPI (inflation) announcements: actual numbers against what economists expected. No LLM and no key needed.

python cpi.py          show the latest report, check the table against the official BLS values, and what BTC and ETH did next

data/cpi_releases.csv is filled in by hand, because the forecasts are not in any free official source.
After each release: add its numbers, and a new line with the next release date.
"""
from datetime import datetime, timezone

import pandas as pd
import requests

from config import CPI_FILE

BLS = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
SERIES = {"cpi_mom": "CUSR0000SA0", "core_mom": "CUSR0000SA0L1E"}      # seasonally adjusted: all items, and without food and energy


def load():
    df = pd.read_csv(CPI_FILE)
    df["released_utc"] = pd.to_datetime(df["released_utc"], utc=True)
    return df.sort_values("released_utc")


def surprise(r):
    """Total difference from the forecast, headline plus core, in percentage points."""
    d = round(r["cpi_mom"] - r["forecast_cpi_mom"] + r["core_mom"] - r["forecast_core_mom"], 2)
    return "hotter than expected" if d > 0 else "cooler than expected" if d < 0 else "as expected"


def latest(now=None, table=None):
    """The newest report already public at that time, as the JSON block for the LLM. Never looks ahead."""
    now, df = pd.Timestamp(now or datetime.now(timezone.utc)), load() if table is None else table
    out, coming = df[(df["released_utc"] <= now) & df["cpi_mom"].notna()], df[df["released_utc"] > now]
    if out.empty:
        return None
    r = out.iloc[-1]
    num = lambda k: None if pd.isna(r[k]) else float(r[k])
    return {"month": r["month"], "days_since_release": round((now - r["released_utc"]).total_seconds() / 86400, 1), "result": surprise(r),
            "cpi_change_1m_pct": num("cpi_mom"), "expected_cpi_change_1m_pct": num("forecast_cpi_mom"),
            "core_change_1m_pct": num("core_mom"), "expected_core_change_1m_pct": num("forecast_core_mom"),
            "cpi_change_12m_pct": num("cpi_yoy"), "core_change_12m_pct": num("core_yoy"),
            "days_to_next_release": None if coming.empty else round((coming["released_utc"].iloc[0] - now).total_seconds() / 86400, 1)}


def describe(block):
    if not block:
        return "no CPI report in the table"
    return (f"{block['result']} for {block['month']}, {block['days_since_release']:g} days ago (CPI {block['cpi_change_1m_pct']:+g}% against "
            f"{block['expected_cpi_change_1m_pct']:+g}% expected, core {block['core_change_1m_pct']:+g}% against {block['expected_core_change_1m_pct']:+g}%)")


def check_official(df):
    """Compare the table with the BLS values. BLS can revise a month later, so a small difference is possible."""
    year = int(df["month"].max()[:4])
    data = requests.post(BLS, json={"seriesid": list(SERIES.values()), "startyear": str(year - 1), "endyear": str(year)}, timeout=20).json()
    for col, sid in SERIES.items():
        rows = next(s["data"] for s in data["Results"]["series"] if s["seriesID"] == sid)
        v = {f"{x['year']}-{x['period'][1:]}": float(x["value"]) for x in rows if x["value"] != "-"}
        for _, r in df[df[col].notna()].iterrows():
            prev = str(pd.Period(r["month"], "M") - 1)
            official = round((v[r["month"]] / v[prev] - 1) * 100, 1)
            print(f"  {r['month']} {col:8} table {r[col]:+.1f}%  BLS {official:+.1f}%  {'ok' if official == r[col] else 'DIFFERENT'}")


def reactions(df):
    from trading.ml.features import load_history
    for coin, h in load_history().items():
        for _, r in df[df["cpi_mom"].notna()].iterrows():
            t = r["released_utc"].floor("h")      # the hourly candle that contains the release; its open is before it
            p = h["open"]
            if t + pd.Timedelta(hours=72) in p.index:
                print(f"  {coin} {t:%Y-%m-%d} {surprise(r):21} 24h {p[t + pd.Timedelta(hours=24)] / p[t] - 1:+.1%}   72h {p[t + pd.Timedelta(hours=72)] / p[t] - 1:+.1%}")


if __name__ == "__main__":
    table = load()
    print("Now:", describe(latest()))
    print("Table against the official values:")
    check_official(table)
    print("Price change after each release:")
    reactions(table)
