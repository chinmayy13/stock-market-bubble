"""Downloaders for every raw series.

All sources are public files on GitHub or the Hugging Face Hub.  Each fetcher
returns a tidy daily (or monthly) frame indexed by date with a ``close`` column;
:func:`fetch_all` writes one CSV per series into ``data/raw``.
"""
from __future__ import annotations

import gzip
import io
import json
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from ..config import RAW, SERIES, Series

HF_TREE = "https://huggingface.co/api/datasets/average-developer/stocks-{sym}-1D-candles/tree/main"
HF_FILE = "https://huggingface.co/datasets/average-developer/stocks-{sym}-1D-candles/resolve/main/{name}"
UA = {"User-Agent": "bulbula-research/1.0"}


def _get(url: str, retries: int = 4) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError) as exc:  # pragma: no cover - network
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}") from last


def _decode_candles(blob: bytes) -> pd.DataFrame:
    """Decode one delta-encoded, newest-first yearly candle file.

    Layout: six arrays (time ms, open, high, low, close, volume).  The first
    element of each is absolute, the rest are backward deltas; prices are in
    paise (x100).
    """
    arrays = json.loads(gzip.decompress(blob))
    t, o, h, l, c, v = (np.asarray(a, dtype=np.float64) for a in arrays)

    def undo(a: np.ndarray) -> np.ndarray:
        out = a.copy()
        out[1:] = -out[1:]
        return np.cumsum(out)

    ts = undo(t)
    frame = pd.DataFrame({
        # timestamps are midnight IST expressed in UTC; shift to the IST date
        "date": (pd.to_datetime(ts, unit="ms") + pd.Timedelta(hours=5, minutes=30)).normalize(),
        "open": undo(o) / 100.0,
        "high": undo(h) / 100.0,
        "low": undo(l) / 100.0,
        "close": undo(c) / 100.0,
        "volume": undo(v),
    })
    return frame


def fetch_hf_candles(symbol: str) -> pd.DataFrame:
    tree = json.loads(_get(HF_TREE.format(sym=symbol)))
    names = sorted(f["path"] for f in tree if f["path"].endswith(".json.gzip"))
    parts = [_decode_candles(_get(HF_FILE.format(sym=symbol, name=n))) for n in names]
    df = pd.concat(parts).drop_duplicates("date").sort_values("date")
    df = df[df["close"] > 0]
    return df.set_index("date")


def fetch_github_csv(series: Series) -> pd.DataFrame:
    raw = _get(series.locator)
    sid = series.id
    if sid in ("djia", "sp500"):
        df = pd.read_csv(io.BytesIO(raw))
        df = df.rename(columns={df.columns[0]: "date", "Close": "close"})
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date")[["close"]]
    if sid == "spcomp":
        df = pd.read_csv(io.BytesIO(raw), parse_dates=["Date"])
        df = df.rename(columns={"Date": "date", "SP500": "close", "PE10": "cape",
                                "Real Price": "real_price"})
        return df.set_index("date")[["close", "real_price", "cape"]]
    if sid == "wti":
        df = pd.read_csv(io.BytesIO(raw), parse_dates=["Date"])
        df = df.rename(columns={"Date": "date", "Price": "close"})
        df = df[df["close"] > 1.0]     # drop the negative/near-zero prints of April 2020
        return df.set_index("date")[["close"]]
    if sid == "btc":
        df = pd.read_csv(io.BytesIO(raw), usecols=["time", "PriceUSD"], parse_dates=["time"])
        df = df.rename(columns={"time": "date", "PriceUSD": "close"}).dropna()
        df = df[df["close"] > 0]
        return df.set_index("date")[["close"]]
    if sid == "gold":
        df = pd.read_csv(io.BytesIO(raw))
        df["date"] = pd.to_datetime(df["Date"] + "-01")
        return df.rename(columns={"Price": "close"}).set_index("date")[["close"]]
    raise KeyError(sid)


def fetch(series_id: str) -> pd.DataFrame:
    series = SERIES[series_id]
    if series.source == "hf_candles":
        return fetch_hf_candles(series.locator)
    return fetch_github_csv(series)


def fetch_all(only: list[str] | None = None, force: bool = False, verbose: bool = True) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for sid in only or SERIES:
        path = RAW / f"{sid}.csv"
        if path.exists() and not force:
            continue
        df = fetch(sid)
        df.to_csv(path, float_format="%.6g")
        if verbose:
            print(f"  {sid:<14} {len(df):>6} rows  {df.index[0].date()} -> {df.index[-1].date()}")
