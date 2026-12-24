"""Load raw series and derive the weekly panel every model in the project uses."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from ..config import RAW, SERIES, SPLICES


@lru_cache(maxsize=None)
def load_raw(series_id: str) -> pd.DataFrame:
    path = RAW / f"{series_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `bulbula fetch` first")
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    df = df[~df.index.duplicated()]
    return _repair_splices(series_id, df)


def _repair_splices(series_id: str, df: pd.DataFrame) -> pd.DataFrame:
    """Rescale history before each known level break (see ``config.SPLICES``)."""
    price_cols = [c for c in ("open", "high", "low", "close") if c in df.columns]
    for date, factor in SPLICES.get(series_id, []):
        k = df.index.searchsorted(pd.Timestamp(date))
        if k == 0 or k >= len(df):
            continue
        if factor is None:
            factor = df["close"].iloc[k] / df["close"].iloc[k - 1]
        df.iloc[:k, [df.columns.get_loc(c) for c in price_cols]] *= factor
    return df


@lru_cache(maxsize=None)
def load_weekly(series_id: str) -> pd.Series:
    """Friday-anchored weekly closes (last observation of each week)."""
    close = load_raw(series_id)["close"].dropna()
    weekly = close.resample("W-FRI").last().dropna()
    weekly.name = series_id
    return weekly


def load_daily(series_id: str) -> pd.Series:
    return load_raw(series_id)["close"].dropna()


def annual_vol(weekly: pd.Series) -> float:
    """Long-run annualised volatility of weekly log returns (robust to outliers)."""
    r = np.log(weekly).diff().dropna().to_numpy()
    lo, hi = np.quantile(r, [0.005, 0.995])
    return float(np.std(np.clip(r, lo, hi)) * np.sqrt(52))


def describe() -> pd.DataFrame:
    rows = []
    for sid, s in SERIES.items():
        try:
            w = load_weekly(sid)
        except FileNotFoundError:
            continue
        rows.append(dict(id=sid, name=s.name, region=s.region, asset=s.asset,
                         start=w.index[0].date(), end=w.index[-1].date(),
                         weeks=len(w), panel=s.panel))
    return pd.DataFrame(rows)
