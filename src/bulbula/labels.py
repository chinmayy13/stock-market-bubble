"""Rule-based identification of bubble peaks and the labels derived from them.

A week is a *bubble peak* when three things hold, all measured in units of the
series' own long-run volatility so that one rule covers the Dow, Nifty Realty
and Bitcoin alike:

1. it is the highest close of the surrounding window,
2. the log run-up from the lowest close of the preceding three years is at
   least ``RUNUP_SIGMAS`` annual standard deviations, and
3. the log drawdown over the following 18 months is at least ``CRASH_SIGMAS``
   annual standard deviations.

Labels are assigned from those peaks: the final 26 weeks before a peak are the
positive class, a grey zone either side is dropped, everything else is negative.
Labels look into the future by construction; features never do.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import config as cfg
from .data.store import annual_vol


@dataclass
class Peak:
    series: str
    peak_idx: int
    peak_date: str
    peak_price: float
    trough_date: str         # start of the run-up
    runup_pct: float         # simple return from run-up start to peak
    runup_weeks: int
    low_date: str            # crash low
    crash_pct: float         # simple return from peak to crash low (negative)
    crash_weeks: int
    runup_sigmas: float
    crash_sigmas: float

    def to_dict(self) -> dict:
        return asdict(self)


def find_peaks(weekly: pd.Series, sigma: float | None = None) -> list[Peak]:
    y = np.log(weekly.to_numpy())
    n = y.size
    sigma = sigma or annual_vol(weekly)
    peaks: list[Peak] = []
    t = cfg.PEAK_LEFT
    while t < n:
        lo, hi = max(0, t - cfg.PEAK_LEFT), min(n, t + cfg.PEAK_RIGHT + 1)
        if y[t] < y[lo:hi].max():
            t += 1
            continue
        s0 = max(0, t - cfg.RUNUP_LOOKBACK)
        k_tr = s0 + int(np.argmin(y[s0:t + 1]))
        runup = y[t] - y[k_tr]
        e1 = min(n, t + cfg.CRASH_HORIZON + 1)
        k_lo = t + int(np.argmin(y[t:e1]))
        crash = y[k_lo] - y[t]
        # the crash must be observable: a peak too close to the end of the data
        # only counts once the drawdown has already happened
        if runup >= cfg.RUNUP_SIGMAS * sigma and -crash >= cfg.CRASH_SIGMAS * sigma:
            peaks.append(Peak(
                series=str(weekly.name), peak_idx=t, peak_date=str(weekly.index[t].date()),
                peak_price=float(weekly.iloc[t]), trough_date=str(weekly.index[k_tr].date()),
                runup_pct=float(np.expm1(runup)), runup_weeks=int(t - k_tr),
                low_date=str(weekly.index[k_lo].date()), crash_pct=float(np.expm1(crash)),
                crash_weeks=int(k_lo - t), runup_sigmas=float(runup / sigma),
                crash_sigmas=float(-crash / sigma),
            ))
            t += cfg.PEAK_RIGHT          # the next peak cannot be inside this window
        else:
            t += 1
    return peaks


def label_array(n: int, peaks: list[Peak]) -> np.ndarray:
    """Per-week label: 1 bubble phase, 0 normal, -1 grey zone (excluded)."""
    lab = np.zeros(n, dtype=np.int8)
    for p in peaks:
        i = p.peak_idx
        lab[max(0, i - cfg.GREY_BEFORE):max(0, i - cfg.POSITIVE_ZONE)] = -1
        lab[i + 1:min(n, i + cfg.GREY_AFTER + 1)] = -1
    for p in peaks:
        i = p.peak_idx
        lab[max(0, i - cfg.POSITIVE_ZONE):i + 1] = 1
    return lab


def episode_array(n: int, peaks: list[Peak]) -> np.ndarray:
    """Index of the bubble episode each week belongs to (-1 if none)."""
    ep = np.full(n, -1, dtype=np.int32)
    for k, p in enumerate(peaks):
        i = p.peak_idx
        ep[max(0, i - cfg.GREY_BEFORE):min(n, i + cfg.GREY_AFTER + 1)] = k
    return ep


# A "normal" label is only certain once every peak the week might precede (up
# to GREY_BEFORE weeks ahead) has had its own crash horizon.
LABEL_HORIZON = cfg.GREY_BEFORE + cfg.CRASH_HORIZON


def resolved_array(n: int, peaks: list[Peak]) -> np.ndarray:
    """Whether each week's label is final given ``n`` weeks of data.

    * A week inside the zone of a peak whose whole crash horizon lies inside
      the data is final: nothing later can change that peak.
    * Any other week is final only ``LABEL_HORIZON`` weeks later, because a
      peak up to GREY_BEFORE weeks ahead of it could still be confirmed.
    """
    res = np.arange(n) < n - LABEL_HORIZON
    for p in peaks:
        if p.peak_idx + cfg.CRASH_HORIZON < n:
            res[max(0, p.peak_idx - cfg.GREY_BEFORE):min(n, p.peak_idx + cfg.GREY_AFTER + 1)] = True
    return res
