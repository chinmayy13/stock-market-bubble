"""Right-tailed unit-root tests for explosive behaviour (Phillips, Shi & Yu 2015).

A bubble makes log-prices mildly explosive, which shows up as a *positive*
Dickey-Fuller statistic.  The backward sup ADF statistic at time t takes the
supremum of ADF statistics over all estimation windows that end at t, which is
what gives the test power against bubbles that start mid-sample.

The ADF regression uses an intercept and no lagged differences
(``dy_s = a + b y_{s-1} + e_s``), so every statistic has a closed form in
cumulative sums and the whole recursion is vectorised.
"""
from __future__ import annotations

import numpy as np

MIN_WINDOW = 39     # weeks; the shortest ADF window
MAX_LOOKBACK = 208  # weeks; the longest ADF window

# 95% and 99% critical values of BSADF for the settings above, obtained from
# 4,000 simulated Gaussian random walks (see `critical_values`; verified in tests).
CV90 = 0.25
CV95 = 0.56
CV99 = 1.19


def bsadf(y: np.ndarray, min_window: int = MIN_WINDOW, max_lookback: int = MAX_LOOKBACK) -> np.ndarray:
    """Backward sup ADF statistic at every point of the log-price array ``y``.

    Entry t uses only ``y[:t + 1]``.  Entries without ``min_window`` observations
    of history are NaN.
    """
    y = np.asarray(y, dtype=float)
    y = y - y.mean()
    n = y.size
    x, d = y[:-1], np.diff(y)                 # regressor and regressand, s = 1..n-1
    c0 = lambda a: np.concatenate(([0.0], np.cumsum(a)))
    Cx, Cd, Cxx, Cxd, Cdd = c0(x), c0(d), c0(x * x), c0(x * d), c0(d * d)

    out = np.full(n, np.nan)
    for t in range(min_window, n):
        # regression rows a..t-1 (inclusive); row k pairs y[k] with y[k+1]-y[k]
        a = np.arange(max(0, t - max_lookback), t - min_window + 1)
        m = (t - a).astype(float)
        sx, sd = Cx[t] - Cx[a], Cd[t] - Cd[a]
        sxx, sxd, sdd = Cxx[t] - Cxx[a], Cxd[t] - Cxd[a], Cdd[t] - Cdd[a]
        den = m * sxx - sx * sx
        ok = den > 1e-12
        b = np.where(ok, (m * sxd - sx * sd) / np.where(ok, den, 1.0), 0.0)
        a0 = (sd - b * sx) / m
        sse = np.maximum(sdd - a0 * sd - b * sxd, 1e-18)
        se = np.sqrt(sse / (m - 2.0) * m / np.where(ok, den, 1.0))
        stat = np.where(ok, b / se, -np.inf)
        out[t] = stat.max()
    return out


def critical_values(n_sims: int = 4000, length: int = MAX_LOOKBACK + 1, seed: int = 7,
                    min_window: int = MIN_WINDOW, max_lookback: int = MAX_LOOKBACK) -> dict:
    """Monte-Carlo critical values of the BSADF statistic under a random walk."""
    rng = np.random.default_rng(seed)
    stats = np.empty(n_sims)
    for k in range(n_sims):
        walk = np.cumsum(rng.standard_normal(length))
        stats[k] = bsadf(walk, min_window, max_lookback)[-1]
    q90, q95, q99 = np.quantile(stats, [0.90, 0.95, 0.99])
    return {"cv90": float(q90), "cv95": float(q95), "cv99": float(q99)}
