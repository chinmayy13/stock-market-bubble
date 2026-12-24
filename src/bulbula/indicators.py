"""The seven leading indicators of bubble formation.

Each indicator is a mechanism the literature ties to bubbles (see
``bulbula.literature``), measured with a handful of point-in-time features.
Every feature at week ``i`` is computed from prices up to and including week
``i`` only, and every level-type feature is scaled by the series' own trailing
volatility so the same numbers mean the same thing for the Dow in 1929, Nifty
Realty in 2008 and Bitcoin in 2017.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from . import config as cfg
from . import explosive, lppls

# --------------------------------------------------------------------------- #
# Indicator definitions (order = display order)
# --------------------------------------------------------------------------- #
INDICATORS = [
    dict(
        key="lppls", name="LPPLS confidence", short="Critical-point signature",
        family="superexp",
        question="Is price growth faster than exponential and heading for a finite-time singularity?",
        how="Share of 13 nested windows (1-4 years) whose LPPLS calibration passes the "
            "filters of Sornette et al. (2015), plus the shape of those fits.",
        headline="lppls_superexp",
        features=["lppls_conf", "lppls_superexp", "lppls_tc", "lppls_m", "lppls_damping"],
    ),
    dict(
        key="logperiodic", name="Log-periodic oscillations", short="Accelerating wobble",
        family="logperiodic",
        question="Do corrections arrive in a geometrically shrinking rhythm?",
        how="Variance the log-periodic term adds beyond a pure power law, the number "
            "of oscillations and whether the angular frequency sits in the 2-25 band.",
        headline="lp_gain",
        features=["lp_gain", "lp_osc", "lp_band"],
    ),
    dict(
        key="explosive", name="Explosive root", short="Departure from a random walk",
        family="explosive",
        question="Has the log-price stopped behaving like a random walk?",
        how="Backward sup ADF statistic (Phillips-Shi-Yu) and the share of the last "
            "26 weeks spent above its 95% critical value.",
        headline="bsadf",
        features=["bsadf", "explosive_26"],
    ),
    dict(
        key="runup", name="Run-up and acceleration", short="How far, how fast",
        family="runup",
        question="How large is the rally, and is it still speeding up?",
        how="One- and two-year log returns in volatility units, convexity of the "
            "two-year path and distance from the two-year high.",
        headline="runup_104",
        features=["runup_52", "runup_104", "accel", "dist_high"],
    ),
    dict(
        key="stretch", name="Trend stretch", short="Price versus its own anchor",
        family="valuation",
        question="How far has price run ahead of its long-run trend?",
        how="Log distance from the 40-week and 4-year averages in volatility units; "
            "a price-only stand-in for valuation ratios.",
        headline="stretch_208",
        features=["stretch_40", "stretch_208"],
    ),
    dict(
        key="volatility", name="Volatility regime", short="Calm before, or storm during",
        family="volatility",
        question="Is the rally unusually calm, or is volatility already rising?",
        how="13-week over 104-week volatility, and 52-week volatility against the "
            "long-run level.",
        headline="vol_ratio",
        features=["vol_ratio", "vol_level"],
    ),
    dict(
        key="herding", name="Herding persistence", short="Positive feedback",
        family="feedback",
        question="Are buyers chasing price, so that gains breed gains?",
        how="Four-week variance ratio, share of up weeks and straightness of the "
            "one-year trend.",
        headline="trend_r2",
        features=["vr4", "up_frac", "trend_r2"],
    ),
]

FEATURES = [f for ind in INDICATORS for f in ind["features"]]
FEATURE_GROUP = {f: ind["key"] for ind in INDICATORS for f in ind["features"]}

# Direction theory assigns to each feature: +1 means "higher is more bubble-like",
# 0 means the literature gives no settled direction (volatility can be eerily
# low before a crash or already rising; a critical time can be near or far).
# The model is only allowed to use a +1 feature in that direction.
SIGN = {
    "lppls_conf": 1, "lppls_superexp": 1, "lppls_tc": 0, "lppls_m": 0, "lppls_damping": 0,
    "lp_gain": 0, "lp_osc": 1, "lp_band": 1,
    "bsadf": 1, "explosive_26": 1,
    "runup_52": 1, "runup_104": 1, "accel": 1, "dist_high": 1,
    "stretch_40": 1, "stretch_208": 1,
    "vol_ratio": 0, "vol_level": 0,
    "vr4": 0, "up_frac": 1, "trend_r2": 1,
}
assert set(SIGN) == set(FEATURES)

FEATURE_LABELS = {
    "lppls_conf": "LPPLS confidence (qualified windows)",
    "lppls_superexp": "Super-exponential windows",
    "lppls_tc": "Critical time (median, window lengths)",
    "lppls_m": "Power-law exponent m (median)",
    "lppls_damping": "Damping (median)",
    "lp_gain": "Log-periodic variance gain",
    "lp_osc": "Oscillation count (median)",
    "lp_band": "Windows with frequency in band",
    "bsadf": "Backward sup ADF",
    "explosive_26": "Weeks above 95% critical value (26w)",
    "runup_52": "1-year run-up (sigma)",
    "runup_104": "2-year run-up (sigma)",
    "accel": "Convexity t-stat (2 years)",
    "dist_high": "Distance from 2-year high (sigma)",
    "stretch_40": "Stretch vs 40-week mean (sigma)",
    "stretch_208": "Stretch vs 4-year mean (sigma)",
    "vol_ratio": "Volatility 13w / 104w",
    "vol_level": "Volatility 52w / long-run",
    "vr4": "Variance ratio (4 weeks)",
    "up_frac": "Share of up weeks (52w)",
    "trend_r2": "Trend straightness R2 (52w)",
}


# --------------------------------------------------------------------------- #
# Price-only features, vectorised over the whole series
# --------------------------------------------------------------------------- #
def _quadratic_tstat(y: np.ndarray, n: int = 104) -> np.ndarray:
    """t-statistic of the curvature term in ``y ~ 1 + t + t^2`` over rolling windows."""
    out = np.full(y.size, np.nan)
    if y.size < n:
        return out
    t = np.linspace(-1.0, 1.0, n)
    X = np.column_stack([np.ones(n), t, t * t])
    XtX_inv = np.linalg.inv(X.T @ X)
    proj = XtX_inv @ X.T                         # (3, n)
    win = sliding_window_view(y, n)              # (m, n)
    beta = win @ proj.T                          # (m, 3)
    resid = win - beta @ X.T
    s2 = (resid ** 2).sum(1) / (n - 3)
    out[n - 1:] = beta[:, 2] / np.sqrt(np.maximum(s2 * XtX_inv[2, 2], 1e-18))
    return out


def price_features(weekly: pd.Series) -> pd.DataFrame:
    """All non-LPPLS features for every week of one series."""
    y = np.log(weekly)
    r = y.diff()
    # trailing long-run volatility: up to 10 years, never looking ahead
    sig = r.rolling(520, min_periods=104).std() * np.sqrt(52)
    out = pd.DataFrame(index=weekly.index)
    out["sigma"] = sig

    bs = explosive.bsadf(y.to_numpy())
    out["bsadf"] = bs
    out["explosive_26"] = pd.Series(bs > explosive.CV95, index=y.index).astype(float).rolling(26).mean()
    out.loc[np.isnan(bs), "explosive_26"] = np.nan

    out["runup_52"] = (y - y.shift(52)) / sig
    out["runup_104"] = (y - y.shift(104)) / (sig * np.sqrt(2))
    out["accel"] = _quadratic_tstat(y.to_numpy(), 104)
    out["dist_high"] = (y - y.rolling(104).max()) / sig

    out["stretch_40"] = (y - y.rolling(40).mean()) / sig
    out["stretch_208"] = (y - y.rolling(208, min_periods=156).mean()) / sig

    out["vol_ratio"] = r.rolling(13).std() / r.rolling(104).std()
    out["vol_level"] = r.rolling(52).std() * np.sqrt(52) / sig

    r4 = y - y.shift(4)
    out["vr4"] = r4.rolling(104).var() / (4 * r.rolling(104).var())
    out["up_frac"] = (r > 0).astype(float).rolling(52).mean()
    tt = pd.Series(np.arange(len(y), dtype=float), index=y.index)
    out["trend_r2"] = y.rolling(52).corr(tt) ** 2 * np.sign(y - y.shift(52))
    return out


# --------------------------------------------------------------------------- #
# LPPLS features at one snapshot
# --------------------------------------------------------------------------- #
def lppls_snapshot(y: np.ndarray, rng: np.random.Generator) -> tuple[dict, lppls.WindowFits]:
    """Calibrate all windows that fit in ``y`` and summarise them as features."""
    windows = [w for w in cfg.WINDOWS if w <= y.size]
    fits = lppls.fit_windows(y, windows=windows, rng=rng)
    wn = fits.windows
    q_pos, q_neg = fits.qualified(sign=+1), fits.qualified(sign=-1)
    flt = cfg.FILTER
    up = fits.B < 0
    superexp = up & (fits.m >= flt["m"][0]) & (fits.m <= flt["m"][1]) & (fits.r2 >= flt["min_r2"])
    band = (fits.w >= flt["omega"][0]) & (fits.w <= flt["omega"][1])

    short, long_ = wn <= 104, wn > 104
    tc_q = fits.tc_weeks[q_pos]
    full = np.array(cfg.WINDOWS)
    bits = lambda mask: int(sum(1 << int(np.where(full == w)[0][0]) for w in wn[mask]))

    feats = dict(
        lppls_conf=float(q_pos.mean()),
        lppls_superexp=float(superexp.mean()),
        lppls_tc=float(np.median(fits.tc[up])) if up.any() else cfg.TC_SEARCH[1],
        lppls_m=float(np.median(fits.m)),
        lppls_damping=float(np.median(np.minimum(fits.damping, 5.0))),
        lp_gain=float(np.median(fits.lp_gain)),
        lp_osc=float(np.median(np.minimum(fits.oscillations, 10.0))),
        lp_band=float(band.mean()),
        # context (not model inputs)
        conf_neg=float(q_neg.mean()),
        conf_short=float(q_pos[short].mean()) if short.any() else 0.0,
        conf_long=float(q_pos[long_].mean()) if long_.any() else 0.0,
        tc_q50=float(np.median(tc_q)) if tc_q.size else np.nan,
        tc_q20=float(np.quantile(tc_q, 0.2)) if tc_q.size else np.nan,
        tc_q80=float(np.quantile(tc_q, 0.8)) if tc_q.size else np.nan,
        qmask_pos=bits(q_pos), qmask_neg=bits(q_neg), smask=bits(superexp),
        n_windows=int(wn.size),
    )
    return feats, fits
