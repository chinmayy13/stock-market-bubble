"""Score any weekly price series with the trained model.

This is the end-to-end path a production monitor would run each week: compute
the seven indicators from prices up to today, calibrate LPPLS on the nested
windows, and ask the final model for a bubble score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg
from . import indicators, lppls
from .model import THRESHOLD, load_model

STATES = [(0.75, "Critical"), (0.50, "Froth"), (0.25, "Watch"), (0.0, "Calm")]


def state_of(score: float) -> str:
    for lo, name in STATES:
        if score >= lo:
            return name
    return "Calm"


def score_series(weekly: pd.Series, bundle: dict | None = None, seed: int = cfg.SEED) -> dict:
    """Return the bubble score and indicator readings at the last observation."""
    weekly = weekly.dropna()
    if len(weekly) <= cfg.MIN_HISTORY:
        raise ValueError(f"need more than {cfg.MIN_HISTORY} weekly closes, got {len(weekly)}")
    bundle = bundle or load_model()
    y = np.log(weekly.to_numpy(dtype=float))
    pf = indicators.price_features(weekly).iloc[-1]
    feats, fits = indicators.lppls_snapshot(y[-max(cfg.WINDOWS):], np.random.default_rng(seed))
    row = {f: float(feats[f]) if f in feats else float(pf[f]) for f in bundle["features"]}
    X = np.array([[row[f] for f in bundle["features"]]])
    model = bundle["model"]
    score = float(model.predict_proba(X)[0, 1])
    votes = dict(zip(model.keys_, (float(v) for v in model.votes(X)[0])))
    weights = dict(zip(model.keys_, (float(w) for w in model.weights_)))
    q = fits.qualified(sign=+1)
    tc = fits.tc_weeks[q]
    return dict(
        date=str(pd.Timestamp(weekly.index[-1]).date()), price=float(weekly.iloc[-1]),
        score=score, state=state_of(score), alarm=bool(score >= THRESHOLD),
        votes=votes, weights=weights, features=row,
        lppls=dict(confidence=float(q.mean()), confidence_negative=float(fits.qualified(sign=-1).mean()),
                   qualified_windows=int(q.sum()), windows=int(q.size),
                   tc_weeks=dict(q20=float(np.quantile(tc, 0.2)), q50=float(np.median(tc)),
                                 q80=float(np.quantile(tc, 0.8))) if tc.size else None,
                   fits=fits.to_records()),
    )


def fit_report(weekly: pd.Series, end: str | None = None, weeks: int | None = None,
               seed: int = cfg.SEED) -> dict:
    """LPPLS calibration of the nested windows ending at ``end``."""
    weekly = weekly.dropna()
    if end:
        weekly = weekly.loc[:pd.Timestamp(end)]
    y = np.log(weekly.to_numpy(dtype=float))
    windows = [w for w in cfg.WINDOWS if w <= len(y)] if weeks is None else [int(weeks)]
    fits = lppls.fit_windows(y, windows=windows, rng=np.random.default_rng(seed))
    q = fits.qualified(sign=+1)
    return dict(end=str(pd.Timestamp(weekly.index[-1]).date()), price=float(weekly.iloc[-1]),
                confidence=float(q.mean()), confidence_negative=float(fits.qualified(sign=-1).mean()),
                fits=fits.to_records())
