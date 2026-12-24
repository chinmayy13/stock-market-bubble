"""Illustrative price paths for bubbles that predate or lack open data.

A path is a shape-preserving interpolation in log space between published
quotes ("anchors").  It adds no noise and invents no turning points beyond the
anchors.  These series are used for the atlas and for illustrative LPPLS fits
only; they never enter model training or any reported accuracy figure.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from ..config import CATALOGUE


def catalogue() -> dict:
    return json.loads((CATALOGUE / "bubbles.json").read_text())


def path_from_anchors(anchors: list, freq: str = "W-FRI") -> tuple[pd.Series, pd.Series]:
    """Return (weekly interpolated series, anchor series)."""
    dates = pd.to_datetime([a[0] for a in anchors])
    vals = np.array([float(a[1]) for a in anchors])
    anchor = pd.Series(vals, index=dates)
    x = (dates - dates[0]).days.to_numpy(dtype=float)
    f = PchipInterpolator(x, np.log(vals))
    grid = pd.date_range(dates[0], dates[-1], freq=freq)
    if len(grid) == 0 or grid[0] > dates[0]:
        grid = grid.insert(0, dates[0])
    gx = (grid - dates[0]).days.to_numpy(dtype=float)
    return pd.Series(np.exp(f(gx)), index=grid), anchor


def load_reconstructed() -> dict[str, dict]:
    out = {}
    for item in catalogue()["reconstructed"]:
        weekly, anchor = path_from_anchors(item["anchors"])
        out[item["id"]] = dict(meta=item, weekly=weekly, anchors=anchor)
    return out
