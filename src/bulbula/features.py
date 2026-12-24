"""Build the modelling panel: one row per (series, snapshot week).

Each row holds the 21 point-in-time features behind the seven indicators, some
LPPLS context for the dashboard, and the label derived from future prices.
The LPPLS calibrations dominate the cost, so snapshots are computed in parallel.
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as cfg
from . import indicators, labels
from .data.store import annual_vol, load_weekly

PANEL_PATH = cfg.PROCESSED / "panel.csv.gz"
PEAKS_PATH = cfg.PROCESSED / "peaks.csv"
FITS_DIR = cfg.PROCESSED / "fits"
FIT_FIELDS = ["tc", "m", "w", "A", "B", "C1", "C2", "r2", "lp_gain"]

CONTEXT = ["conf_neg", "conf_short", "conf_long", "tc_q20", "tc_q50", "tc_q80",
           "qmask_pos", "qmask_neg", "smask", "n_windows"]


def snapshot_indices(n: int) -> np.ndarray:
    """Snapshot positions, counted back from the latest week so it is always included."""
    idx = np.arange(n - 1, cfg.MIN_HISTORY - 1, -cfg.EVAL_STEP)[::-1]
    return idx


def _seed(series_id: str, i: int) -> int:
    return (zlib.crc32(series_id.encode()) + 7919 * i + cfg.SEED) % (2 ** 32)


def _lppls_chunk(series_id: str, y: np.ndarray, idx: np.ndarray) -> tuple[list[dict], np.ndarray]:
    rows = []
    longest = max(cfg.WINDOWS)
    full = np.array(cfg.WINDOWS)
    params = np.full((len(idx), full.size, len(FIT_FIELDS)), np.nan, dtype=np.float32)
    for k, i in enumerate(idx):
        seg = y[max(0, i + 1 - longest):i + 1]          # history up to week i only
        feats, fits = indicators.lppls_snapshot(seg, np.random.default_rng(_seed(series_id, int(i))))
        feats["idx"] = int(i)
        rows.append(feats)
        pos = np.searchsorted(full, fits.windows)
        for j, name in enumerate(FIT_FIELDS):
            params[k, pos, j] = getattr(fits, name)
    return rows, params


def build_series(series_id: str, n_jobs: int = 4) -> tuple[pd.DataFrame, list[labels.Peak]]:
    weekly = load_weekly(series_id)
    y = np.log(weekly.to_numpy())
    n = y.size
    idx = snapshot_indices(n)

    chunks = np.array_split(idx, max(1, min(len(idx) // 20, n_jobs * 6)))
    parts = Parallel(n_jobs=n_jobs)(delayed(_lppls_chunk)(series_id, y, c) for c in chunks if len(c))
    lp = pd.DataFrame([r for rows, _ in parts for r in rows]).set_index("idx")
    FITS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FITS_DIR / f"{series_id}.npz", idx=lp.index.to_numpy(),
                        windows=np.array(cfg.WINDOWS), fields=np.array(FIT_FIELDS),
                        params=np.concatenate([prm for _, prm in parts]))

    pf = indicators.price_features(weekly).iloc[idx]
    df = pd.DataFrame({
        "series": series_id,
        "date": weekly.index[idx],
        "idx": idx,
        "price": weekly.to_numpy()[idx],
    })
    for col in pf.columns:
        df[col] = pf[col].to_numpy()
    for col in lp.columns:
        df[col] = lp.loc[idx, col].to_numpy()

    peaks = labels.find_peaks(weekly, annual_vol(weekly))
    lab = labels.label_array(n, peaks)
    epi = labels.episode_array(n, peaks)
    df["label"] = lab[idx]
    df["episode"] = [f"{series_id}:{peaks[k].peak_date}" if k >= 0 else "" for k in epi[idx]]
    # weeks whose label could still change as later prices arrive
    df["resolved"] = labels.resolved_array(n, peaks)[idx]
    df["weeks_to_peak"] = np.nan
    for p in peaks:
        m = (df["idx"] <= p.peak_idx) & (df["idx"] > p.peak_idx - cfg.GREY_BEFORE)
        df.loc[m, "weeks_to_peak"] = p.peak_idx - df.loc[m, "idx"]
    return df[["series", "date", "idx", "price", "sigma", *indicators.FEATURES, *CONTEXT,
               "label", "episode", "resolved", "weeks_to_peak"]], peaks


def build_panel(series_ids: list[str] | None = None, n_jobs: int = 4, verbose: bool = True) -> pd.DataFrame:
    series_ids = series_ids or sorted(set(cfg.PANEL_IDS) | set(cfg.MONITOR_IDS))
    frames, all_peaks = [], []
    for sid in series_ids:
        df, peaks = build_series(sid, n_jobs=n_jobs)
        frames.append(df)
        all_peaks += [p.to_dict() for p in peaks]
        if verbose:
            pos = int((df["label"] == 1).sum())
            print(f"  {sid:<13} {len(df):>5} snapshots  {len(peaks):>2} bubble peaks  {pos:>4} positive rows", flush=True)
    panel = pd.concat(frames, ignore_index=True)
    cfg.PROCESSED.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PANEL_PATH, index=False, float_format="%.6g")
    pd.DataFrame(all_peaks).to_csv(PEAKS_PATH, index=False)
    return panel


def load_panel() -> pd.DataFrame:
    return pd.read_csv(PANEL_PATH, parse_dates=["date"], keep_default_na=True,
                       dtype={"episode": "string"}).fillna({"episode": ""})


def load_peaks() -> pd.DataFrame:
    return pd.read_csv(PEAKS_PATH)


def load_fits(series_id: str) -> dict:
    """Every stored calibration for one series: params[snapshot, window, field]."""
    z = np.load(FITS_DIR / f"{series_id}.npz")
    return dict(idx=z["idx"], windows=z["windows"], fields=[str(f) for f in z["fields"]], params=z["params"])
