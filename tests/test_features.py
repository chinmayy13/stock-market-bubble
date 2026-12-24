"""Features must never use information from after the snapshot date."""
import numpy as np
import pandas as pd

from bulbula import config as cfg
from bulbula import features, indicators


def _weekly(n=420, seed=0) -> pd.Series:
    rng = np.random.default_rng(seed)
    y = 5 + np.cumsum(0.001 + 0.02 * rng.standard_normal(n))
    return pd.Series(np.exp(y), index=pd.date_range("2000-01-07", periods=n, freq="W-FRI"), name="toy")


def test_price_features_are_point_in_time():
    w = _weekly()
    full = indicators.price_features(w)
    for cut in (300, 361, 419):
        part = indicators.price_features(w.iloc[:cut + 1])
        np.testing.assert_allclose(part.iloc[-1].to_numpy(dtype=float), full.iloc[cut].to_numpy(dtype=float),
                                   rtol=1e-7, atol=1e-7, equal_nan=True)


def test_future_shock_does_not_change_past_features():
    w = _weekly()
    shocked = w.copy()
    shocked.iloc[350:] *= 3.0
    a = indicators.price_features(w).iloc[:350]
    b = indicators.price_features(shocked).iloc[:350]
    pd.testing.assert_frame_equal(a, b)


def test_every_model_feature_is_produced():
    w = _weekly()
    pf = indicators.price_features(w)
    y = np.log(w.to_numpy())
    feats, fits = indicators.lppls_snapshot(y[-208:], np.random.default_rng(0))
    have = set(pf.columns) | set(feats)
    assert set(indicators.FEATURES) <= have
    assert len(indicators.FEATURES) == 21 and len(indicators.INDICATORS) == 7
    assert fits.windows.tolist() == cfg.WINDOWS
    assert 0.0 <= feats["lppls_conf"] <= 1.0


def test_snapshot_uses_only_the_windows_that_fit():
    y = np.log(_weekly(160).to_numpy())
    feats, fits = indicators.lppls_snapshot(y, np.random.default_rng(0))
    assert fits.windows.max() <= 160
    assert feats["n_windows"] == len([w for w in cfg.WINDOWS if w <= 160])


def test_snapshot_grid_always_includes_the_latest_week():
    idx = features.snapshot_indices(401)
    assert idx[-1] == 400 and idx[0] >= cfg.MIN_HISTORY
    assert set(np.diff(idx)) == {cfg.EVAL_STEP}


def test_lppls_seed_is_stable():
    assert features._seed("nifty50", 500) == features._seed("nifty50", 500)
    assert features._seed("nifty50", 500) != features._seed("nifty50", 502)
