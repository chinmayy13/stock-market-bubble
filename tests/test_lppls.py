"""The LPPLS engine must recover known parameters and stay silent on noise."""
import numpy as np
import pytest

from bulbula import config as cfg
from bulbula import lppls


def test_linear_parameters_are_exact_for_known_nonlinear_ones():
    # damping = m|B| / (w C) = 1.33, so this path passes every qualification filter
    y = lppls.simulate(208, tc=0.06, m=0.45, w=9.0, A=5.0, B=-0.8, C=0.03, phi=1.0)
    rec = lppls.fit_single(y, rng=np.random.default_rng(1))
    assert rec["r2"] > 0.9999
    assert rec["tc"] == pytest.approx(0.06, abs=0.005)
    assert rec["m"] == pytest.approx(0.45, abs=0.02)
    assert rec["w"] == pytest.approx(9.0, abs=0.1)
    assert rec["B"] < 0
    assert rec["qualified"] == 1


def test_recovers_critical_time_under_noise():
    rng = np.random.default_rng(3)
    y = lppls.simulate(208, tc=0.05, m=0.45, w=8.5, noise=0.012, rng=rng)
    rec = lppls.fit_single(y, rng=np.random.default_rng(2))
    assert rec["r2"] > 0.95
    assert abs(rec["tc_weeks"] - 0.05 * 208) < 6          # within six weeks of the true crash date
    assert rec["w"] == pytest.approx(8.5, abs=1.0)


def test_nested_windows_share_one_critical_date():
    true_weeks = 4.0                                      # crash four weeks after the last observation
    y = lppls.simulate(260, tc=true_weeks / 260, m=0.5, w=8.0, C=0.03)
    fits = lppls.fit_windows(y, windows=cfg.WINDOWS, rng=np.random.default_rng(5))
    assert fits.windows.tolist() == cfg.WINDOWS
    assert np.median(np.abs(fits.tc_weeks - true_weeks)) < 1.0
    assert fits.confidence() >= 0.8


def test_a_distant_critical_time_fails_the_short_windows():
    # tc must fall within 10% of the window length, so a crash 10 weeks out
    # cannot qualify on a one-year window but does on a four-year one
    y = lppls.simulate(260, tc=10.4 / 260, m=0.5, w=8.0, C=0.03)
    fits = lppls.fit_windows(y, windows=[52, 208], rng=np.random.default_rng(5))
    assert fits.qualified().tolist() == [False, True]


def test_random_walks_do_not_qualify():
    rng = np.random.default_rng(11)
    conf = []
    for _ in range(12):
        y = 5 + np.cumsum(0.02 * rng.standard_normal(260))
        conf.append(lppls.fit_windows(y, rng=rng).confidence())
    assert np.mean(conf) < 0.05


def test_a_crash_shaped_path_is_a_negative_bubble():
    y = -lppls.simulate(208, tc=0.05, m=0.5, w=8.0) + 10
    fits = lppls.fit_windows(y, windows=[104, 156, 208], rng=np.random.default_rng(4))
    assert fits.confidence(sign=-1) > 0.5
    assert fits.confidence(sign=+1) == 0.0


def test_fit_is_deterministic_for_a_seed():
    y = lppls.simulate(156, noise=0.01, rng=np.random.default_rng(0))
    a = lppls.fit_windows(y, windows=[104, 156], rng=np.random.default_rng(9))
    b = lppls.fit_windows(y, windows=[104, 156], rng=np.random.default_rng(9))
    np.testing.assert_array_equal(a.tc, b.tc)
    np.testing.assert_array_equal(a.r2, b.r2)


def test_curve_reproduces_the_fit_and_stops_before_the_singularity():
    y = lppls.simulate(156, tc=0.05, m=0.5, w=8.0)
    rec = lppls.fit_single(y, rng=np.random.default_rng(1))
    fitted = lppls.curve(rec, 156, ahead=20)
    assert fitted.size == 176
    assert np.nanmax(np.abs(fitted[:156] - y)) < 1e-3
    assert np.isnan(fitted[-1])                           # 20 weeks ahead is past tc (about 8 weeks)
    assert np.isfinite(fitted[156 + 5])


def test_filters_reject_out_of_range_shapes():
    f = lppls.WindowFits(
        windows=np.array([104] * 4), tc=np.array([0.05, 0.05, 0.3, 0.05]), m=np.array([0.5, 1.6, 0.5, 0.5]),
        w=np.array([8.0, 8.0, 8.0, 40.0]), A=np.zeros(4), B=-np.ones(4), C1=np.full(4, 0.02), C2=np.zeros(4),
        r2=np.full(4, 0.97), rmse=np.zeros(4), oscillations=np.full(4, 3.5), damping=np.full(4, 2.0),
        lp_gain=np.zeros(4))
    assert f.qualified().tolist() == [True, False, False, False]
