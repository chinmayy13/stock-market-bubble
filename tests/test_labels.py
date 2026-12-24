import numpy as np
import pandas as pd

from bulbula import config as cfg
from bulbula import labels


def _series(y: np.ndarray, name: str = "toy") -> pd.Series:
    idx = pd.date_range("1990-01-05", periods=y.size, freq="W-FRI")
    return pd.Series(np.exp(y), index=idx, name=name)


def _bubble_path(n=700, peak=400, sigma=0.20, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = np.cumsum(sigma / np.sqrt(52) * rng.standard_normal(n) * 0.5)
    ramp = np.zeros(n)
    ramp[peak - 100:peak + 1] = np.linspace(0, 1.2, 101)          # +1.2 log in two years
    ramp[peak + 1:peak + 41] = np.linspace(1.2, 0.3, 40)          # then -0.9 log in 40 weeks
    ramp[peak + 41:] = 0.3
    return y + ramp


def test_finds_the_planted_bubble_and_only_that():
    w = _series(_bubble_path())
    peaks = labels.find_peaks(w, sigma=0.20)
    assert len(peaks) == 1
    assert abs(peaks[0].peak_idx - 400) <= 3
    assert peaks[0].runup_sigmas >= cfg.RUNUP_SIGMAS
    assert peaks[0].crash_sigmas >= cfg.CRASH_SIGMAS
    assert peaks[0].crash_pct < 0 < peaks[0].runup_pct


def test_no_bubble_in_a_steady_trend():
    n = 700
    w = _series(0.0015 * np.arange(n) + 0.01 * np.sin(np.arange(n) / 9))
    assert labels.find_peaks(w, sigma=0.20) == []


def test_label_zones():
    w = _series(_bubble_path())
    peaks = labels.find_peaks(w, sigma=0.20)
    p = peaks[0].peak_idx
    lab = labels.label_array(len(w), peaks)
    # positive: the peak week and the 26 weeks before it
    assert (lab[p - cfg.POSITIVE_ZONE:p + 1] == 1).all()
    assert (lab == 1).sum() == cfg.POSITIVE_ZONE + 1
    # grey zones either side are excluded from training and scoring
    assert (lab[p - cfg.GREY_BEFORE:p - cfg.POSITIVE_ZONE] == -1).all()
    assert (lab[p + 1:p + cfg.GREY_AFTER + 1] == -1).all()
    assert lab[p - cfg.GREY_BEFORE - 1] == 0 and lab[p + cfg.GREY_AFTER + 1] == 0
    ep = labels.episode_array(len(w), peaks)
    assert (ep[lab != 0] == 0).all() and (ep[lab == 0] == -1).all()


def test_a_normal_week_is_only_settled_after_the_full_label_horizon():
    # with no peaks, a week could still turn out to precede one for 52 + 78 weeks
    n = 500
    res = labels.resolved_array(n, [])
    assert labels.LABEL_HORIZON == cfg.GREY_BEFORE + cfg.CRASH_HORIZON == 130
    assert res[:n - 130].all() and not res[n - 130:].any()


def test_weeks_around_a_finished_bubble_are_settled_at_once():
    # the peak's whole crash horizon is inside the data, so nothing later can change it
    n = 500
    def peak(i):
        return labels.Peak("x", i, "2000-01-07", 1.0, "1999-01-01", 1.0, 52, "2000-06-02", -0.4, 20, 3.0, 2.0)
    done = n - cfg.CRASH_HORIZON - 1                      # last index with a full horizon
    res = labels.resolved_array(n, [peak(done)])
    assert res[done - cfg.GREY_BEFORE:done + cfg.GREY_AFTER + 1].all()
    assert not res[done + cfg.GREY_AFTER + 1:].any()
    # one week later the horizon is incomplete, so the same zone is not settled yet
    res = labels.resolved_array(n, [peak(done + 1)])
    assert not res[n - 130:].any()


def test_a_run_up_without_a_crash_is_not_a_bubble():
    n = 700
    y = np.zeros(n)
    y[300:401] = np.linspace(0, 1.2, 101)
    y[401:] = 1.2                                            # plateau: no crash
    assert labels.find_peaks(_series(y), sigma=0.20) == []
