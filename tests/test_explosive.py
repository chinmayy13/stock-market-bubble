import numpy as np

from bulbula import explosive


def test_bsadf_is_point_in_time():
    rng = np.random.default_rng(0)
    y = np.cumsum(0.02 * rng.standard_normal(400))
    full = explosive.bsadf(y)
    part = explosive.bsadf(y[:300])
    np.testing.assert_allclose(full[:300], part, rtol=1e-8, atol=1e-8, equal_nan=True)
    assert np.isnan(full[:explosive.MIN_WINDOW]).all()


def test_bsadf_matches_a_direct_regression():
    rng = np.random.default_rng(1)
    y = np.cumsum(0.02 * rng.standard_normal(120))
    t = 119
    best = -np.inf
    for a in range(max(0, t - explosive.MAX_LOOKBACK), t - explosive.MIN_WINDOW + 1):
        x, d = y[a:t], np.diff(y[a:t + 1])
        X = np.column_stack([np.ones(x.size), x])
        beta, *_ = np.linalg.lstsq(X, d, rcond=None)
        resid = d - X @ beta
        s2 = resid @ resid / (x.size - 2)
        se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
        best = max(best, beta[1] / se)
    assert abs(explosive.bsadf(y)[t] - best) < 1e-6


def test_published_critical_values_match_simulation():
    cv = explosive.critical_values(n_sims=1500, seed=3)
    assert abs(cv["cv95"] - explosive.CV95) < 0.15
    assert abs(cv["cv99"] - explosive.CV99) < 0.30
    assert cv["cv90"] < cv["cv95"] < cv["cv99"]


def test_explosive_path_is_flagged_and_random_walk_mostly_is_not():
    rng = np.random.default_rng(2)
    rw = np.cumsum(0.02 * rng.standard_normal(300))
    y = rw.copy()
    for t in range(220, 300):                              # mildly explosive last 80 weeks
        y[t] = 1.03 * y[t - 1] + 0.02 * rng.standard_normal() + 0.01
    assert explosive.bsadf(y)[-1] > explosive.CV99
    hits = np.nanmean(explosive.bsadf(rw) > explosive.CV95)
    assert hits < 0.25
