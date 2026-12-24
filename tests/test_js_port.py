"""The browser's LPPLS code (web/js/lppls.js) must agree with the Python engine."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from bulbula import config as cfg
from bulbula import lppls

NODE = shutil.which("node")
JS = cfg.ROOT / "web" / "js" / "lppls.js"
pytestmark = pytest.mark.skipif(NODE is None or not JS.exists(), reason="node is not installed")

RUNNER = """
global.self = global;
require(process.argv[1]);
const job = JSON.parse(require('fs').readFileSync(0, 'utf8')), L = self.LPPLS, out = {};
if (job.linear) out.linear = job.linear.map(([tc, m, w]) => L.fitLinear(job.y, job.L, tc, m, w));
if (job.fit) out.fit = L.fitWindow(job.y, job.L, job.fit);
if (job.curve) out.curve = L.curve(job.curve.rec, job.curve.n, job.curve.ahead);
out.filter = L.FILTER; out.search = L.SEARCH;
console.log(JSON.stringify(out));
"""


def run_js(job: dict) -> dict:
    res = subprocess.run([NODE, "-e", RUNNER, str(JS)], input=json.dumps(job),
                         capture_output=True, text=True, timeout=120, check=True)
    return json.loads(res.stdout)


def test_filters_and_search_ranges_are_the_same():
    out = run_js({})
    f = cfg.FILTER
    assert out["filter"] == dict(m=list(f["m"]), omega=list(f["omega"]), tc=list(f["tc"]),
                                 minOsc=f["min_oscillations"], minDamping=f["min_damping"], minR2=f["min_r2"])
    assert out["search"] == dict(tc=list(cfg.TC_SEARCH), m=list(cfg.M_SEARCH), w=list(cfg.W_SEARCH))


def test_linear_step_and_diagnostics_match_python():
    # a noisy bubble: calibrate in Python, then hand the same (tc, m, w) to the browser code
    y = lppls.simulate(156, tc=0.06, m=0.5, w=8.0, C=0.04, noise=0.01, rng=np.random.default_rng(5))
    py = lppls.fit_single(y, rng=np.random.default_rng(1))
    js = run_js(dict(y=y.tolist(), L=len(y), linear=[[py["tc"], py["m"], py["w"]]]))["linear"][0]
    for k in ("A", "B", "C1", "C2", "r2", "rmse", "oscillations", "damping", "lp_gain", "tc_weeks"):
        assert js[k] == pytest.approx(py[k], rel=1e-6, abs=1e-8), k
    assert js["qualified"] == py["qualified"]


def test_linear_step_matches_least_squares_for_arbitrary_parameters():
    rng = np.random.default_rng(11)
    y = np.cumsum(0.02 * rng.standard_normal(130)) + 5.0          # a random walk, not a bubble
    L = 104
    trials = [[0.03, 0.4, 7.0], [0.15, 1.3, 20.0], [-0.03, 0.8, 3.0], [0.01, 0.05, 45.0]]
    js = run_js(dict(y=y.tolist(), L=L, linear=trials))["linear"]
    yw = y[-L:]
    tau = (np.arange(L) - (L - 1)) / L
    for (tc, m, w), rec in zip(trials, js):
        f, g, h = lppls.basis(np.abs(tc - tau) + lppls.EPS, m, w)
        X = np.column_stack([np.ones(L), f, g, h])
        beta, *_ = np.linalg.lstsq(X, yw, rcond=None)
        sse = float(((yw - X @ beta) ** 2).sum())
        r2 = 1 - sse / float(((yw - yw.mean()) ** 2).sum())
        assert rec["r2"] == pytest.approx(r2, abs=1e-6)
        fitted = lppls.lppls_value(tau, tc, m, w, rec["A"], rec["B"], rec["C1"], rec["C2"])
        np.testing.assert_allclose(fitted, X @ beta, atol=1e-6)


def test_browser_search_recovers_a_planted_bubble():
    y = lppls.simulate(208, tc=0.06, m=0.45, w=9.0, A=5.0, B=-0.8, C=0.03, phi=1.0)
    rec = run_js(dict(y=y.tolist(), L=208, fit=dict(seed=3)))["fit"]
    assert rec["r2"] > 0.999
    assert rec["tc"] == pytest.approx(0.06, abs=0.01)
    assert rec["m"] == pytest.approx(0.45, abs=0.05)
    assert rec["w"] == pytest.approx(9.0, abs=0.3)
    assert rec["qualified"] == 1


def test_browser_search_stays_quiet_on_a_random_walk():
    rng = np.random.default_rng(4)
    hits = 0
    for _ in range(6):
        y = np.cumsum(0.025 * rng.standard_normal(156)) + 5.0
        hits += run_js(dict(y=y.tolist(), L=156, fit=dict(seed=1)))["fit"]["qualified"] == 1
    assert hits <= 1


def test_curve_matches_python():
    y = lppls.simulate(120, tc=0.05, m=0.5, w=8.0)
    rec = lppls.fit_single(y, rng=np.random.default_rng(0))
    js = run_js(dict(curve=dict(rec=rec, n=120, ahead=12)))["curve"]
    py = lppls.curve(rec, 120, 12)
    assert len(js) == len(py)
    assert [v is None for v in js] == list(np.isnan(py))
    np.testing.assert_allclose([v for v in js if v is not None], py[~np.isnan(py)], rtol=1e-9)
