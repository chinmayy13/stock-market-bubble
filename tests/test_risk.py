import numpy as np
import pytest

from bulbula import risk


def test_exposure_applies_from_the_following_week():
    ret = np.array([0.0, 0.10, -0.20, 0.05])
    exposure = np.array([1.0, 0.0, 1.0, 1.0])       # decided at each week's close
    r = risk.run_strategy(ret, exposure, cost_bps=0)
    # week 1 is still fully invested (decision at close 0 was 1.0)
    assert r[1] == pytest.approx(0.10)
    # week 2 is in cash: it dodges the -20% and earns the weekly risk-free rate
    assert r[2] == pytest.approx(risk.WEEK_RF)
    assert r[3] == pytest.approx(0.05)


def test_costs_are_charged_on_every_switch():
    ret = np.zeros(6)
    exposure = np.array([1, 0.25, 0.25, 1, 1, 1], dtype=float)
    free = risk.run_strategy(ret, exposure, cost_bps=0)
    paid = risk.run_strategy(ret, exposure, cost_bps=10)
    assert (free - paid).sum() == pytest.approx(2 * 0.75 * 10 / 1e4)


def test_alarm_memory_keeps_exposure_cut():
    score = np.array([0.1, 0.8, 0.1, 0.1, 0.1, 0.1])
    p = risk.Policy(memory_weeks=3)
    e = risk.exposure_path(score, p)
    assert e.tolist() == [1.0, p.exposure_red, p.exposure_red, p.exposure_red, 1.0, 1.0]
    amber = risk.exposure_path(np.array([0.55, 0.1]), risk.Policy(memory_weeks=1))
    assert amber.tolist() == [risk.Policy().exposure_amber, 1.0]


def test_stats_on_a_known_path():
    r = np.array([0.10, -0.50, 1.00] * 52)
    s = risk.stats(r)
    assert s["max_drawdown"] == pytest.approx(-0.5)
    assert s["final_wealth"] == pytest.approx(1.1 ** 52)
    assert s["years"] == pytest.approx(3.0)
    assert s["cagr"] == pytest.approx(1.1 ** (52 / 3) - 1)
    assert risk.drawdown(np.array([0.1, -0.5, 1.0])).min() == pytest.approx(-0.5)


def test_bands_cover_the_unit_interval():
    edges = [b[0] for b in risk.BANDS] + [risk.BANDS[-1][1]]
    assert edges[0] == 0 and edges[-1] > 1 and edges == sorted(edges)
    assert [b[2] for b in risk.BANDS] == ["Calm", "Watch", "Froth", "Critical"]
