"""Log-Periodic Power Law Singularity (LPPLS) model.

The Johansen-Ledoit-Sornette model describes the expected log-price during a
bubble as a power law decorated by log-periodic oscillations that accelerate
into a critical time ``tc``::

    E[ln p(t)] = A + B (tc - t)^m + C (tc - t)^m cos(w ln(tc - t) - phi)

Following Filimonov & Sornette (2013) the cosine is expanded so that four of the
seven parameters enter linearly::

    E[ln p(t)] = A + B f + C1 g + C2 h
    f = (tc - t)^m,  g = f cos(w ln(tc - t)),  h = f sin(w ln(tc - t))

For any (tc, m, w) the linear parameters have a closed-form least-squares
solution, which leaves a three-dimensional nonlinear search.  This module runs
that search with a differential-evolution optimiser that is vectorised over the
whole population *and* over a set of nested estimation windows, so one call
calibrates every window ending at an analysis date.

Time is normalised per window: the last observation sits at 0, the first at
about -1, and ``tc`` is expressed in window lengths after the last observation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as cfg

EPS = 1e-9


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def basis(dt: np.ndarray, m, w):
    """Return the nonlinear regressors f, g, h for time-to-critical ``dt`` > 0."""
    ln = np.log(dt)
    f = np.exp(m * ln)
    return f, f * np.cos(w * ln), f * np.sin(w * ln)


def lppls_value(tau, tc, m, w, A, B, C1, C2):
    """Model log-price at normalised times ``tau`` (0 = last observation)."""
    dt = np.abs(tc - np.asarray(tau, dtype=float)) + EPS
    f, g, h = basis(dt, m, w)
    return A + B * f + C1 * g + C2 * h


@dataclass
class WindowFits:
    """Calibration results for a set of nested windows ending at one date."""

    windows: np.ndarray     # window lengths (observations)
    tc: np.ndarray          # critical time, in window lengths after the last obs
    m: np.ndarray
    w: np.ndarray
    A: np.ndarray
    B: np.ndarray
    C1: np.ndarray
    C2: np.ndarray
    r2: np.ndarray          # share of log-price variance explained
    rmse: np.ndarray
    oscillations: np.ndarray
    damping: np.ndarray
    lp_gain: np.ndarray     # variance the log-periodic term adds over a pure power law

    @property
    def C(self) -> np.ndarray:
        return np.hypot(self.C1, self.C2)

    @property
    def tc_weeks(self) -> np.ndarray:
        """Critical time in observations (weeks) after the analysis date."""
        return self.tc * self.windows

    def qualified(self, flt: dict | None = None, sign: int = +1) -> np.ndarray:
        """Boolean mask of fits that pass the bubble filters.

        ``sign=+1`` selects positive bubbles (B < 0, price accelerating upward),
        ``sign=-1`` negative bubbles (B > 0, accelerating downward).
        """
        flt = flt or cfg.FILTER
        ok = (
            (self.m >= flt["m"][0]) & (self.m <= flt["m"][1])
            & (self.w >= flt["omega"][0]) & (self.w <= flt["omega"][1])
            & (self.tc >= flt["tc"][0]) & (self.tc <= flt["tc"][1])
            & (self.oscillations >= flt["min_oscillations"])
            & (self.damping >= flt["min_damping"])
            & (self.r2 >= flt["min_r2"])
        )
        return ok & ((self.B < 0) if sign > 0 else (self.B > 0))

    def confidence(self, sign: int = +1, subset: np.ndarray | None = None) -> float:
        """LPPLS confidence: share of windows with a qualified fit."""
        q = self.qualified(sign=sign)
        if subset is not None:
            q = q[subset]
        return float(q.mean()) if q.size else 0.0

    def to_records(self) -> list[dict]:
        q_pos, q_neg = self.qualified(sign=+1), self.qualified(sign=-1)
        out = []
        for i, L in enumerate(self.windows):
            out.append(dict(
                window=int(L), tc=float(self.tc[i]), tc_weeks=float(self.tc_weeks[i]),
                m=float(self.m[i]), w=float(self.w[i]), A=float(self.A[i]), B=float(self.B[i]),
                C1=float(self.C1[i]), C2=float(self.C2[i]), r2=float(self.r2[i]),
                rmse=float(self.rmse[i]), oscillations=float(self.oscillations[i]),
                damping=float(self.damping[i]), lp_gain=float(self.lp_gain[i]),
                qualified=int(q_pos[i]) - int(q_neg[i]),
            ))
        return out


# --------------------------------------------------------------------------- #
# Batched objective
# --------------------------------------------------------------------------- #
def _solve_linear(P, tau, wgt, y):
    """Closed-form linear step for a batch of candidates.

    P    : (W, S, 3) candidate (tc, m, w)
    tau  : (W, N) normalised times, wgt : (W, N) 0/1 mask, y : (W, N) log-price
    Returns sse (W, S) and beta (W, S, 4).
    """
    dt = np.abs(P[..., 0:1] - tau[:, None, :]) + EPS            # (W, S, N)
    ln = np.log(dt)
    f = np.exp(P[..., 1:2] * ln)
    arg = P[..., 2:3] * ln
    g = f * np.cos(arg)
    h = f * np.sin(arg)

    wm = wgt[:, None, :]
    fw, gw, hw = f * wm, g * wm, h * wm
    n = wgt.sum(-1)[:, None]

    Sf, Sg, Sh = fw.sum(-1), gw.sum(-1), hw.sum(-1)
    XtX = np.empty(P.shape[:2] + (4, 4))
    XtX[..., 0, 0] = n
    XtX[..., 0, 1] = XtX[..., 1, 0] = Sf
    XtX[..., 0, 2] = XtX[..., 2, 0] = Sg
    XtX[..., 0, 3] = XtX[..., 3, 0] = Sh
    XtX[..., 1, 1] = (fw * f).sum(-1)
    XtX[..., 1, 2] = XtX[..., 2, 1] = (fw * g).sum(-1)
    XtX[..., 1, 3] = XtX[..., 3, 1] = (fw * h).sum(-1)
    XtX[..., 2, 2] = (gw * g).sum(-1)
    XtX[..., 2, 3] = XtX[..., 3, 2] = (gw * h).sum(-1)
    XtX[..., 3, 3] = (hw * h).sum(-1)

    Xty = np.empty(P.shape[:2] + (4,))
    Xty[..., 0] = (y * wgt).sum(-1)[:, None]
    Xty[..., 1] = (fw * y[:, None, :]).sum(-1)
    Xty[..., 2] = (gw * y[:, None, :]).sum(-1)
    Xty[..., 3] = (hw * y[:, None, :]).sum(-1)

    # A tiny ridge keeps the solve well-posed when m -> 0 makes f collinear
    # with the intercept; such fits are rejected by the filters anyway.
    ridge = 1e-10 * np.trace(XtX, axis1=-2, axis2=-1)[..., None, None] * np.eye(4)
    beta = np.linalg.solve(XtX + ridge, Xty[..., None])[..., 0]
    yy = (y * y * wgt).sum(-1)[:, None]
    sse = yy - (beta * Xty).sum(-1)
    return np.maximum(sse, 0.0), beta


def _prepare(y: np.ndarray, windows):
    windows = np.asarray(windows, dtype=int)
    N = int(windows.max())
    if y.size < N:
        raise ValueError(f"need at least {N} observations, got {y.size}")
    tail = y[-N:]
    j = np.arange(N) - (N - 1)                                   # ..., -2, -1, 0
    tau = j[None, :] / windows[:, None]
    wgt = (j[None, :] > -windows[:, None]).astype(float)
    Y = np.broadcast_to(tail, (windows.size, N)).copy()
    # centre each window so the intercept is well scaled
    mu = (Y * wgt).sum(-1, keepdims=True) / wgt.sum(-1, keepdims=True)
    Y = (Y - mu) * wgt
    return windows, tau, wgt, Y, mu[:, 0]


def fit_windows(
    y: np.ndarray,
    windows=None,
    rng: np.random.Generator | None = None,
    pop: int = cfg.DE_POP,
    generations: int = cfg.DE_GENERATIONS,
    bounds: tuple | None = None,
) -> WindowFits:
    """Calibrate LPPLS on every window ending at the last element of ``y``.

    ``y`` is a 1-D array of log-prices at regular intervals.  The optimiser is
    current-to-best differential evolution with dithered step size, run for all
    windows simultaneously.
    """
    y = np.asarray(y, dtype=float)
    windows, tau, wgt, Y, mu = _prepare(y, cfg.WINDOWS if windows is None else windows)
    rng = rng or np.random.default_rng(cfg.SEED)
    lo, hi = (np.array(b) for b in zip(*(bounds or (cfg.TC_SEARCH, cfg.M_SEARCH, cfg.W_SEARCH))))
    W, S = windows.size, pop

    P = lo + (hi - lo) * rng.random((W, S, 3))
    # seed part of the population inside the economically meaningful region
    k = S // 3
    P[:, :k, 0] = rng.uniform(0.0, 0.10, (W, k))
    P[:, :k, 1] = rng.uniform(0.1, 0.9, (W, k))
    P[:, :k, 2] = rng.uniform(4.0, 15.0, (W, k))
    cost, _ = _solve_linear(P, tau, wgt, Y)

    rows = np.arange(W)[:, None]
    for _ in range(generations):
        best = P[rows[:, 0], cost.argmin(1)][:, None, :]
        r1 = rng.integers(0, S, (W, S))
        r2 = rng.integers(0, S, (W, S))
        F = rng.uniform(0.4, 0.9, (W, S, 1))
        mutant = P + F * (best - P) + F * (P[rows, r1] - P[rows, r2])
        cross = rng.random((W, S, 3)) < 0.9
        cross[rows, np.arange(S)[None, :], rng.integers(0, 3, (W, S))] = True
        trial = np.where(cross, mutant, P)
        # reflect at the bounds
        trial = np.where(trial < lo, 2 * lo - trial, trial)
        trial = np.where(trial > hi, 2 * hi - trial, trial)
        trial = np.clip(trial, lo, hi)
        tcost, _ = _solve_linear(trial, tau, wgt, Y)
        better = tcost < cost
        P = np.where(better[..., None], trial, P)
        cost = np.where(better, tcost, cost)

    idx = cost.argmin(1)
    best = P[rows[:, 0], idx][:, None, :]
    sse, beta = _solve_linear(best, tau, wgt, Y)
    return _diagnose(windows, best[:, 0, :], beta[:, 0, :], sse[:, 0], tau, wgt, Y, mu)


def _diagnose(windows, p, beta, sse, tau, wgt, Y, mu) -> WindowFits:
    tc, m, w = p[:, 0], p[:, 1], p[:, 2]
    A, B, C1, C2 = beta[:, 0] + mu, beta[:, 1], beta[:, 2], beta[:, 3]
    n = wgt.sum(-1)
    sst = (Y * Y).sum(-1)                         # Y is centred within each window
    r2 = 1.0 - sse / np.maximum(sst, 1e-18)
    rmse = np.sqrt(sse / n)

    C = np.hypot(C1, C2)
    damping = m * np.abs(B) / np.maximum(w * C, 1e-18)
    # oscillations between the window start and end; a critical time at or
    # before the last observation is treated as one step ahead
    tc_pos = np.maximum(tc, 1.0 / windows)
    oscillations = w / (2 * np.pi) * np.log((tc_pos + 1.0) / tc_pos)

    # variance explained by the log-periodic term beyond the pure power law
    dt = np.abs(tc[:, None] - tau) + EPS
    f = np.exp(m[:, None] * np.log(dt)) * wgt
    fbar = f.sum(-1) / n
    fc = (f - fbar[:, None]) * wgt
    slope = (fc * Y).sum(-1) / np.maximum((fc * fc).sum(-1), 1e-18)
    sse_pl = ((Y - slope[:, None] * fc) ** 2 * wgt).sum(-1)
    lp_gain = np.clip(1.0 - sse / np.maximum(sse_pl, 1e-18), 0.0, 1.0)

    return WindowFits(windows=windows, tc=tc, m=m, w=w, A=A, B=B, C1=C1, C2=C2,
                      r2=r2, rmse=rmse, oscillations=oscillations, damping=damping,
                      lp_gain=lp_gain)


# --------------------------------------------------------------------------- #
# Convenience wrappers
# --------------------------------------------------------------------------- #
def fit_single(y: np.ndarray, rng=None, pop: int = 60, generations: int = 80) -> dict:
    """Calibrate one window (all of ``y``) with a larger search budget."""
    fits = fit_windows(y, windows=[len(y)], rng=rng, pop=pop, generations=generations)
    rec = fits.to_records()[0]
    rec["n"] = int(len(y))
    return rec


def curve(rec: dict, n_obs: int, ahead: int = 0) -> np.ndarray:
    """Fitted log-price for a record from :meth:`WindowFits.to_records`.

    Returns ``n_obs + ahead`` points; the projection stops one step short of
    the critical time, beyond which the model is undefined.
    """
    L = rec["window"]
    j = np.arange(-(n_obs - 1), ahead + 1)
    tau = j / L
    out = lppls_value(tau, rec["tc"], rec["m"], rec["w"], rec["A"], rec["B"], rec["C1"], rec["C2"])
    out = np.asarray(out, dtype=float)
    out[tau >= rec["tc"] - 0.5 / L] = np.nan
    return out


def simulate(n: int, tc: float = 0.05, m: float = 0.5, w: float = 8.0, A: float = 5.0,
             B: float = -0.8, C: float = 0.06, phi: float = 1.0, noise: float = 0.0,
             rng: np.random.Generator | None = None) -> np.ndarray:
    """Synthetic LPPLS log-price path of ``n`` points (used by tests and demos)."""
    rng = rng or np.random.default_rng(0)
    tau = (np.arange(n) - (n - 1)) / n
    y = lppls_value(tau, tc, m, w, A, B, C * np.cos(phi), C * np.sin(phi))
    return y + noise * rng.standard_normal(n)
