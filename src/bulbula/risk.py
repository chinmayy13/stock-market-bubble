"""Portfolio risk management on top of the bubble score.

Three tools:

* an exposure overlay that cuts equity weight while a bubble alarm is live,
  back-tested with walk-forward scores only and compared against buy-and-hold,
  a 40-week trend filter and a static mix with the same average exposure;
* an empirical map from score band to what actually happened next
  (forward returns and drawdowns), which is the honest translation of a score
  into risk;
* historical crash paths for stress-testing a rupee portfolio.

The overlay has one behavioural rule: an alarm stays live for the model's
26-week forecast horizon, so exposure is set from the highest score of the
last 26 weeks.  There is no fitted re-entry rule.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import config as cfg
from .data.store import load_daily, load_weekly

WEEK_RF = (1 + cfg.RISK_FREE) ** (1 / 52) - 1


@dataclass
class Policy:
    amber: float = 0.50        # the model's decision threshold
    red: float = 0.70
    exposure_amber: float = 0.60
    exposure_red: float = 0.25
    memory_weeks: int = 26     # an alarm stays live for the forecast horizon
    cost_bps: float = cfg.COST_BPS

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Performance statistics
# --------------------------------------------------------------------------- #
def stats(returns: np.ndarray, exposure: np.ndarray | None = None) -> dict:
    r = np.asarray(returns, dtype=float)
    n = r.size
    wealth = np.cumprod(1 + r)
    years = n / 52
    cagr = wealth[-1] ** (1 / years) - 1
    vol = r.std(ddof=1) * np.sqrt(52)
    excess = r - WEEK_RF
    downside = np.sqrt(np.mean(np.minimum(excess, 0) ** 2)) * np.sqrt(52)
    peak = np.maximum.accumulate(wealth)
    dd = wealth / peak - 1
    var95 = -np.quantile(r, 0.05)
    tail = r[r <= np.quantile(r, 0.05)]
    roll = pd.Series(np.log1p(r)).rolling(52).sum()
    out = dict(
        cagr=float(cagr), vol=float(vol),
        sharpe=float(excess.mean() * 52 / vol) if vol > 0 else 0.0,
        sortino=float(excess.mean() * 52 / downside) if downside > 0 else 0.0,
        max_drawdown=float(dd.min()),
        calmar=float(cagr / abs(dd.min())) if dd.min() < 0 else 0.0,
        var95_week=float(var95), cvar95_week=float(-tail.mean()),
        worst_year=float(np.expm1(roll.min())), final_wealth=float(wealth[-1]),
        years=float(years),
    )
    if exposure is not None:
        e = np.asarray(exposure, dtype=float)
        out.update(avg_exposure=float(e.mean()), time_full=float((e >= 0.999).mean()),
                   turnover_per_year=float(np.abs(np.diff(e)).sum() / years),
                   switches=int((np.abs(np.diff(e)) > 1e-9).sum()))
    return out


def drawdown(returns: np.ndarray) -> np.ndarray:
    wealth = np.cumprod(1 + np.asarray(returns))
    return wealth / np.maximum.accumulate(wealth) - 1


# --------------------------------------------------------------------------- #
# Overlay
# --------------------------------------------------------------------------- #
def weekly_frame(series_id: str, scores: pd.DataFrame, col: str = "score") -> pd.DataFrame:
    """Weekly price, return and the latest available score for one series."""
    w = load_weekly(series_id)
    s = scores.loc[scores["series"] == series_id, ["date", col]].dropna().set_index("date")[col]
    df = pd.DataFrame({"price": w})
    df["ret"] = df["price"].pct_change()
    df["score"] = s.reindex(df.index).ffill(limit=cfg.EVAL_STEP - 1 + 1)
    first = df["score"].first_valid_index()
    return df.loc[first:].dropna(subset=["ret"])


def exposure_path(score: np.ndarray, policy: Policy) -> np.ndarray:
    """Exposure decided at each week's close (applies to the following week)."""
    s = pd.Series(score).ffill().fillna(0.0)
    live = s.rolling(policy.memory_weeks, min_periods=1).max().to_numpy()
    return np.where(live >= policy.red, policy.exposure_red,
                    np.where(live >= policy.amber, policy.exposure_amber, 1.0))


def run_strategy(ret: np.ndarray, exposure: np.ndarray, cost_bps: float) -> np.ndarray:
    """Portfolio returns when ``exposure[t]`` is set at close t and earns ret[t+1]."""
    e_prev = np.concatenate(([1.0], exposure[:-1]))            # exposure held during week t
    e_prev2 = np.concatenate(([1.0], e_prev[:-1]))
    cost = np.abs(e_prev - e_prev2) * cost_bps / 1e4
    return e_prev * ret + (1 - e_prev) * WEEK_RF - cost


def backtest(series_id: str, scores: pd.DataFrame, policy: Policy | None = None) -> dict:
    policy = policy or Policy()
    df = weekly_frame(series_id, scores)
    ret, score = df["ret"].to_numpy(), df["score"].to_numpy()
    price = df["price"].to_numpy()

    e_overlay = exposure_path(score, policy)
    sma = df["price"].rolling(40, min_periods=40).mean().to_numpy()
    # the trend filter needs 40 weeks of prices before the frame starts
    full = load_weekly(series_id)
    sma_full = full.rolling(40).mean().reindex(df.index).to_numpy()
    e_trend = np.where(price > sma_full, 1.0, 0.0)
    e_static = np.full(len(df), e_overlay.mean())
    e_hold = np.ones(len(df))

    strategies = {}
    for key, e in (("overlay", e_overlay), ("hold", e_hold), ("trend", e_trend), ("static", e_static)):
        r = run_strategy(ret, e, policy.cost_bps)
        strategies[key] = dict(returns=r, exposure=e, stats=stats(r, np.concatenate(([1.0], e[:-1]))))
    return dict(series=series_id, dates=df.index, price=price, ret=ret, score=score,
                policy=policy.to_dict(), strategies=strategies)


def sensitivity(series_id: str, scores: pd.DataFrame) -> list[dict]:
    """Overlay results across a grid of policies, to show the default is not cherry-picked."""
    df = weekly_frame(series_id, scores)
    ret, score = df["ret"].to_numpy(), df["score"].to_numpy()
    hold = stats(run_strategy(ret, np.ones(len(df)), 0))
    rows = []
    for amber in (0.4, 0.5, 0.6):
        for red in (0.6, 0.7, 0.8):
            for memory in (13, 26, 52):
                p = Policy(amber=amber, red=red, memory_weeks=memory)
                e = exposure_path(score, p)
                st = stats(run_strategy(ret, e, p.cost_bps), e)
                rows.append(dict(amber=amber, red=red, memory=memory, cagr=st["cagr"],
                                 max_drawdown=st["max_drawdown"], sharpe=st["sharpe"],
                                 calmar=st["calmar"], avg_exposure=st["avg_exposure"],
                                 beats_hold_sharpe=bool(st["sharpe"] > hold["sharpe"]),
                                 beats_hold_drawdown=bool(st["max_drawdown"] > hold["max_drawdown"])))
    return rows


# --------------------------------------------------------------------------- #
# What happened after each score band
# --------------------------------------------------------------------------- #
BANDS = [(0.0, 0.25, "Calm"), (0.25, 0.5, "Watch"), (0.5, 0.75, "Froth"), (0.75, 1.0001, "Critical")]


def forward_outcomes(scores: pd.DataFrame, series_ids: list[str], col: str = "score") -> pd.DataFrame:
    """Forward returns and drawdowns from every scored snapshot."""
    rows = []
    for sid in series_ids:
        w = load_weekly(sid)
        y = np.log(w.to_numpy()); n = y.size
        g = scores[(scores["series"] == sid) & scores[col].notna()]
        for i, sc in zip(g["idx"].to_numpy(dtype=int), g[col].to_numpy()):
            if i + 52 >= n:
                continue
            path = y[i:i + 53] - y[i]
            rows.append(dict(series=sid, idx=i, score=sc,
                             fwd26=float(np.expm1(path[26])), fwd52=float(np.expm1(path[52])),
                             mdd52=float(np.expm1((path - np.maximum.accumulate(path)).min())),
                             low52=float(np.expm1(path.min()))))
    return pd.DataFrame(rows)


def band_table(outcomes: pd.DataFrame) -> list[dict]:
    out = []
    for lo, hi, name in BANDS:
        g = outcomes[(outcomes["score"] >= lo) & (outcomes["score"] < hi)]
        if len(g) < 5:
            out.append(dict(band=name, lo=lo, hi=min(hi, 1.0), n=int(len(g))))
            continue
        out.append(dict(
            band=name, lo=lo, hi=min(hi, 1.0), n=int(len(g)),
            median_fwd26=float(g["fwd26"].median()), median_fwd52=float(g["fwd52"].median()),
            p10_fwd52=float(g["fwd52"].quantile(0.10)), p05_fwd26=float(g["fwd26"].quantile(0.05)),
            mean_mdd52=float(g["mdd52"].mean()), median_mdd52=float(g["mdd52"].median()),
            prob_dd20=float((g["mdd52"] <= -0.20).mean()), prob_dd30=float((g["mdd52"] <= -0.30).mean()),
            prob_loss52=float((g["fwd52"] < 0).mean()),
        ))
    return out


# --------------------------------------------------------------------------- #
# Value at risk and stress paths
# --------------------------------------------------------------------------- #
def var_table(series_id: str = "nifty50") -> dict:
    d = load_daily(series_id).pct_change().dropna()

    def one(r: pd.Series) -> dict:
        q95, q99 = r.quantile(0.05), r.quantile(0.01)
        return dict(var95=float(-q95), var99=float(-q99),
                    es95=float(-r[r <= q95].mean()), es99=float(-r[r <= q99].mean()),
                    vol_annual=float(r.std() * np.sqrt(252)), n=int(len(r)))
    return dict(full=one(d), last3y=one(d.iloc[-756:]),
                start=str(d.index[0].date()), end=str(d.index[-1].date()))


def regime_var(frame: pd.DataFrame, threshold: float = 0.5, memory: int = 26) -> dict:
    """Weekly loss quantiles split by whether an alarm was live the week before."""
    live = frame["score"].rolling(memory, min_periods=1).max().shift(1) >= threshold
    r = frame["ret"]
    out = {}
    for key, mask in (("alarm_live", live), ("no_alarm", ~live)):
        x = r[mask.fillna(False)]
        if len(x) < 20:
            continue
        q = x.quantile(0.05)
        out[key] = dict(weeks=int(len(x)), var95=float(-q), es95=float(-x[x <= q].mean()),
                        mean_week=float(x.mean()), vol_annual=float(x.std() * np.sqrt(52)))
    return out


def crash_path(series_id: str, peak_date: str, weeks: int = 78) -> dict:
    w = load_weekly(series_id)
    i = int(w.index.searchsorted(pd.Timestamp(peak_date)))
    i = min(i, len(w) - 1)
    seg = w.iloc[i:i + weeks + 1]
    path = (seg / seg.iloc[0]).to_numpy()
    return dict(series=series_id, peak=str(w.index[i].date()), path=np.round(path, 4).tolist(),
                trough=float(path.min() - 1), weeks_to_trough=int(path.argmin()))
