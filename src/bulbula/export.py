"""Write the JSON files the dashboard reads (``web/data``).

Nothing here computes a new result: it reshapes the panel, the stored LPPLS
calibrations, the model report and the risk analytics into compact files, and
runs the handful of display fits the bubble atlas needs.
"""
from __future__ import annotations

import datetime as dt
import json
import math

import numpy as np
import pandas as pd

from . import __version__, config as cfg
from . import explosive, features, indicators, labels, literature, lppls, model, risk
from .data import reconstruct
from .data.store import annual_vol, load_raw, load_weekly
from .live import state_of

LAB_EXTRA = ["djia", "sp500", "wti", "btc"]          # non-monitor series offered in the lab
INDIA_PREFIX = ("nifty", "bank")


# --------------------------------------------------------------------------- #
# JSON helpers
# --------------------------------------------------------------------------- #
def _clean(obj, nd: int = 5):
    """Recursively convert numpy types, round floats and replace NaN with None."""
    if isinstance(obj, dict):
        return {str(k): _clean(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v, nd) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist(), nd)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if math.isnan(v) or math.isinf(v):
            return None
        return float(f"{v:.{nd}g}")
    if isinstance(obj, (pd.Timestamp, dt.date, dt.datetime)):
        return str(pd.Timestamp(obj).date())
    return obj


def _write(name: str, obj, nd: int = 5) -> int:
    path = cfg.WEB_DATA / name
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_clean(obj, nd), separators=(",", ":"), allow_nan=False)
    path.write_text(text)
    return len(text)


def _iso(index) -> list[str]:
    return [str(d.date()) for d in index]


def _is_india(series_id: str) -> bool:
    return series_id.startswith(INDIA_PREFIX)


# --------------------------------------------------------------------------- #
# Per-series files
# --------------------------------------------------------------------------- #
def _peak_names(cat: dict) -> dict:
    return cat["named"]


def _peak_record(p: dict, cat: dict) -> dict:
    key = f"{p['series']}:{p['peak_date'][:4]}"
    named = cat["named"].get(key, {})
    return dict(date=p["peak_date"], idx=p["peak_idx"], runup_pct=p["runup_pct"], crash_pct=p["crash_pct"],
                low_date=p["low_date"], name=named.get("name"))


def _qualified_fits(sid: str, g: pd.DataFrame) -> list[list]:
    """Sparse list of the stored calibrations that pass the filters.

    One row per (snapshot, window): [idx, window position, sign, tc, m, w, A, B, C1, C2].
    Only these are drawn on the monitor; any other date can be fitted live in the lab.
    """
    path = features.FITS_DIR / f"{sid}.npz"
    if not path.exists() or g.empty:
        return []
    z = features.load_fits(sid)
    row_of = {int(i): k for k, i in enumerate(z["idx"])}
    out = []
    for idx, qp, qn in zip(g["idx"].to_numpy(dtype=int), g["qmask_pos"].to_numpy(dtype=int),
                           g["qmask_neg"].to_numpy(dtype=int)):
        if not (qp or qn) or idx not in row_of:
            continue
        for j in range(len(cfg.WINDOWS)):
            sign = 1 if qp >> j & 1 else -1 if qn >> j & 1 else 0
            if sign:
                prm = z["params"][row_of[idx], j, :7].astype(float)
                out.append([int(idx), j, sign, *[float(f"{v:.6g}") for v in prm]])
    return out


def export_series(scores: pd.DataFrame, peaks: pd.DataFrame, cat: dict) -> dict:
    sizes = {}
    for sid in cfg.MONITOR_IDS + LAB_EXTRA:
        s = cfg.SERIES[sid]
        w = load_weekly(sid)
        out = dict(id=sid, name=s.name, region=s.region, asset=s.asset, monitor=s.monitor, panel=s.panel,
                   weekly=dict(dates=_iso(w.index), close=np.round(w.to_numpy(), 3)))
        g = scores[scores["series"] == sid].sort_values("idx")
        if len(g):
            r = lambda col, nd=3: g[col].round(nd).to_numpy()
            out["snap"] = dict(
                idx=g["idx"].to_numpy(), score=r("score"), final=r("final"), oof=r("oof"),
                label=g["label"].to_numpy(), resolved=g["resolved"].astype(int).to_numpy(),
                conf=r("lppls_conf"), conf_neg=r("conf_neg"),
                qpos=g["qmask_pos"].to_numpy(), qneg=g["qmask_neg"].to_numpy(), smask=g["smask"].to_numpy(),
                nwin=g["n_windows"].to_numpy(),
                tc20=r("tc_q20", 1), tc50=r("tc_q50", 1), tc80=r("tc_q80", 1),
                features={f: r(f) for f in model.FEATURES},
                votes={i["key"]: r(f"vote_{i['key']}") for i in indicators.INDICATORS},
            )
            out["qfits"] = _qualified_fits(sid, g)
        pk = peaks[peaks["series"] == sid]
        out["peaks"] = [_peak_record(p, cat) for p in pk.to_dict("records")]
        sizes[sid] = _write(f"series/{sid}.json", out, nd=6)
    return sizes


# --------------------------------------------------------------------------- #
# Atlas
# --------------------------------------------------------------------------- #
def _display_fit(y: np.ndarray, windows: list[int], seed: int, pop: int = 60, gens: int = 90) -> tuple[dict, float]:
    """Calibrate the nested windows ending at the last point; pick the fit to draw."""
    fits = lppls.fit_windows(y, windows=windows, rng=np.random.default_rng(seed), pop=pop, generations=gens)
    recs = fits.to_records()
    q = [r for r in recs if r["qualified"] == 1]
    up = [r for r in recs if r["B"] < 0 and r["tc"] >= -0.05 and 0.01 <= r["m"] <= 1.2]
    pool = q or up or recs
    best = max(pool, key=lambda r: r["r2"])
    return best, float(fits.confidence())


def _fit_block(weekly: pd.Series, end_i: int, peak_i: int, start_i: int, windows: list[int], seed: int) -> dict | None:
    y = np.log(weekly.to_numpy()[:end_i + 1])
    windows = [w for w in windows if w <= len(y)]
    if not windows:
        return None
    rec, conf = _display_fit(y[-max(windows):], windows, seed)
    L = rec["window"]
    n_obs = min(L, end_i - start_i + 1)
    ahead = int(max(0, min(math.ceil(rec["tc_weeks"]) + 1, 60)))
    curve = lppls.curve(rec, n_obs, ahead)
    step_days = (weekly.index[-1] - weekly.index[0]).days / max(len(weekly) - 1, 1)
    tc_date = weekly.index[end_i] + pd.Timedelta(days=rec["tc_weeks"] * step_days)
    return dict(end=str(weekly.index[end_i].date()), end_i=int(end_i - start_i), lead_weeks=int(peak_i - end_i),
                curve_from=int(end_i - start_i - (n_obs - 1)), curve=np.exp(curve),
                window=L, tc_weeks=rec["tc_weeks"], tc_date=str(tc_date.date()),
                tc_error_weeks=float((tc_date - weekly.index[peak_i]).days / 7.0),
                m=rec["m"], w=rec["w"], r2=rec["r2"], damping=rec["damping"],
                oscillations=rec["oscillations"], qualified=rec["qualified"], confidence=conf)


def _path(weekly: pd.Series, peak_i: int, before: int = 156, after: int = 78) -> tuple[int, pd.Series]:
    a, b = max(0, peak_i - before), min(len(weekly), peak_i + after + 1)
    return a, weekly.iloc[a:b]


def export_atlas(scores: pd.DataFrame, peaks: pd.DataFrame, metrics: dict, cat: dict) -> dict:
    episodes = []
    themes = cat["themes"]
    cv_eps = {e["episode"]: e for e in metrics["episodes"]["table"]}
    hold_eps = {e["episode"]: e for e in metrics["holdout"]["episodes"]}
    wf_eps = {e["episode"]: e for e in metrics["walk_forward"]["episodes"]["table"]}

    def story_for(sid: str, year: int) -> tuple[str, str]:
        named = cat["named"].get(f"{sid}:{year}", {})
        name = named.get("name") or f"{cfg.SERIES[sid].name}, {year}"
        text = named.get("story") or themes.get(named.get("theme", ""), "")
        if not text and _is_india(sid):
            key = ("india_2000" if year in (1999, 2000) else "india_2006" if year in (2006, 2007)
                   else "india_2008" if year == 2008 else "india_2010" if year in (2010, 2011)
                   else "india_2018" if year in (2017, 2018) else "india_late" if year > 2021 else "")
            text = themes.get(key, "")
        return name, text

    # 1. episodes the rule finds in panel series (these train and test the model)
    for p in peaks[peaks["series"].isin(cfg.PANEL_IDS)].to_dict("records"):
        sid, peak_i = p["series"], int(p["peak_idx"])
        w = load_weekly(sid)
        a, seg = _path(w, peak_i)
        year = int(p["peak_date"][:4])
        name, text = story_for(sid, year)
        ep_key = f"{sid}:{p['peak_date']}"
        # which sample the episode belongs to decides which out-of-sample score is shown:
        # development (era-blocked CV), holdout (the frozen final model), or the embargo
        # gap between them, where only the walk-forward score is clean
        if ep_key in cv_eps:
            split, col, res = "development", "oof", cv_eps[ep_key]
        elif ep_key in hold_eps:
            split, col, res = "holdout", "final", hold_eps[ep_key]
        else:
            split, col, res = "embargo", "score", wf_eps.get(ep_key)
        holdout = split == "holdout"
        g = scores[(scores["series"] == sid) & (scores["idx"] > peak_i - 80) & (scores["idx"] <= peak_i + 26)]
        episodes.append(dict(
            id=ep_key.replace(":", "-"), name=name, kind="model", holdout=holdout, split=split,
            region="India" if _is_india(sid) else cfg.SERIES[sid].region, india=_is_india(sid),
            market=cfg.SERIES[sid].name, series=sid, peak=p["peak_date"], year=year + (pd.Timestamp(p["peak_date"]).day_of_year / 366),
            runup_pct=p["runup_pct"], runup_weeks=p["runup_weeks"], crash_pct=p["crash_pct"],
            crash_weeks=p["crash_weeks"], story=text,
            path=dict(dates=_iso(seg.index), close=np.round(seg.to_numpy(), 3), peak_i=peak_i - a),
            fit=_fit_block(w, peak_i - 4, peak_i, a, cfg.WINDOWS, seed=peak_i),
            score=dict(i=(g["idx"].to_numpy() - a), v=g[col].round(3).to_numpy()) if len(g) else None,
            detected=bool(res["detected"]) if res else None,
            lead_weeks=res["lead_weeks"] if res else None,
            max_score=res["max_score"] if res else None,
        ))

    # 2. real-data case studies analysed by direct fit
    for c in cat["case_studies"]:
        w = load_weekly(c["series"])
        lo = int(w.index.searchsorted(pd.Timestamp(c["start"])))
        hi = int(w.index.searchsorted(pd.Timestamp(c["peak_before"])))
        peak_i = lo + int(np.argmax(w.to_numpy()[lo:hi]))
        a = lo
        seg = w.iloc[a:min(len(w), peak_i + 79)]
        y = np.log(w.to_numpy())
        trough = lo + int(np.argmin(y[lo:peak_i + 1]))
        low = peak_i + int(np.argmin(y[peak_i:peak_i + 79]))
        n_fit = peak_i - 4 - lo + 1
        wins = sorted({int(v) for v in np.linspace(max(40, n_fit // 2), n_fit, 9)})
        episodes.append(dict(
            id=c["id"], name=c["name"], kind="case", holdout=False, region=c["region"],
            india=c["region"] == "India", market=cfg.SERIES[c["series"]].name, series=c["series"],
            peak=str(w.index[peak_i].date()), year=w.index[peak_i].year + w.index[peak_i].day_of_year / 366,
            runup_pct=float(np.expm1(y[peak_i] - y[trough])), runup_weeks=int(peak_i - trough),
            crash_pct=float(np.expm1(y[low] - y[peak_i])), crash_weeks=int(low - peak_i), story=c["story"],
            path=dict(dates=_iso(seg.index), close=np.round(seg.to_numpy(), 3), peak_i=peak_i - a),
            fit=_fit_block(w, peak_i - 4, peak_i, a, wins, seed=peak_i),
            score=None, detected=None, lead_weeks=None, max_score=None,
        ))

    # 3. reconstructed paths (illustrative)
    for rid, item in reconstruct.load_reconstructed().items():
        w, anchors, meta = item["weekly"], item["anchors"], item["meta"]
        peak_i = int(w.index.searchsorted(pd.Timestamp(meta["peak"])))
        peak_i = min(peak_i, len(w) - 1)
        # the interpolated maximum can sit a week either side of the quoted peak
        lo_, hi_ = max(0, peak_i - 2), min(len(w), peak_i + 3)
        peak_i = lo_ + int(np.argmax(w.to_numpy()[lo_:hi_]))
        y = np.log(w.to_numpy())
        low = peak_i + int(np.argmin(y[peak_i:]))
        end_i = max(peak_i - 3, 12)
        n_fit = end_i + 1
        wins = sorted({int(v) for v in np.linspace(max(20, n_fit // 2), n_fit, 9)})
        episodes.append(dict(
            id=rid, name=meta["name"], kind="reconstructed", holdout=False, region=meta["region"],
            india=False, market=meta["market"], series=None, peak=str(w.index[peak_i].date()),
            year=w.index[peak_i].year + w.index[peak_i].day_of_year / 366,
            runup_pct=float(np.expm1(y[peak_i] - y[:peak_i + 1].min())), runup_weeks=int(peak_i - np.argmin(y[:peak_i + 1])),
            crash_pct=float(np.expm1(y[low] - y[peak_i])), crash_weeks=int(low - peak_i),
            story=meta["story"], source=meta["source"],
            path=dict(dates=_iso(w.index), close=np.round(w.to_numpy(), 2), peak_i=peak_i,
                      anchors=[[str(d.date()), float(v)] for d, v in anchors.items()]),
            fit=_fit_block(w, end_i, peak_i, 0, wins, seed=peak_i),
            score=None, detected=None, lead_weeks=None, max_score=None,
        ))

    # 4. narrative entries
    gold = load_raw("gold")["close"]
    for n in cat["narrative"]:
        entry = dict(id=n["id"], name=n["name"], kind="narrative", holdout=False, region=n["region"],
                     india=False, market=None, series=None, peak=None, year=n["year"] + 0.5,
                     runup_pct=None, crash_pct=None, story=n["story"], path=None, fit=None,
                     score=None, detected=None, lead_weeks=None, max_score=None)
        if n["id"] == "gold1980":
            seg = gold.loc["1976-01-01":"1982-12-31"]
            entry.update(market="Gold, USD per ounce (monthly average)", peak="1980-01-01", year=1980.05,
                         path=dict(dates=_iso(seg.index), close=np.round(seg.to_numpy(), 2),
                                   peak_i=int(np.argmax(seg.to_numpy()))),
                         runup_pct=float(seg.max() / seg.loc[:"1980-01-01"].min() - 1),
                         crash_pct=float(seg.loc["1980-01-01":].min() / seg.max() - 1))
        episodes.append(entry)

    episodes.sort(key=lambda e: e["year"])
    counts = pd.Series([e["kind"] for e in episodes]).value_counts().to_dict()
    out = dict(episodes=episodes, counts=counts, year_min=int(min(e["year"] for e in episodes)),
               year_max=int(max(e["year"] for e in episodes if not e["holdout"])),
               about=cat["_about"])
    _write("atlas.json", out, nd=6)
    return out


# --------------------------------------------------------------------------- #
# Risk
# --------------------------------------------------------------------------- #
def export_risk(scores: pd.DataFrame, peaks: pd.DataFrame, cat: dict) -> dict:
    series = {}
    for sid in cfg.MONITOR_IDS:
        bt = risk.backtest(sid, scores)
        full = load_weekly(sid)
        sma = full.rolling(40).mean().reindex(bt["dates"]).to_numpy()
        series[sid] = dict(
            name=cfg.SERIES[sid].name, dates=_iso(bt["dates"]), ret=np.round(bt["ret"], 6),
            score=np.round(bt["score"], 4), above_sma40=(bt["price"] > sma).astype(int),
            stats={k: v["stats"] for k, v in bt["strategies"].items()},
        )
    outcomes_india = risk.forward_outcomes(scores, [s for s in cfg.MONITOR_IDS])
    outcomes_all = risk.forward_outcomes(scores, sorted(set(cfg.PANEL_IDS) | set(cfg.MONITOR_IDS)))
    nifty_frame = risk.weekly_frame("nifty50", scores)

    scenarios = []
    w = load_weekly("nifty50")
    case_peak = str(w.loc["1992-01-01":"1992-06-30"].idxmax().date())
    for name, sid, date in [
        ("Harshad Mehta, 1992", "nifty50", case_peak),
        ("FII boom unwind, 1994", "nifty50", "1994-09-16"),
        ("Dot-com bust, 2000", "nifty50", "2000-02-11"),
        ("Global financial crisis, 2008", "nifty50", "2008-01-04"),
        ("Covid shock, 2020", "nifty50", str(w.loc["2020-01-01":"2020-02-28"].idxmax().date())),
        ("Wall Street, 1929", "djia", "1929-08-30"),
    ]:
        scenarios.append(dict(name=name, **risk.crash_path(sid, date)))

    out = dict(
        risk_free=cfg.RISK_FREE, cost_bps=cfg.COST_BPS, policy=risk.Policy().to_dict(),
        series=series, default="nifty50",
        sensitivity=risk.sensitivity("nifty50", scores),
        bands=dict(india=risk.band_table(outcomes_india), all=risk.band_table(outcomes_all)),
        var=risk.var_table("nifty50"), regime_var=risk.regime_var(nifty_frame),
        scenarios=scenarios,
        note="Indices are price indices, so returns exclude dividends for every strategy alike.",
    )
    _write("risk.json", out, nd=6)
    return out


# --------------------------------------------------------------------------- #
# Summary, literature and model files
# --------------------------------------------------------------------------- #
def export_all(verbose: bool = True) -> dict:
    cfg.WEB_DATA.mkdir(parents=True, exist_ok=True)
    scores = model.load_scores()
    peaks = features.load_peaks()
    metrics = model.load_metrics()
    cat = reconstruct.catalogue()
    lit = literature.analyse()

    sizes = export_series(scores, peaks, cat)
    atlas = export_atlas(scores, peaks, metrics, cat)
    rk = export_risk(scores, peaks, cat)

    fam_to_ind = {i["family"]: i["key"] for i in indicators.INDICATORS}
    for f in lit["families"]:
        f["indicator"] = fam_to_ind.get(f["key"])
    _write("literature.json", lit)

    slim = json.loads(json.dumps(metrics))
    slim["false_alarms"].pop("table", None)
    _write("model.json", slim)

    # monitor strip
    monitor = []
    for sid in cfg.MONITOR_IDS:
        g = scores[(scores["series"] == sid) & scores["score"].notna()].sort_values("idx")
        w = load_weekly(sid)
        last = g.iloc[-1]
        prev = g.iloc[-7] if len(g) > 7 else g.iloc[0]
        monitor.append(dict(
            id=sid, name=cfg.SERIES[sid].name, asset=cfg.SERIES[sid].asset,
            score=last["score"], state=state_of(float(last["score"])), score_13w_ago=prev["score"],
            price=last["price"], chg_52w=float(w.iloc[-1] / w.iloc[-53] - 1),
            conf=last["lppls_conf"], qualified=int(bin(int(last["qmask_pos"])).count("1")),
            windows=int(last["n_windows"]), spark=g["score"].tail(78).round(3).to_numpy(),
        ))
    head = next(m for m in monitor if m["id"] == "nifty50")

    panel_rows = scores[scores["series"].isin(cfg.PANEL_IDS)]
    n_model = sum(1 for e in atlas["episodes"] if e["kind"] == "model" and not e["holdout"])
    summary = dict(
        version=__version__, generated=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        as_of=str(load_weekly("nifty50").index[-1].date()),
        threshold=model.THRESHOLD, trained_through=cfg.TRAIN_CUTOFF, train_end=metrics["train_end"],
        live=metrics["live"],
        weight_history=[dict(year=h["year"], weights=h["weights"]) for h in metrics["walk_forward"]["weight_history"]],
        bands=[dict(name=n, lo=lo, hi=min(hi, 1.0)) for lo, hi, n in risk.BANDS],
        windows=cfg.WINDOWS, filter=cfg.FILTER, search=dict(tc=cfg.TC_SEARCH, m=cfg.M_SEARCH, w=cfg.W_SEARCH),
        bsadf_cv=dict(cv90=explosive.CV90, cv95=explosive.CV95, cv99=explosive.CV99),
        label_rule=dict(runup_sigmas=cfg.RUNUP_SIGMAS, crash_sigmas=cfg.CRASH_SIGMAS,
                        runup_weeks=cfg.RUNUP_LOOKBACK, crash_weeks=cfg.CRASH_HORIZON,
                        positive_weeks=cfg.POSITIVE_ZONE, grey_before=cfg.GREY_BEFORE,
                        grey_after=cfg.GREY_AFTER, embargo_weeks=cfg.CV_EMBARGO_WEEKS),
        eras=[e[0] for e in cfg.CV_ERAS],
        project=dict(
            series_total=len(cfg.SERIES), series_panel=len(cfg.PANEL_IDS), series_monitor=len(cfg.MONITOR_IDS),
            snapshots=int(len(scores)), panel_snapshots=int(len(panel_rows)),
            calibrations=int(scores["n_windows"].sum()),
            atlas_episodes=len(atlas["episodes"]), atlas_counts=atlas["counts"],
            model_episodes=n_model, atlas_year_min=atlas["year_min"], atlas_year_max=atlas["year_max"],
            papers=lit["n_papers"], families=lit["n_families"], indicators=len(indicators.INDICATORS),
            features=len(model.FEATURES),
            data_start=str(min(load_weekly(s).index[0] for s in cfg.PANEL_IDS).date()),
        ),
        headline=head, monitor=monitor,
        indicators=[dict(i, papers=next(f["papers"] for f in lit["families"] if f["key"] == i["family"]))
                    for i in indicators.INDICATORS],
        feature_labels=indicators.FEATURE_LABELS, feature_group=indicators.FEATURE_GROUP,
        feature_sign=indicators.SIGN,
        weights={w["key"]: w["weight"] for w in metrics["weights"]},
        scorecard=dict(
            roc_auc=metrics["cv"]["overall"]["roc_auc"],
            balanced_accuracy=metrics["cv"]["overall"]["balanced_accuracy"],
            episodes=metrics["episodes"]["n"], detected=metrics["episodes"]["detected"],
            case_specificity=metrics["cv"]["case"]["specificity"],
            case_sensitivity=metrics["cv"]["case"]["sensitivity"],
            precision=metrics["cv"]["overall"]["precision"], base_rate=metrics["cv"]["overall"]["base_rate"],
            wf_auc=metrics["walk_forward"]["overall"]["roc_auc"],
        ),
        series=[dict(id=s, name=cfg.SERIES[s].name, region=cfg.SERIES[s].region, asset=cfg.SERIES[s].asset,
                     monitor=cfg.SERIES[s].monitor, note=cfg.SERIES[s].note) for s in cfg.MONITOR_IDS + LAB_EXTRA],
        sources=[dict(id=s.id, name=s.name, locator=s.locator, source=s.source, note=s.note)
                 for s in cfg.SERIES.values()],
        splices=cfg.SPLICES,
    )
    _write("summary.json", summary)
    if verbose:
        total = sum(p.stat().st_size for p in cfg.WEB_DATA.rglob("*.json"))
        print(f"  wrote {len(list(cfg.WEB_DATA.rglob('*.json')))} files, {total / 1e6:.1f} MB to {cfg.WEB_DATA}")
    return summary
