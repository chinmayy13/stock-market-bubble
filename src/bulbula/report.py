"""Markdown summary of the stored results.

``bulbula report`` prints it and ``bulbula report --write`` puts it into
README.md between the two markers, so the README's numbers are always the ones
in ``artifacts/metrics.json`` and never typed by hand.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import config as cfg
from . import model
from .indicators import INDICATORS

START, END = "<!-- results:start -->", "<!-- results:end -->"
README = cfg.ROOT / "README.md"
RISK_JSON = cfg.WEB_DATA / "risk.json"
STRATEGIES = [("overlay", "Bubble-score overlay"), ("hold", "Buy and hold"),
              ("trend", "40-week trend rule"), ("static", "Fixed mix at the overlay's average exposure")]


def _pct(x: float, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}%"


def _row(*cells) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _table(header: list[str], rows: list[list], right_from: int = 1) -> list[str]:
    align = [":--" if i < right_from else "--:" for i in range(len(header))]
    return [_row(*header), _row(*align), *[_row(*r) for r in rows]]


def _test_row(name: str, m: dict, case: dict, detected: str, ci: dict | None = None) -> list:
    auc, ba = f"{m['roc_auc']:.2f}", _pct(m["balanced_accuracy"])
    if ci:
        auc += f" ({ci['roc_auc'][0]:.2f} to {ci['roc_auc'][1]:.2f})"
        ba += f" ({_pct(ci['balanced_accuracy'][0])} to {_pct(ci['balanced_accuracy'][1])})"
    flagged = f"{case['fp']} of {case['normal_cases']} ({_pct(case['fp'] / case['normal_cases'])})"
    return [name, f"{m['n']:,}", auc, ba, _pct(m["sensitivity"]), _pct(m["specificity"]), detected, flagged]


def results_markdown(metrics: dict | None = None, risk: dict | None = None) -> str:
    m = metrics or model.load_metrics()
    if risk is None and RISK_JSON.exists():
        risk = json.loads(RISK_JSON.read_text())
    cv, wf, ho = m["cv"], m["walk_forward"], m["holdout"]
    o, ep = cv["overall"], m["episodes"]
    out: list[str] = []

    out += [f"Development sample: {m['train_rows']:,} weekly snapshots of {m['train_series']} markets, "
            f"{m['train_start']} to {m['train_end']}; {m['train_positives']} of them ({_pct(o['base_rate'], 1)}) "
            f"are pre-crash weeks, belonging to {m['train_episodes']} bubbles. The alarm line is fixed at "
            f"{m['threshold']:g}.", ""]

    out += _table(
        ["Out-of-sample test", "Weeks", "ROC AUC", "Balanced accuracy", "Sensitivity", "Specificity",
         "Bubbles flagged before the peak", "Normal half-years flagged"],
        [_test_row(f"Era-blocked cross-validation ({len(cv['per_era'])} eras, {m['label_horizon_weeks']}-week embargo)",
                   o, cv["case"], f"{ep['detected']} of {ep['n']}", o.get("ci")),
         _test_row(f"Walk-forward from {wf['start'][:4]} ({wf['refits']} refits)", wf["overall"], wf["overall"]["case"],
                   f"{wf['episodes']['detected']} of {wf['episodes']['n']}"),
         _test_row(f"Holdout {ho['first'][:7]} to {ho['end'][:7]} (model frozen with what was knowable on {m['knowable_on']})",
                   ho["metrics"], ho["case"], f"{ho['case']['tp']} of {ho['case']['bubble_cases']}")])
    out += ["", f"Brackets are 95% intervals from {o['ci']['n_boot']:,} bootstrap resamples of whole (market, era) blocks. "
            f"A bubble counts as flagged when at least {cv['case']['min_alarms']} snapshots in its final "
            f"{cv['case']['weeks']} weeks are above the alarm line; a normal half-year is judged by the same rule. "
            f"Raw accuracy is {_pct(o['accuracy'], 1)} by week and {_pct(cv['case']['accuracy'], 1)} by half-year, "
            f"and is not a useful figure here: never raising an alarm would score {_pct(1 - o['base_rate'])}.", ""]

    out += ["**Against simpler and fancier models** (same cross-validation folds)", ""]
    out += _table(["Model", "ROC AUC", "Worst era AUC", "Balanced accuracy", "Bubbles flagged", "Half-year balanced accuracy"],
                  [[c["name"], f"{c['roc_auc']:.3f}", f"{c['era_auc_min']:.2f}", _pct(c["balanced_accuracy"], 1),
                    f"{c['episodes_detected']} of {c['episodes']}", _pct(c["case"]["balanced_accuracy"], 1)]
                   for c in m["comparison"]])
    out += [""]

    live = {w["key"]: w["weight"] for w in m["weights"]}
    frozen = {w["key"]: w["weight"] for w in m["frozen"]["weights"]}
    fits = [f["weights"] for f in cv["fold_weights"]] + [h["weights"] for h in wf["weight_history"] if h["stacked"]]
    out += ["**The seven indicators** (cross-validated AUC of each alone and of the committee without it; committee weights)", ""]
    out += _table(["Indicator", "AUC alone", "AUC without it", f"Weight now ({m['live']['refit_year']} refit)",
                   f"Weight in the frozen {m['knowable_on'][:4]} model", f"Fits giving it weight (of {len(fits)})"],
                  [[i["name"], f"{m['ablations']['alone'][i['key']]['roc_auc']:.3f}",
                    f"{m['ablations']['without'][i['key']]['roc_auc']:.3f}", f"{live.get(i['key'], 0):.2f}",
                    f"{frozen.get(i['key'], 0):.2f}", sum(1 for f in fits if (f.get(i["key"]) or 0) >= 0.005)]
                   for i in INDICATORS])
    hard, lift = cv["hard_mode"], cv["lppls_lift"]
    out += ["", f"Among weeks where the market had already rallied ({_pct(hard['share_of_weeks'])} of weeks, of which "
            f"{_pct(hard['base_rate'])} are pre-crash) the committee's AUC is {hard['roc_auc']:.2f} and the one-year "
            f"run-up alone scores {hard['benchmark_auc']:.2f}. A qualified LPPLS fit on top of an alarm moves the "
            f"share of alarm weeks that are pre-crash from {_pct(lift['alarm_only']['precision'], 1)} to "
            f"{_pct(lift['both']['precision'], 1)}, on {_pct(lift['both']['share'], 1)} of weeks.", ""]

    if risk:
        d = risk["series"][risk["default"]]
        p = risk["policy"]
        out += [f"**Risk overlay on the {d['name']}**, {d['dates'][0][:7]} to {d['dates'][-1][:7]}, walk-forward scores, "
                f"{p['cost_bps']} bp of the amount traded, cash at {_pct(risk['risk_free'], 1)} "
                f"(to {_pct(p['exposure_amber'])} equity above {p['amber']:g}, {_pct(p['exposure_red'])} above {p['red']:g}, "
                f"{p['memory_weeks']}-week memory)", ""]
        out += _table(["Strategy", "Return a year", "Volatility", "Sharpe ratio", "Worst drawdown", "Average in equities"],
                      [[name, _pct(d["stats"][k]["cagr"], 1), _pct(d["stats"][k]["vol"], 1), f"{d['stats'][k]['sharpe']:.2f}",
                        _pct(d["stats"][k]["max_drawdown"]), _pct(d["stats"][k]["avg_exposure"])] for k, name in STRATEGIES])
        ser = list(risk["series"].values())
        better = lambda k: sum(1 for s in ser if s["stats"]["overlay"][k] > s["stats"]["hold"][k])
        sens = risk["sensitivity"]
        out += ["", f"Across the {len(ser)} Indian indices the overlay had a smaller worst drawdown than buy and hold on "
                f"{better('max_drawdown')}, a higher Sharpe ratio on {better('sharpe')} and a higher return on {better('cagr')}. "
                f"Of {len(sens)} policy settings on the {d['name']}, {sum(1 for s in sens if s['beats_hold_drawdown'])} had a "
                f"smaller drawdown and {sum(1 for s in sens if s['beats_hold_sharpe'])} a higher Sharpe ratio than buy and hold. "
                f"{risk.get('note', '')}".rstrip()]
    out += ["", "**Reading these results**", ""] + [f"- {b}" for b in _reading(m, risk)]
    return "\n".join(out).rstrip() + "\n"


def _reading(m: dict, risk: dict | None) -> list[str]:
    """Plain-language conclusions, each built from the stored numbers."""
    cv, o, ep, case = m["cv"], m["cv"]["overall"], m["episodes"], m["cv"]["case"]
    alone, without = m["ablations"]["alone"], m["ablations"]["without"]
    names = {i["key"]: i["name"] for i in INDICATORS}
    bench = next(c for c in m["comparison"] if c["key"] == "benchmark")
    best = max(alone, key=lambda k: alone[k]["roc_auc"])
    fits = [f["weights"] for f in cv["fold_weights"]] + [h["weights"] for h in m["walk_forward"]["weight_history"] if h["stacked"]]
    lppls_fits = sum(1 for f in fits if (f.get("lppls") or 0) >= 0.005)
    out = [
        f"**There is no single accuracy figure.** Only {_pct(o['base_rate'], 1)} of weeks are pre-crash weeks, so raw "
        f"accuracy rewards never raising an alarm. The fair summaries are ROC AUC ({o['roc_auc']:.2f}) and balanced "
        f"accuracy ({_pct(o['balanced_accuracy'])}).",
        f"**Bubbles were caught, at the price of false alarms.** {ep['detected']} of {ep['n']} were flagged before the "
        f"peak (the first alarm came a median of {ep['median_lead_weeks']:.0f} weeks before it, out of the {case['weeks']} "
        f"weeks counted), and {_pct(case['fp'] / case['normal_cases'])} of normal half-years were flagged too. Only {_pct(case['precision'])} of flagged half-years ended in a crash. "
        f"An alarm is a reason to review risk, not a crash date.",
        f"**Most of the signal is how far and how fast prices have risen.** The one-year run-up alone scores an AUC of "
        f"{bench['roc_auc']:.2f} and {names[best].lower()} alone {alone[best]['roc_auc']:.2f}, against {o['roc_auc']:.2f} "
        f"for the full committee.",
        f"**LPPLS adds little here.** LPPLS confidence alone scores {alone['lppls']['roc_auc']:.2f}; the committee "
        f"without it scores {without['lppls']['roc_auc']:.3f} against {o['roc_auc']:.3f} with it; and {lppls_fits} of "
        f"{len(fits)} fits of the second layer give it any weight.",
    ]
    if risk:
        st = risk["series"][risk["default"]]["stats"]
        out.append(
            f"**The overlay works like insurance.** On the {risk['series'][risk['default']]['name']} it cut the worst drawdown "
            f"to {_pct(st['overlay']['max_drawdown'])} from {_pct(st['hold']['max_drawdown'])} and returned "
            f"{_pct(st['overlay']['cagr'], 1)} a year against {_pct(st['hold']['cagr'], 1)}. A plain 40-week trend rule had "
            f"a Sharpe ratio of {st['trend']['sharpe']:.2f} against the overlay's {st['overlay']['sharpe']:.2f}.")
    out.append(
        f"**The model was developed on bubbles from {m['train_start'][:4]} to {m['train_end'][:4]}.** Earlier episodes "
        f"in the atlas are reconstructions or narrative only and never enter a metric.")
    return out


def write_readme(path: Path = README) -> bool:
    """Replace the block between the markers; returns True when the file changed."""
    text = path.read_text()
    a, b = text.index(START) + len(START), text.index(END)
    new = text[:a] + "\n" + results_markdown() + text[b:]
    if new != text:
        path.write_text(new)
    return new != text


def readme_is_current(path: Path = README) -> bool:
    text = path.read_text()
    a, b = text.index(START) + len(START), text.index(END)
    return text[a:b].strip() == results_markdown().strip()
