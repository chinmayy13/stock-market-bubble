"""Command line entry point: ``bulbula <command>``.

    bulbula fetch      download every price series into data/raw
    bulbula build      compute features, LPPLS calibrations and labels
    bulbula train      cross-validate, walk-forward score and fit the final model
    bulbula export     write the JSON the dashboard reads
    bulbula run        build + train + export
    bulbula status     one line per monitored index
    bulbula score ID   live score for one series, straight from prices
    bulbula fit ID     LPPLS calibration of one series
    bulbula papers     the literature study behind the seven indicators
    bulbula report     the results as a markdown table (--write puts it in README.md)
    bulbula serve      static dashboard on http://localhost:8000
    bulbula api        dashboard plus the JSON API (needs the "api" extra)
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import sys
import time

from . import __version__, config as cfg


def _fetch(args) -> None:
    from .data import sources
    sources.fetch_all(only=args.only or None, force=args.force)


def _build(args) -> None:
    from . import features
    t = time.time()
    panel = features.build_panel(series_ids=args.only or None, n_jobs=args.jobs)
    print(f"panel: {len(panel):,} snapshots, {int(panel['n_windows'].sum()):,} LPPLS calibrations "
          f"in {time.time() - t:.0f}s")


def _train(args) -> None:
    from . import features, model
    t = time.time()
    report = model.train(features.load_panel(), with_ablations=not args.fast)
    cv, ep = report["cv"]["overall"], report["episodes"]
    print(f"\nweek level   AUC {cv['roc_auc']:.3f}   balanced accuracy {cv['balanced_accuracy']:.3f}   "
          f"sensitivity {cv['sensitivity']:.3f}   specificity {cv['specificity']:.3f}")
    print(f"episode level   {ep['detected']} of {ep['n']} bubbles flagged before the peak")
    print(f"done in {time.time() - t:.0f}s -> {model.METRICS_PATH}")


def _export(args) -> None:
    from . import export
    export.export_all()


def _run(args) -> None:
    _build(args)
    _train(args)
    _export(args)


def _status(args) -> None:
    from . import model
    from .live import state_of
    scores = model.load_scores()
    print(f"{'index':<20}{'week':<12}{'close':>12}{'score':>8}  {'state':<9}{'LPPLS conf':>11}")
    for sid in cfg.MONITOR_IDS:
        g = scores[(scores["series"] == sid) & scores["score"].notna()]
        if g.empty:
            continue
        r = g.iloc[-1]
        print(f"{cfg.SERIES[sid].name:<20}{str(r['date'].date()):<12}{r['price']:>12,.1f}"
              f"{r['score']:>8.2f}  {state_of(float(r['score'])):<9}{r['lppls_conf']:>11.2f}")


def _score(args) -> None:
    from . import live
    from .data.store import load_weekly
    w = load_weekly(args.series)
    if args.end:
        w = w.loc[:args.end]
    out = live.score_series(w)
    if args.json:
        print(json.dumps(out, indent=1))
        return
    lp = out["lppls"]
    print(f"{cfg.SERIES[args.series].name}  {out['date']}  close {out['price']:,.1f}")
    print(f"bubble score {out['score']:.3f}  ({out['state']})")
    print("indicator votes: " + ", ".join(f"{k} {v:.2f}" for k, v in out["votes"].items()))
    print(f"LPPLS confidence {lp['confidence']:.2f} ({lp['qualified_windows']} of {lp['windows']} windows qualify)")
    if lp["tc_weeks"]:
        q = lp["tc_weeks"]
        print(f"critical time: {q['q50']:+.0f} weeks from now (20-80% range {q['q20']:+.0f} to {q['q80']:+.0f})")


def _fit(args) -> None:
    from . import live
    from .data.store import load_weekly
    out = live.fit_report(load_weekly(args.series), args.end, args.weeks)
    if args.json:
        print(json.dumps(out, indent=1))
        return
    print(f"{cfg.SERIES[args.series].name}  windows ending {out['end']}   "
          f"LPPLS confidence {out['confidence']:.2f}")
    print(f"{'weeks':>6}{'tc (wk)':>9}{'m':>7}{'omega':>8}{'R2':>7}{'osc':>6}{'damp':>7}  qualified")
    for r in out["fits"]:
        print(f"{r['window']:>6}{r['tc_weeks']:>9.1f}{r['m']:>7.2f}{r['w']:>8.2f}{r['r2']:>7.3f}"
              f"{r['oscillations']:>6.1f}{r['damping']:>7.2f}  {'yes' if r['qualified'] == 1 else '-'}")


def _papers(args) -> None:
    from . import literature
    out = literature.analyse()
    print(f"{out['n_papers']} papers, {out['n_families']} signal families; "
          f"the {literature.N_SELECT} price-observable families with the most independent support:\n")
    print(f"{'family':<40}{'papers':>7}{'share':>8}{'95% CI':>13}{'weight':>8}{'kept in':>9}")
    for f in out["families"]:
        mark = "*" if f["selected"] else " "
        ci = f"{f['share_lo']:.2f}-{f['share_hi']:.2f}"
        kept = f"{f['selection_stability']:.0%}" if f["selection_stability"] is not None else "n/a"
        print(f"{mark} {f['name'][:37]:<38}{f['papers']:>7}{f['share']:>8.2f}{ci:>13}{f['score']:>8.2f}{kept:>9}")
    print("\n* selected. 'kept in' = share of 4,000 paper-bootstrap resamples that select the family;")
    print("  n/a = not observable from prices alone, so not eligible.")


def _report(args) -> None:
    from . import report
    if args.write:
        changed = report.write_readme()
        print(f"{report.README}: {'updated' if changed else 'already current'}")
    else:
        print(report.results_markdown(), end="")


def _shown(host: str) -> str:
    return "localhost" if host in ("127.0.0.1", "localhost", "::1") else host


def _serve(args) -> None:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(cfg.ROOT / "web"))
    with http.server.ThreadingHTTPServer((args.host, args.port), handler) as srv:
        print(f"dashboard on http://{_shown(args.host)}:{args.port}  (Ctrl+C to stop)")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass


def _api(args) -> None:
    try:
        import uvicorn
    except ImportError:
        sys.exit('install the API extra first:  pip install -e ".[api]"')
    uvicorn.run("bulbula.api:app", host=args.host, port=args.port)


def _missing(err: FileNotFoundError) -> str:
    """One line for a missing input: what is absent and which command produces it."""
    text = str(err)
    if "`bulbula" in text:                                   # the message already names the command
        return text
    name = str(err.filename or text)
    step = ("train" if "artifacts" in name else "build" if "processed" in name
            else "export" if "web" in name else "fetch")
    return f"{name} is missing - run `bulbula {step}` first"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="bulbula", description=__doc__.split("\n")[0])
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("fetch", help="download price data")
    s.add_argument("--only", nargs="*", help="series ids")
    s.add_argument("--force", action="store_true", help="re-download files that already exist")
    s.set_defaults(fn=_fetch)

    for name, fn, text in (("build", _build, "features, LPPLS calibrations, labels"),
                           ("run", _run, "build + train + export")):
        s = sub.add_parser(name, help=text)
        s.add_argument("--only", nargs="*", help="series ids")
        s.add_argument("--jobs", type=int, default=4)
        s.add_argument("--fast", action="store_true", help="skip the indicator ablations")
        s.set_defaults(fn=fn)

    s = sub.add_parser("train", help="cross-validate and fit the model")
    s.add_argument("--fast", action="store_true", help="skip the indicator ablations")
    s.set_defaults(fn=_train)

    sub.add_parser("export", help="write dashboard JSON").set_defaults(fn=_export)
    sub.add_parser("status", help="latest score per monitored index").set_defaults(fn=_status)
    sub.add_parser("papers", help="literature study summary").set_defaults(fn=_papers)
    s = sub.add_parser("report", help="results as markdown")
    s.add_argument("--write", action="store_true", help="update the results block in README.md")
    s.set_defaults(fn=_report)

    s = sub.add_parser("score", help="live score from prices")
    s.add_argument("series", choices=sorted(cfg.SERIES))
    s.add_argument("--end", help="score as of this date (YYYY-MM-DD)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=_score)

    s = sub.add_parser("fit", help="LPPLS calibration")
    s.add_argument("series", choices=sorted(cfg.SERIES))
    s.add_argument("--end", help="last date to use (YYYY-MM-DD)")
    s.add_argument("--weeks", type=int, help="single window length")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=_fit)

    for name, fn, text in (("serve", _serve, "static dashboard"), ("api", _api, "dashboard + JSON API")):
        s = sub.add_parser(name, help=text)
        s.add_argument("--port", type=int, default=8000)
        s.add_argument("--host", default="127.0.0.1",
                       help="interface to listen on (default: this machine only; 0.0.0.0 opens it to the network)")
        s.set_defaults(fn=fn)

    args = p.parse_args(argv)
    try:
        args.fn(args)
        sys.stdout.flush()
    except FileNotFoundError as err:
        sys.exit(f"bulbula: {_missing(err)}")
    except BrokenPipeError:
        # the reader went away, as in `bulbula status | head`: stop without a traceback
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except (OSError, ValueError):
            pass
        sys.exit(1)


if __name__ == "__main__":
    main()
