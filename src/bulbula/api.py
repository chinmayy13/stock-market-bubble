"""HTTP API and static host for the dashboard.

Run with ``bulbula api`` (needs the ``api`` extra).  Endpoints:

* ``GET  /api/health``
* ``GET  /api/series``                     every series in the registry
* ``GET  /api/score/{series}``             live score at the latest week
* ``GET  /api/history/{series}``           walk-forward score history
* ``POST /api/fit``                        LPPLS calibration for a registry series
* ``POST /api/predict``                    score a weekly price series you supply
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__, config as cfg
from . import live
from .data.store import load_weekly
from .model import load_model, load_scores

app = FastAPI(title="Bulbula", version=__version__,
              description="LPPLS and machine-learning early warning for stock market bubbles.")


class FitRequest(BaseModel):
    series: str = "nifty50"
    end: str | None = Field(None, description="Last date to use, YYYY-MM-DD. Defaults to the latest week.")
    weeks: int | None = Field(None, ge=30, le=520, description="Single window length; omit for the 13 nested windows.")


class PredictRequest(BaseModel):
    closes: list[float] = Field(..., description="Weekly closing prices, oldest first (more than 156).")
    end: str | None = Field(None, description="Date of the last close, YYYY-MM-DD (optional).")


@lru_cache(maxsize=1)
def _bundle() -> dict:
    return load_model()


@lru_cache(maxsize=1)
def _scores() -> pd.DataFrame:
    return load_scores()


def _series(series_id: str) -> pd.Series:
    if series_id not in cfg.SERIES:
        raise HTTPException(404, f"unknown series '{series_id}'")
    return load_weekly(series_id)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "trained_through": _bundle()["trained_through"]}


@app.get("/api/series")
def series() -> list[dict]:
    out = []
    for s in cfg.SERIES.values():
        w = load_weekly(s.id)
        out.append(dict(id=s.id, name=s.name, region=s.region, asset=s.asset, panel=s.panel,
                        monitor=s.monitor, start=str(w.index[0].date()), end=str(w.index[-1].date())))
    return out


@app.get("/api/score/{series_id}")
def score(series_id: str) -> dict:
    return dict(series=series_id, **live.score_series(_series(series_id), _bundle()))


@app.get("/api/history/{series_id}")
def history(series_id: str) -> dict:
    _series(series_id)
    g = _scores()
    g = g[(g["series"] == series_id) & g["score"].notna()]
    return dict(series=series_id, dates=[str(d.date()) for d in g["date"]],
                score=[round(float(v), 4) for v in g["score"]],
                price=[float(v) for v in g["price"]])


@app.post("/api/fit")
def fit(req: FitRequest) -> dict:
    return dict(series=req.series, **live.fit_report(_series(req.series), req.end, req.weeks))


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict:
    if len(req.closes) <= cfg.MIN_HISTORY:
        raise HTTPException(422, f"send more than {cfg.MIN_HISTORY} weekly closes")
    if min(req.closes) <= 0:
        raise HTTPException(422, "closes must be positive")
    end = pd.Timestamp(req.end) if req.end else pd.Timestamp.today().normalize()
    idx = pd.date_range(end=end, periods=len(req.closes), freq="W-FRI")
    return live.score_series(pd.Series(req.closes, index=idx, name="custom"), _bundle())


_web = cfg.ROOT / "web"
if _web.exists():
    app.mount("/", StaticFiles(directory=_web, html=True), name="web")
