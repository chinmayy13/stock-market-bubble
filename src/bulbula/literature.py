"""Meta-analysis of the bubble literature and selection of the seven indicators.

``data/catalogue/literature.csv`` codes each paper by the bubble precursors
("families") it proposes, tests or documents.  This module turns that table
into an evidence ranking:

* support count and share of papers per family,
* an evidence weight that discounts theory relative to empirical tests and
  down-weights papers from one research school so a prolific group cannot win
  on volume alone,
* a paper-level bootstrap for confidence intervals and rank stability, and
* a Jaccard co-occurrence matrix showing which precursors are studied together.

The seven model indicators are the seven best-supported families that can be
measured from price history alone, which is the only data that exists for
every episode back to the nineteenth century.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg

LIT_PATH = cfg.CATALOGUE / "literature.csv"

FAMILIES = {
    "superexp": dict(name="Super-exponential growth", observable=True,
                     note="Price grows faster than exponentially toward a finite-time singularity."),
    "logperiodic": dict(name="Log-periodic oscillations", observable=True,
                        note="Corrections recur at geometrically shrinking intervals."),
    "valuation": dict(name="Stretch from fundamentals or trend", observable=True,
                      note="Price far above dividends, earnings or its own long-run trend. "
                           "Measured here as distance from trend, the price-only proxy."),
    "feedback": dict(name="Positive feedback and herding", observable=True,
                     note="Extrapolative buying makes returns persistent."),
    "explosive": dict(name="Explosive unit root", observable=True,
                      note="Log-price leaves the random-walk regime (right-tailed ADF tests)."),
    "volatility": dict(name="Volatility dynamics", observable=True,
                       note="Volatility shifts regime as a bubble matures."),
    "runup": dict(name="Run-up and acceleration", observable=True,
                  note="Size and convexity of the preceding rally."),
    "skew": dict(name="Negative skewness", observable=True,
                 note="Crash asymmetry builds after high-volume rallies."),
    "turnover": dict(name="Turnover surge", observable=False,
                     note="Trading volume and share turnover spike. Needs volume data."),
    "constraints": dict(name="Short-sale and arbitrage limits", observable=False,
                        note="Lock-ups, thin floats and synchronisation risk keep prices high."),
    "credit": dict(name="Credit and leverage growth", observable=False,
                   note="Bank credit and margin debt expand ahead of the worst crashes."),
    "monetary": dict(name="Easy money", observable=False,
                     note="Loose liquidity and low rates."),
    "issuance": dict(name="Equity issuance wave", observable=False,
                     note="Share of equity in new issues and IPO volume rise near peaks."),
}

KIND_WEIGHT = {"empirical": 1.0, "method": 0.75, "review": 0.75, "history": 0.75, "theory": 0.5}
N_SELECT = 7


def load() -> pd.DataFrame:
    df = pd.read_csv(LIT_PATH)
    df["families"] = df["families"].str.split(";")
    return df


def incidence(df: pd.DataFrame) -> pd.DataFrame:
    """Paper x family 0/1 matrix."""
    mat = pd.DataFrame(0, index=df["id"], columns=list(FAMILIES))
    for pid, fams in zip(df["id"], df["families"]):
        mat.loc[pid, fams] = 1
    return mat


def _weights(df: pd.DataFrame) -> np.ndarray:
    """Evidence weight per paper: kind weight / sqrt(papers from the same school)."""
    school_n = df["school"].map(df["school"].value_counts())
    return df["kind"].map(KIND_WEIGHT).to_numpy() / np.sqrt(school_n.to_numpy())


def analyse(n_boot: int = 4000, seed: int = cfg.SEED) -> dict:
    df = load()
    X = incidence(df).to_numpy()
    w = _weights(df)
    fams = list(FAMILIES)
    n = len(df)

    count = X.sum(0)
    share = count / n
    score = (X * w[:, None]).sum(0)
    score = score / score.max()

    rng = np.random.default_rng(seed)
    boot_share = np.empty((n_boot, len(fams)))
    boot_rank = np.empty((n_boot, len(fams)))
    obs = np.array([FAMILIES[f]["observable"] for f in fams])
    selected_freq = np.zeros(len(fams))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        xb, wb = X[idx], w[idx]
        boot_share[b] = xb.mean(0)
        sb = (xb * wb[:, None]).sum(0)
        order = np.argsort(-sb, kind="stable")
        ranks = np.empty(len(fams)); ranks[order] = np.arange(1, len(fams) + 1)
        boot_rank[b] = ranks
        sb_obs = np.where(obs, sb, -1.0)
        selected_freq[np.argsort(-sb_obs, kind="stable")[:N_SELECT]] += 1
    selected_freq /= n_boot

    order = np.argsort(-score, kind="stable")
    rank = np.empty(len(fams), dtype=int); rank[order] = np.arange(1, len(fams) + 1)
    obs_order = [i for i in order if obs[i]]
    chosen = set(obs_order[:N_SELECT])

    inter = X.T @ X
    union = count[:, None] + count[None, :] - inter
    jaccard = np.where(union > 0, inter / np.maximum(union, 1), 0.0)

    families = []
    for i, f in enumerate(fams):
        families.append(dict(
            key=f, name=FAMILIES[f]["name"], note=FAMILIES[f]["note"],
            observable=bool(obs[i]), selected=i in chosen,
            papers=int(count[i]), share=float(share[i]),
            share_lo=float(np.quantile(boot_share[:, i], 0.025)),
            share_hi=float(np.quantile(boot_share[:, i], 0.975)),
            score=float(score[i]), rank=int(rank[i]),
            rank_lo=int(np.quantile(boot_rank[:, i], 0.025)),
            rank_hi=int(np.quantile(boot_rank[:, i], 0.975)),
            selection_stability=float(selected_freq[i]) if obs[i] else None,
        ))
    families.sort(key=lambda d: d["rank"])

    papers = [dict(id=r.id, authors=r.authors, year=int(r.year), title=r.title, venue=r.venue,
                   kind=r.kind, school=r.school, families=list(r.families), weight=float(wt))
              for r, wt in zip(df.itertuples(), w)]
    return dict(
        n_papers=n, year_min=int(df["year"].min()), year_max=int(df["year"].max()),
        n_families=len(fams), n_selected=N_SELECT,
        kinds=df["kind"].value_counts().to_dict(),
        schools=df["school"].value_counts().to_dict(),
        families=families, papers=papers,
        jaccard=dict(keys=fams, matrix=np.round(jaccard, 3).tolist()),
        selected=[f["key"] for f in families if f["selected"]],
    )


def papers_for(family: str) -> list[str]:
    df = load()
    return [f"{r.authors} ({r.year})" for r in df.itertuples() if family in r.families]
