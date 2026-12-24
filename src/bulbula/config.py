"""Central configuration: paths, the series registry and every modelling constant.

Everything that shapes a result (window grid, filter bounds, label thresholds,
cross-validation eras) lives here so a reviewer can audit the assumptions in
one place.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
CATALOGUE = DATA / "catalogue"
ARTIFACTS = ROOT / "artifacts"
WEB_DATA = ROOT / "web" / "data"

SEED = 20211231

# --------------------------------------------------------------------------- #
# Series registry
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Series:
    id: str
    name: str
    region: str            # "India", "USA", "Global"
    asset: str             # "Equity index", "Sector index", "Commodity", "Crypto"
    source: str            # key understood by bulbula.data.sources
    locator: str           # URL or dataset symbol
    panel: bool = True     # used to build the model panel
    monitor: bool = False  # shown on the India monitor
    note: str = ""


HF = "hf_candles"
GH = "github_csv"

SERIES: dict[str, Series] = {s.id: s for s in [
    # ---- India (NSE). Daily candles, weekly-resampled. ----------------------
    Series("nifty50", "Nifty 50", "India", "Equity index", HF, "NIFTY", monitor=True),
    Series("niftyjr", "Nifty Next 50", "India", "Equity index", HF, "NIFTYJR", monitor=True),
    Series("nifty500", "Nifty 500", "India", "Equity index", HF, "NIFTY500", panel=False, monitor=True,
           note="Near-duplicate of Nifty 50; monitored, not trained on."),
    Series("niftymidcap", "Nifty Midcap 100", "India", "Equity index", HF, "NIFTYMIDCAP", monitor=True),
    Series("banknifty", "Nifty Bank", "India", "Sector index", HF, "BANKNIFTY", monitor=True),
    Series("niftyit", "Nifty IT", "India", "Sector index", HF, "NIFTYIT", monitor=True),
    Series("niftyrealty", "Nifty Realty", "India", "Sector index", HF, "NIFTYREALTY", monitor=True),
    Series("niftypsubank", "Nifty PSU Bank", "India", "Sector index", HF, "NIFTYPSUBANK", monitor=True),
    Series("niftypharma", "Nifty Pharma", "India", "Sector index", HF, "NIFTYPHARMA", monitor=True),
    Series("niftymetal", "Nifty Metal", "India", "Sector index", HF, "NIFTYMETAL", monitor=True),
    Series("niftyfmcg", "Nifty FMCG", "India", "Sector index", HF, "NIFTYFMCG", monitor=True),
    Series("niftyauto", "Nifty Auto", "India", "Sector index", HF, "NIFTYAUTO", monitor=True),
    Series("indiavix", "India VIX", "India", "Volatility index", HF, "INDIAVIX", panel=False,
           note="Context only."),
    # ---- United States ------------------------------------------------------
    Series("djia", "Dow Jones Industrial Average", "USA", "Equity index", GH,
           "https://raw.githubusercontent.com/fja05680/dow-sp500-100-years/master/DJA.csv",
           note="Daily closes 1885-2019 (MeasuringWorth via fja05680/dow-sp500-100-years)."),
    Series("sp500", "S&P 500", "USA", "Equity index", GH,
           "https://raw.githubusercontent.com/fja05680/dow-sp500-100-years/master/SP500.csv",
           panel=False, note="Daily 1927-2019. Overlaps DJIA, so atlas only."),
    Series("spcomp", "S&P Composite (Shiller, monthly)", "USA", "Equity index", GH,
           "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv",
           panel=False, note="Monthly 1871+, with CAPE. Context only."),
    # ---- Global -------------------------------------------------------------
    Series("wti", "WTI crude oil", "Global", "Commodity", GH,
           "https://raw.githubusercontent.com/datasets/oil-prices/main/data/wti-daily.csv"),
    Series("btc", "Bitcoin (USD)", "Global", "Crypto", GH,
           "https://raw.githubusercontent.com/coinmetrics/data/master/csv/btc.csv"),
    Series("gold", "Gold (USD, monthly)", "Global", "Commodity", GH,
           "https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv",
           panel=False, note="Monthly 1833+. Atlas only."),
]}

# Known level breaks in the vendor files.  A factor rescales all earlier history;
# ``None`` means "assume a flat return on the break day" (the true return is
# unknown because the break hides it).
SPLICES: dict[str, list[tuple[str, float | None]]] = {
    "niftyit": [("2004-05-28", 0.1)],      # NSE cut the index base from 1000 to 100
    "niftymetal": [("2006-11-21", None)],  # +32% level shift in the back-filled history
}

PANEL_IDS = [s.id for s in SERIES.values() if s.panel]
MONITOR_IDS = [s.id for s in SERIES.values() if s.monitor]

# --------------------------------------------------------------------------- #
# LPPLS calibration
# --------------------------------------------------------------------------- #
WEEKS_PER_YEAR = 52

# Nested estimation windows that all end at the analysis date t2 (weeks).
WINDOWS = list(range(52, 209, 13))          # 1 to 4 years, quarterly steps
SHORT_WINDOWS = [w for w in WINDOWS if w <= 104]
LONG_WINDOWS = [w for w in WINDOWS if w > 104]

# Search space for the three nonlinear parameters, relative to window length dt.
TC_SEARCH = (-0.20, 0.20)   # tc in [t2 - 0.2 dt, t2 + 0.2 dt]
M_SEARCH = (0.0, 2.0)
W_SEARCH = (1.0, 50.0)

# Qualification filters, Sornette et al. (2015), "early warning" set.
FILTER = dict(
    m=(0.01, 1.2),
    omega=(2.0, 25.0),
    tc=(-0.05, 0.10),       # tc in [t2 - 0.05 dt, t2 + 0.1 dt]
    min_oscillations=2.5,
    min_damping=0.8,
    min_r2=0.90,            # the fit must explain at least 90% of log-price variance
)

DE_POP = 40
DE_GENERATIONS = 45

# --------------------------------------------------------------------------- #
# Panel and labels
# --------------------------------------------------------------------------- #
EVAL_STEP = 2               # weeks between feature snapshots
MIN_HISTORY = 156           # weeks of history before the first snapshot

# A peak is a bubble peak when a volatility-scaled run-up is followed by a
# volatility-scaled crash.  sigma is the series' long-run annualised volatility.
RUNUP_SIGMAS = 2.5          # log run-up >= 2.5 sigma within RUNUP_LOOKBACK
CRASH_SIGMAS = 1.5          # log drawdown >= 1.5 sigma within CRASH_HORIZON
RUNUP_LOOKBACK = 156        # weeks
CRASH_HORIZON = 78          # weeks
PEAK_LEFT, PEAK_RIGHT = 104, 52   # weeks in which the peak must be the maximum

POSITIVE_ZONE = 26          # final 26 weeks before the peak are labelled 1
GREY_BEFORE = 52            # weeks 27-52 before the peak are excluded
GREY_AFTER = 13             # first 13 weeks after the peak are excluded

TRAIN_CUTOFF = "2021-12-31"  # the final model may use nothing that was not knowable on this date:
                             # prices up to it, and labels only for weeks settled by then
                             # (CV_EMBARGO_WEEKS earlier).  Weeks after it are the holdout.

# Calendar eras for purged, era-blocked cross-validation.  Every series is cut
# at the same dates, so one global event can never straddle train and test.
CV_ERAS = [
    ("1885-1914", "1885-01-01", "1914-12-31"),
    ("1915-1945", "1915-01-01", "1945-12-31"),
    ("1946-1979", "1946-01-01", "1979-12-31"),
    ("1980-1994", "1980-01-01", "1994-12-31"),
    ("1995-2003", "1995-01-01", "2003-12-31"),
    ("2004-2011", "2004-01-01", "2011-12-31"),
    ("2012-2019", "2012-01-01", "2019-12-31"),
]
# A row's label is only certain once the peak it might precede (up to 52 weeks
# ahead) has had its own 78-week crash horizon, hence a 130-week embargo.
CV_EMBARGO_WEEKS = GREY_BEFORE + CRASH_HORIZON

# --------------------------------------------------------------------------- #
# Risk overlay
# --------------------------------------------------------------------------- #
RISK_FREE = 0.065           # assumed INR cash yield, annual (stated assumption)
COST_BPS = 10               # one-way transaction cost on turnover
