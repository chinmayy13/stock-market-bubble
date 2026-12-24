# Bulbula (बुलबुला)

An early-warning system for stock market bubbles, built for Indian equity indices.
*Bulbula* is Hindi for bubble.

**Live dashboard:** [Indian stock market bubble monitor](https://chinmayy13.github.io/stock-market-bubble/)

Each week it reads the price history of twelve NSE indices, calibrates the
log-periodic power law singularity (LPPLS) model on thirteen nested windows,
computes six other price-based warning signs, and turns the seven into one
score between 0 and 1. A risk overlay turns the score into a position size, and
a dashboard lets you rewind the whole thing to any week since 1994.

![The monitor, rewound to nine weeks before the January 2008 peak](docs/img/monitor.png)

It is a research project. In cross-validation it ranked a pre-crash week above
a normal week 83% of the time and flagged 37 of 39 historical bubbles before
their peak. It also raised an alarm in 40% of normal half-years, and most of
its signal comes from two plain measures of how far and how fast prices have
risen; the LPPLS-based indicators add little on top of those. The full numbers
are in [Results](#results). Nothing here is investment advice.

## Components

| Part | What it does | Where |
| :-- | :-- | :-- |
| LPPLS engine | Filimonov-Sornette linearisation, batched differential evolution, 13 nested windows per week, qualification filters, LPPLS confidence | `src/bulbula/lppls.py` |
| Explosive-root test | Backward sup-ADF statistic (Phillips, Shi and Yu) | `src/bulbula/explosive.py` |
| Bubble labels | A volatility-scaled rule that finds bubble peaks in real prices | `src/bulbula/labels.py` |
| Seven indicators | 21 point-in-time features in seven groups, each with a direction fixed by theory | `src/bulbula/indicators.py` |
| Literature study | 61 papers coded by the warning signs they support, weighted and bootstrapped to choose the seven | `src/bulbula/literature.py`, `data/catalogue/literature.csv` |
| Bubble atlas | 62 episodes from 1720 to 2024 in four evidence tiers | `data/catalogue/bubbles.json`, `src/bulbula/export.py` |
| Model | A two-level committee of sign-constrained logistic models (scikit-learn estimators) | `src/bulbula/model.py` |
| Evaluation | Era-blocked purged cross-validation, walk-forward refits, a frozen holdout, block-bootstrap intervals, ablations | `src/bulbula/model.py` |
| Risk | Score-driven exposure overlay, benchmarks, value at risk, crash stress test | `src/bulbula/risk.py` |
| Dashboard | Seven views, no build step, LPPLS calibration running live in the browser | `web/` |
| Interfaces | Command line and a small JSON API | `src/bulbula/cli.py`, `src/bulbula/api.py` |

## Results

Everything below is out of sample. The block is generated from
`artifacts/metrics.json` by `bulbula report --write`; a test fails if it goes stale.

<!-- results:start -->
Development sample: 8,324 weekly snapshots of 14 markets, 1888-05-11 to 2019-07-05; 519 of them (6.2%) are pre-crash weeks, belonging to 39 bubbles. The alarm line is fixed at 0.5.

| Out-of-sample test | Weeks | ROC AUC | Balanced accuracy | Sensitivity | Specificity | Bubbles flagged before the peak | Normal half-years flagged |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Era-blocked cross-validation (7 eras, 130-week embargo) | 8,324 | 0.83 (0.77 to 0.88) | 76% (70% to 82%) | 79% | 74% | 37 of 39 | 242 of 605 (40%) |
| Walk-forward from 1912 (57 refits) | 9,394 | 0.80 | 75% | 80% | 71% | 37 of 39 | 304 of 689 (44%) |
| Holdout 2022-01 to 2024-09 (model frozen with what was knowable on 2021-12-31) | 813 | 0.74 | 77% | 96% | 59% | 2 of 2 | 39 of 62 (63%) |

Brackets are 95% intervals from 1,000 bootstrap resamples of whole (market, era) blocks. A bubble counts as flagged when at least 2 snapshots in its final 26 weeks are above the alarm line; a normal half-year is judged by the same rule. Raw accuracy is 74.4% by week and 62.1% by half-year, and is not a useful figure here: never raising an alarm would score 94%.

**Against simpler and fancier models** (same cross-validation folds)

| Model | ROC AUC | Worst era AUC | Balanced accuracy | Bubbles flagged | Half-year balanced accuracy |
| :-- | --: | --: | --: | --: | --: |
| Stacked committee of seven indicator models (the model) | 0.827 | 0.69 | 76.5% | 37 of 39 | 77.4% |
| Equal-weight committee (no meta-learner) | 0.820 | 0.71 | 75.2% | 37 of 39 | 77.8% |
| One sign-constrained logistic regression on all 21 features | 0.789 | 0.69 | 72.2% | 35 of 39 | 73.5% |
| Monotone gradient boosting | 0.787 | 0.72 | 68.2% | 32 of 39 | 72.4% |
| Random forest | 0.795 | 0.72 | 67.9% | 33 of 39 | 77.1% |
| Soft vote of the three above | 0.798 | 0.73 | 70.3% | 34 of 39 | 76.1% |
| Benchmark: 1-year run-up alone | 0.817 | 0.73 | 75.2% | 34 of 39 | 71.2% |

**The seven indicators** (cross-validated AUC of each alone and of the committee without it; committee weights)

| Indicator | AUC alone | AUC without it | Weight now (2026 refit) | Weight in the frozen 2021 model | Fits giving it weight (of 62) |
| :-- | --: | --: | --: | --: | --: |
| LPPLS confidence | 0.688 | 0.827 | 0.00 | 0.00 | 13 |
| Log-periodic oscillations | 0.589 | 0.826 | 0.46 | 0.00 | 48 |
| Explosive root | 0.750 | 0.825 | 0.19 | 0.00 | 53 |
| Run-up and acceleration | 0.830 | 0.831 | 0.49 | 0.62 | 62 |
| Trend stretch | 0.832 | 0.832 | 0.43 | 0.43 | 27 |
| Volatility regime | 0.414 | 0.827 | 0.00 | 0.00 | 19 |
| Herding persistence | 0.773 | 0.829 | 0.00 | 0.00 | 5 |

Among weeks where the market had already rallied (30% of weeks, of which 15% are pre-crash) the committee's AUC is 0.66 and the one-year run-up alone scores 0.68. A qualified LPPLS fit on top of an alarm moves the share of alarm weeks that are pre-crash from 16.4% to 19.2%, on 4.6% of weeks.

**Risk overlay on the Nifty 50**, 1993-07 to 2026-12, walk-forward scores, 10 bp of the amount traded, cash at 6.5% (to 60% equity above 0.5, 25% above 0.7, 26-week memory)

| Strategy | Return a year | Volatility | Sharpe ratio | Worst drawdown | Average in equities |
| :-- | --: | --: | --: | --: | --: |
| Bubble-score overlay | 11.5% | 16.4% | 0.36 | -39% | 65% |
| Buy and hold | 11.6% | 21.8% | 0.32 | -59% | 100% |
| 40-week trend rule | 11.7% | 16.0% | 0.38 | -34% | 67% |
| Fixed mix at the overlay's average exposure | 10.4% | 14.1% | 0.33 | -42% | 65% |

Across the 12 Indian indices the overlay had a smaller worst drawdown than buy and hold on 11, a higher Sharpe ratio on 3 and a higher return on 2. Of 27 policy settings on the Nifty 50, 27 had a smaller drawdown and 12 a higher Sharpe ratio than buy and hold. Indices are price indices, so returns exclude dividends for every strategy alike.

**Reading these results**

- There is no single accuracy figure. Only 6.2% of weeks are pre-crash weeks, so raw accuracy rewards never raising an alarm. The fair summaries are ROC AUC (0.83) and balanced accuracy (76%).
- Bubbles were caught, at the price of false alarms. 37 of 39 were flagged before the peak (the first alarm came a median of 25 weeks before it, out of the 26 weeks counted), and 40% of normal half-years were flagged too. Only 13% of flagged half-years ended in a crash, so an alarm is a reason to review risk.
- Most of the signal is how far and how fast prices have risen. The one-year run-up alone scores an AUC of 0.82 and trend stretch alone 0.83, against 0.83 for the full committee.
- LPPLS adds little here. LPPLS confidence alone scores 0.69; the committee without it scores 0.827 against 0.827 with it; and 13 of 62 fits of the second layer give it any weight.
- The overlay reduced drawdowns without raising returns. On the Nifty 50 it cut the worst drawdown to -39% from -59% and returned 11.5% a year against 11.6%. A plain 40-week trend rule had a Sharpe ratio of 0.38 against the overlay's 0.36.
- The model was developed on weekly data from 1888 to 2019. Earlier episodes in the atlas are reconstructions or narrative only and never enter a metric.
<!-- results:end -->

## Quick start

Python 3.10 or newer. The test suite passes on Python 3.10 with the oldest
declared dependencies (numpy 1.26, pandas 2.1, scikit-learn 1.4) and on Python
3.13 with the newest (numpy 2.5, pandas 3.1, scikit-learn 1.10).

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[api,dev]"
```

The repository ships the processed panel, the trained model and the dashboard
data, so the dashboard and the tests work straight away:

```bash
bulbula serve          # dashboard on http://localhost:8000
```

```bash
pytest
```

The downloaded prices are not in the repository. `bulbula score`, `fit`, `build`
and `export` read them, and so do seven of the tests, which are skipped until
the files are there. To get them, and to rebuild everything from the public
sources:

```bash
bulbula fetch          # download prices into data/raw
```

```bash
bulbula run            # features and LPPLS fits, training, dashboard export
```

`bulbula build` runs about 160,000 LPPLS calibrations and takes roughly 25 minutes
on four cores. `bulbula train` takes about a minute.

The shipped model and numbers were produced with scikit-learn 1.10 and numpy 2.5.
Retraining reproduces every stored metric exactly on those versions. On the
oldest supported versions scikit-learn prints a version warning when it loads
the shipped model, and a retrain changes the committee only marginally: one
weekly snapshot out of about 9,000 crosses the alarm line in each of the two
main tests, every bubble and half-year count stays the same, and the committee
weights move by less than 0.001. The gradient-boosting comparison model moves
by two half-year cases.

## Commands

| Command | What it does |
| :-- | :-- |
| `bulbula fetch` | Download every price series |
| `bulbula build` | Weekly features, LPPLS calibrations and labels |
| `bulbula train` | Cross-validate, walk forward, fit the live and the frozen model |
| `bulbula export` | Write the JSON the dashboard reads |
| `bulbula run` | `build`, `train` and `export` |
| `bulbula status` | Latest score for each monitored index |
| `bulbula score nifty50` | Live score for one series, straight from prices |
| `bulbula fit djia --end 1929-08-30` | LPPLS calibration of thirteen windows ending on a date |
| `bulbula papers` | The literature ranking behind the seven indicators |
| `bulbula report` | The results above as markdown |
| `bulbula serve` | Static dashboard on this machine (`--port`, and `--host 0.0.0.0` to open it to your network) |
| `bulbula api` | Dashboard plus the JSON API (`/api/score/{id}`, `/api/fit`, `/api/predict`, ...), same options |

## The dashboard

Live at <https://chinmayy13.github.io/stock-market-bubble/>, or run `bulbula serve`
for a local copy. It has a light theme on white and a dark theme on black, and
follows the system setting until you pick one.

| View | What it shows |
| :-- | :-- |
| Monitor | The score, the seven votes, price with qualified LPPLS fits, and a time machine to any past week |
| Indicators | What each indicator measures, the evidence for it and how it behaved before past peaks |
| Bubble atlas | 62 episodes on a timeline, each with its price path, LPPLS fit and score |
| Research | The 61-paper study: which warning signs the literature supports and how the seven were chosen |
| Model scorecard | Cross-validation, walk-forward and holdout results, the comparison with other models and the committee weights |
| Risk lab | The exposure overlay with adjustable policy, benchmarks, value at risk and a crash replay |
| LPPL lab | Fit the LPPLS model in the browser, on a real index or on a synthetic bubble you design |

`web/` is static files with no build step and no third-party JavaScript: the
charts are drawn by `web/js/charts.js` on the small scale helpers in
`web/js/scales.js`. `web/js/lppls.js` is a port of the Python engine and
`tests/test_js_port.py` checks the two against each other.

GitHub Pages serves the live copy from the `gh-pages` branch, which holds the
committed contents of `web/`. After the dashboard files or their data change on
`main`, `make pages` republishes them.

![The LPPL lab](docs/img/lab.png)

## Evaluation safeguards

- Labels come from a rule, not from a list of famous crashes.
- A week's label is only final 130 weeks later, so every split leaves a 130-week
  gap: between cross-validation folds, before each walk-forward refit, and
  between the development sample and the holdout.
- Features use only prices up to their own week.
- The alarm line was fixed at 0.5 before testing.
- Confidence intervals resample whole blocks of one market in one era.
- Reconstructed price paths are labelled as such and never used in training or
  in any metric.

Details, assumptions and limitations are in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Layout

```
src/bulbula/        the Python package
tests/              pytest suite
data/catalogue/     the paper table and the curated bubble catalogue
data/processed/     weekly panel, LPPLS fits, scores
data/raw/           downloaded prices (not in git; run `bulbula fetch`)
artifacts/          trained live model and metrics
web/                dashboard
docs/               methodology and screenshots
```

## Data

Prices come from public files: daily candles for the NSE indices from the
`average-developer/stocks-*-1D-candles` datasets on the Hugging Face Hub, the Dow
Jones Industrial Average 1885 to 2019 from `fja05680/dow-sp500-100-years`, WTI
crude, gold and the Shiller S&P series from the `datasets` organisation on
GitHub, and Bitcoin from Coin Metrics community data. Each source has its own
terms; check them before redistributing raw files.

The 61 citations in the paper table were checked against publisher, RePEc, NBER
and arXiv records in December 2026. The coding of which warning signs each paper
supports, and the anchor quotes behind the five reconstructed price paths, have
not been checked against the original sources. Verify a coding or a quote before
relying on it.

## Licence

MIT for the code. See `LICENSE`.
