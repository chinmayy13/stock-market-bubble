# Methodology

This note says how each number in the project is produced, what was assumed,
and where the method is weak. The results themselves are in the README and on
the dashboard's Model scorecard; both are generated from `artifacts/metrics.json`.

## 1. Data

| Group | Series | Span | Used for |
| :-- | :-- | :-- | :-- |
| India | 12 NSE indices (Nifty 50, Next 50, 500, Midcap 100, Bank, IT, Realty, PSU Bank, Pharma, Metal, FMCG, Auto) | 1990s or 2000s to today | Monitoring; 11 of them train and test the model (Nifty 500 nearly duplicates the Nifty 50 and is monitored only) |
| United States | Dow Jones Industrial Average, daily | 1885 to 2019 | Training and testing: the only long real series |
| Global | WTI crude oil, Bitcoin | from 1986 and from 2010 | Training and testing |
| Context | S&P 500, Shiller composite, gold, India VIX | various | Atlas case studies and context only |

All prices are resampled to weekly closes (Friday). The model sees a snapshot
every second week.

Two known breaks in the source files are repaired and listed in `config.SPLICES`:
the Nifty IT base change of May 2004 (history rescaled by 0.1) and a level shift
in the back-filled Nifty Metal history in November 2006 (that day's return is
set to zero, because the true return is unknown).

**Assumptions and limits**

- The Indian series are price indices. Returns exclude dividends, for every
  strategy alike in the risk lab.
- The eleven Indian training indices overlap heavily. Eight sector indices peaked
  in the same week of January 2008. They are far fewer independent events than
  their count, which is why confidence intervals resample whole blocks.
- Before 1885 the project has no weekly prices at all.

## 2. Bubble definition

Labels come from a rule applied to every series, not from a list of famous
crashes (`labels.py`). With σ the series' annualised volatility:

1. A **peak** is the highest weekly close in a window from 104 weeks before to
   52 weeks after it.
2. The **run-up** into it must be at least 2.5σ in log terms within 156 weeks.
3. The **fall** after it must be at least 1.5σ within 78 weeks.

Around each peak, the peak week and the 26 weeks before it are **pre-crash**
(label 1). The 27th to 52nd week before and the 13 weeks after are **grey** and
are left out of training and scoring. Every other week is **normal** (label 0).

A normal label is only certain 130 weeks later: the week might still turn out to
sit within 52 weeks of a peak whose crash takes up to 78 more weeks to confirm.
`labels.resolved_array` marks a week as settled only then, or at once if it lies
in the zone of a peak whose crash window has already closed. Unsettled weeks are
scored on the Monitor but never train or test anything.

**Limit.** σ in the rule is the full-sample volatility of the series, so the
label of an early week depends weakly on later volatility. The features do not
have this problem; they use trailing volatility only.

## 3. The LPPLS engine

The model (`lppls.py`) is

    ln p(t) = A + B (tc − t)^m + (tc − t)^m [ C1 cos(ω ln(tc − t)) + C2 sin(ω ln(tc − t)) ]

For fixed (tc, m, ω) the four linear parameters have a closed-form least-squares
solution (Filimonov and Sornette, 2013), so the search is over three numbers.
It is done by differential evolution, batched in NumPy across windows and
candidates.

- **Windows.** Thirteen nested windows of 52 to 208 weeks in steps of 13, all
  ending at the analysis week. Time is normalised per window (last observation 0,
  first about −1), so tc is measured in window lengths after the last observation.
- **Search box.** tc in [−0.2, +0.2] windows, m in [0, 2], ω in [1, 50].
- **Qualification.** A fit counts as a bubble signature only if m is in
  [0.01, 1.2], ω in [2, 25], tc in [−0.05, +0.10] windows, there are at least 2.5
  oscillations, damping m|B|/(ω|C|) is at least 0.8, R² is at least 0.90, and
  B < 0. A qualified fit with B > 0 is a negative bubble.
- **LPPLS confidence** is the share of the thirteen windows that qualify.

The parameter ranges follow the LPPLS confidence indicator of Sornette, Demos,
Zhang, Cauwels, Filimonov and Zhang (2015). Its relative-error condition was
replaced by the R² floor while the engine was being written, before any panel
was built. The filters, the label rule of section 2,
the alarm line and the case rule of section 6 were each set once, before any
model was trained, and were not revised afterwards.

The search is stochastic. `bulbula build` seeds it, so the stored panel is
reproducible; `bulbula score` and the browser lab run fresh searches, so a
borderline window can flip and the live score can differ from the stored one in
the second decimal.

## 4. The seven indicators

| Indicator | Features | Idea |
| :-- | :-- | :-- |
| LPPLS confidence | share of qualified windows, super-exponential share, median tc, m, damping | Faster-than-exponential growth toward a critical time |
| Log-periodic oscillations | variance the oscillation adds over a pure power law, oscillation count, share of windows in the frequency band | Corrections at shrinking intervals |
| Explosive root | backward sup-ADF statistic and its 26-week persistence | Log price leaves the random-walk regime |
| Run-up and acceleration | 1- and 2-year run-up in σ, acceleration, distance from the high | Size and convexity of the rally |
| Trend stretch | distance from the 40-week and 4-year mean in σ | Price far from its own trend |
| Volatility regime | recent against long-run volatility, volatility level | Volatility shifts as a bubble matures |
| Herding persistence | variance ratio, share of up weeks, straightness of the trend | Returns become persistent |

All 21 features are point-in-time: computed from prices up to the snapshot week
and scaled by trailing volatility (a 10-year rolling window with a 2-year
minimum). Fourteen have a direction fixed in advance by theory (`indicators.SIGN`);
the model is not allowed to use them the other way round.

### Selection of the seven

`literature.py` reads `data/catalogue/literature.csv`: 61 papers from 1981 to
2019, each coded by which of 13 families of warning sign it proposes, tests or
documents. Forty are empirical studies.

- Each paper gets an evidence weight: 1 for empirical work, 0.75 for methods,
  reviews and histories, 0.5 for theory, divided by the square root of the
  number of papers from the same research school, so a prolific group cannot
  win on volume alone.
- Families are ranked by weighted support. A bootstrap over papers (4,000
  resamples) gives an interval for each family's share and rank.
- Five families need data that does not exist for every market back to the
  1880s (turnover, credit, short-sale limits, money, issuance). The seven
  indicators are the seven best-supported families that prices alone can
  measure. The least stable of them, run-up and acceleration, is selected in
  94.6% of the resamples; the eighth price-observable family, negative
  skewness, in 11%.

**Limit.** The paper list and its coding are a judgement, not a systematic
review with a search protocol. The citations were checked against publisher,
RePEc, NBER and arXiv records in December 2026; the coding of which signals each
paper supports was not checked against the papers' text.

## 5. The model

`model.Committee` is a two-level model built from scikit-learn parts.

1. **Seven indicator models.** For each indicator, a logistic regression on its
   own features after a rank-based transform to a normal distribution. Classes
   are balanced, C = 0.3, and coefficients are constrained to the theory sign
   (`SignedLogit`, fitted with bounded L-BFGS). Each outputs that indicator's
   **vote**: a probability from its features alone.
2. **A second layer** combines the log-odds of the seven votes with a logistic
   regression whose weights cannot be negative. It is trained on votes that were
   cross-fitted over five purged time blocks, so it never sees a vote made by a
   model that trained on the same weeks.

The score is the second layer's output. Because every step is monotone in the
signed features, a larger run-up can never lower the score. The alarm line is 0.5
and was fixed before testing.

The score is not a probability. Balanced class weights inflate it; weeks scoring
above 0.9 were pre-crash about 30% of the time.

### Model fits and their uses

| Model | Fitted on | Used for |
| :-- | :-- | :-- |
| Cross-validation models | Six of seven eras at a time | The headline evaluation |
| Walk-forward refits | Settled weeks up to 130 weeks before each 1 January | The Monitor, the risk lab, and the **live model**: the newest refit is saved to `artifacts/model.joblib` and serves `bulbula score` and the API |
| Frozen model | Settled weeks up to mid-2019 only | Nothing but the holdout test |

## 6. Evaluation

**Development sample.** Weeks whose label was settled by 31 December 2021, which
means weeks up to 5 July 2019. All model development used only these.

**Era-blocked purged cross-validation.** Seven eras (1885-1914, 1915-1945,
1946-1979, 1980-1994, 1995-2003, 2004-2011, 2012-2019). Each era is scored by a
model trained on the others, with training weeks within 130 weeks of the era
removed. Ordinary shuffled cross-validation would put weeks from one bubble on
both sides of the split, so the model would be tested on bubbles it had trained
on.

**Week level and case level.** Week-level metrics treat each snapshot as a
prediction. Case-level metrics group snapshots into 26-week cases: each bubble's
pre-crash zone is one case, and normal weeks are cut into 26-week blocks. A case
is flagged when at least two of its snapshots are above the alarm line. The same
rule applies to both kinds of case, so "37 of 39 bubbles flagged" and "40% of
normal half-years flagged" are directly comparable.

**Walk-forward.** From 1912 the model is refitted every five years, and every
year from 1985. Each refit uses only weeks settled by then. Every week is scored
by the latest refit made before it. These are the scores the Monitor and the
risk lab show.

**Holdout.** A model frozen with what was knowable on 31 December 2021 is scored
on every week from January 2022 whose outcome is settled today. Nothing after
2021 was used to build, choose or tune it. It contains two bubbles, which is too
few to conclude much from.

**Uncertainty.** Intervals come from 1,000 bootstrap resamples of whole
(market, era) blocks.

**Other checks.** Permutation importance; each indicator alone and the committee
without each; a comparison with a flat logistic regression, monotone gradient
boosting, a random forest, their soft vote, an equal-weight committee and a
one-feature benchmark; "hard mode" (only weeks already in a strong rally); and
the lift a qualified LPPLS fit adds to an alarm.

### Disclosures

- **Model selection.** The committee was chosen after comparing the seven model
  forms on this same cross-validation, so its cross-validation figures are
  slightly flattered. The comparison was first run on a sample that ran to the
  end of 2021 and then repeated on the purged sample, with the same choice. The
  walk-forward and holdout results played no part in the choice.
- **An earlier flaw, fixed.** A first version trained the final model on weeks up
  to the end of 2021, whose labels depend on prices up to mid-2024, and so
  overlapped the holdout. The development sample was cut back to weeks settled by
  the end of 2021 and everything was rerun.
- **The benchmark is hard to beat.** One feature, the one-year run-up, scores
  nearly as well as the committee, and two single indicators score as well.
- **Committee weights are unstable** for every member except run-up. The weight
  on the log-periodic and explosive-root indicators is zero in the frozen model
  and positive in the live one. Treat those weights as unproven.
- **Few independent events.** 39 bubbles, many of them the same event seen
  through overlapping Indian indices.

## 7. The bubble atlas

62 episodes in four tiers, kept apart because the evidence differs.

| Tier | Episodes | Evidence | Enters the metrics |
| :-- | --: | :-- | :-- |
| Found by rule in real prices | 42 | Weekly data from 1885 | Yes: 39 in development, 2 in the holdout, 1 in the gap between (scored walk-forward only) |
| Real prices, fit only | 4 | Real data the model does not score: under three years of history before the peak (S&P 500 1929, Nifty 1992, Nifty Realty 2008) or an index that duplicates the Dow (S&P 500 2000) | No: LPPLS fit only |
| Reconstructed | 5 | A path interpolated between quotes published by historians (Mississippi 1720, South Sea 1720, Japan 1989, Nasdaq 2000, China 2007) | Never |
| Narrative | 11 | Documented manias with no price series here | Never |

Reconstructed paths are labelled on every chart that shows them. Their anchor
quotes have not been checked against the cited histories.

## 8. Risk management

`risk.py` turns the walk-forward score into equity exposure:

- full exposure while the highest score of the last 26 weeks is below 0.5;
- 60% once it is at or above 0.5, and 25% at or above 0.7;
- exposure decided at a week's close earns the next week's return;
- a cost of 10 basis points of the amount traded on every change of exposure;
  cash earns an assumed 6.5% a year.

It is compared with buy and hold, a 40-week moving-average trend rule, and a
fixed mix at the overlay's average exposure, over the same period with the same
costs. The dashboard recomputes all of it in the browser for any policy; that
JavaScript engine reproduces the Python figures for every index and strategy to
rounding.

Also reported: outcomes after each score band, one-day historical value at risk
and expected shortfall on the Nifty 50, weekly value at risk split by whether an
alarm was live, results for all 12 indices and for 27 policy settings, and a
replay of six historical crashes on a portfolio of a chosen size.

**Assumptions and limits**

- No taxes, no slippage beyond that cost, weekly rebalancing at the close.
- The cash rate is a single assumed figure, not a history of Indian rates.
- Price indices: dividends would raise every strategy's return, buy and hold's
  the most.
- Twelve overlapping indices over one 30-year period are weak evidence about the
  future.

## 9. Reproducing

```bash
bulbula fetch
```

```bash
bulbula run
```

```bash
pytest
```

`config.SEED` fixes every random step in the build and in training. The test
suite covers the LPPLS engine (parameter recovery, silence on random walks), the
explosive-root test, the label rule and its settling logic, point-in-time
features, the sign-constrained logit, the committee, the purged splits, the
walk-forward refits, the risk engine, the API, and agreement between the browser
LPPLS code and the Python engine.
