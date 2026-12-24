"""The bubble classifier and its evaluation.

Model
-----
A two-level committee, every part of it confined to the direction theory
predicts (``indicators.SIGN``):

* Level 1 - seven indicator models.  Each is a sign-constrained logistic
  regression on the gaussianised features of one indicator and outputs that
  indicator's own vote on a 0-1 scale.
* Level 2 - a logistic meta-learner with non-negative weights combines the
  log-odds of the seven votes.  It is trained on *cross-fitted* votes
  (time-blocked, purged), so an indicator earns weight only for signal that
  holds out of sample.  A weight of zero means the indicator added nothing
  once the others were known.

Classes are weighted to a balanced prior, so a score of 0.5 means "as much like
a pre-crash week as a normal week".  The decision threshold is fixed at 0.5 and
is never tuned.

Heavier learners (monotone gradient boosting, a random forest, a soft vote) are
cross-validated alongside and reported as a comparison; they did not beat the
committee and are not part of the score.

Evaluation
----------
* Era-blocked, purged cross-validation.  The calendar is cut into seven eras;
  each is held out in turn across *all* series at once, and training rows
  within the embargo of the held-out era are purged.  One global event (2008,
  say) can therefore never appear on both sides of a split.
* Case-level scoring.  A bubble's final 26 weeks is one positive case; normal
  periods are cut into consecutive 26-week blocks.  A case is flagged when at
  least two of its snapshots cross the threshold.
* Walk-forward scoring.  For every calendar year the model is refit on rows
  whose labels were fully known before that year began, then scores that year.
  The monitor and the risk backtest use only these scores.
* A fixed holdout after ``TRAIN_CUTOFF`` for the final model, which is fitted only
  on weeks whose labels were already final on that date (``DEV_END``).
"""
from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, brier_score_loss, matthews_corrcoef,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer

from . import config as cfg
from .indicators import FEATURE_GROUP, FEATURES, INDICATORS, SIGN

THRESHOLD = 0.5
CASE_WEEKS = cfg.POSITIVE_ZONE          # length of an evaluation case
CASE_MIN_ALARMS = 2                     # snapshots over the threshold that flag a case
N_BLOCKS = 5                            # time blocks used to cross-fit the votes
HARD_MODE_RUNUP = 1.0                   # 2-year run-up (sigma) that defines an established rally
BENCHMARK_FEATURE = "runup_52"          # the single strongest feature, used as a baseline
MODEL_PATH = cfg.ARTIFACTS / "model.joblib"
METRICS_PATH = cfg.ARTIFACTS / "metrics.json"
SCORES_PATH = cfg.PROCESSED / "scores.csv.gz"
EMBARGO = pd.Timedelta(weeks=cfg.CV_EMBARGO_WEEKS)
# Last week whose label was already final on TRAIN_CUTOFF.  Model development
# (cross-validation, comparison, the final fit) stops here; the holdout starts
# after TRAIN_CUTOFF, so the two are a full embargo apart.
DEV_END = pd.Timestamp(cfg.TRAIN_CUTOFF) - EMBARGO


def development(panel: pd.DataFrame) -> pd.Series:
    """Rows the model may be developed on: labelled, and settled by TRAIN_CUTOFF."""
    return labelled(panel) & (panel["date"] <= DEV_END)


def holdout_rows(panel: pd.DataFrame) -> pd.Series:
    return labelled(panel) & (panel["date"] > pd.Timestamp(cfg.TRAIN_CUTOFF))

INDIA = ("nifty", "bank")


# --------------------------------------------------------------------------- #
# Estimators
# --------------------------------------------------------------------------- #
class SignedLogit(ClassifierMixin, BaseEstimator):
    """L2-regularised logistic regression with sign-constrained coefficients.

    ``signs[j] = +1`` confines coefficient j to be non-negative, ``-1`` to be
    non-positive and ``0`` leaves it free.  Classes are weighted to a balanced
    prior.  Solved with L-BFGS-B, which handles the bounds exactly.
    """

    def __init__(self, signs=None, C: float = 0.3):
        self.signs = signs
        self.C = C

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        n, d = X.shape
        signs = np.zeros(d) if self.signs is None else np.asarray(self.signs)
        pos = max(int(y.sum()), 1)
        sw = np.where(y == 1, n / (2.0 * pos), n / (2.0 * max(n - pos, 1)))

        def loss(theta):
            z = X @ theta[1:] + theta[0]
            g = sw * (expit(z) - y)
            value = (sw * (np.logaddexp(0.0, z) - y * z)).sum() + 0.5 / self.C * (theta[1:] @ theta[1:])
            return value, np.concatenate(([g.sum()], X.T @ g + theta[1:] / self.C))

        bounds = [(None, None)] + [(0, None) if s > 0 else (None, 0) if s < 0 else (None, None) for s in signs]
        theta = minimize(loss, np.zeros(d + 1), jac=True, bounds=bounds, method="L-BFGS-B").x
        self.classes_ = np.array([0, 1])
        self.intercept_ = theta[:1]
        self.coef_ = theta[1:][None, :]
        self.n_features_in_ = d
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=float) @ self.coef_[0] + self.intercept_[0]

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


def make_submodel(features, seed: int = cfg.SEED, C: float = 0.3) -> Pipeline:
    """Sign-constrained logistic regression on gaussianised features."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("gauss", QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=seed)),
        ("clf", SignedLogit(signs=tuple(SIGN[f] for f in features), C=C)),
    ])


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def time_blocks(dates, n_blocks: int = N_BLOCKS):
    """Yield (train mask, test mask) for contiguous, purged time blocks.

    Rows are cut into ``n_blocks`` equal-sized blocks by date; each block is
    held out in turn and training rows within the embargo of it are dropped.
    """
    d = pd.DatetimeIndex(pd.to_datetime(np.asarray(dates)))
    edges = d.to_series().quantile(np.linspace(0, 1, n_blocks + 1)).to_numpy()
    for k in range(n_blocks):
        lo, hi = pd.Timestamp(edges[k]), pd.Timestamp(edges[k + 1])
        test = (d >= lo) & ((d < hi) if k < n_blocks - 1 else (d <= hi))
        train = (d < lo - EMBARGO) | (d > hi + EMBARGO)
        if test.any() and train.any():
            yield np.asarray(train), np.asarray(test)


class Committee(ClassifierMixin, BaseEstimator):
    """Seven indicator votes combined by a non-negative logistic meta-learner.

    ``fit(X, y, dates)`` cross-fits the votes over purged time blocks to train
    the meta-learner, then refits every indicator model on all rows.  Without
    dates, or with too little history to cross-fit, the votes get equal weight.
    """

    def __init__(self, features=tuple(FEATURES), seed: int = cfg.SEED, C: float = 0.3,
                 C_meta: float = 1.0, n_blocks: int = N_BLOCKS):
        self.features = features
        self.seed = seed
        self.C = C
        self.C_meta = C_meta
        self.n_blocks = n_blocks

    def _groups(self) -> list[tuple[str, list[int], list[str]]]:
        feats = list(self.features)
        out = []
        for ind in INDICATORS:
            use = [f for f in ind["features"] if f in feats]
            if use:
                out.append((ind["key"], [feats.index(f) for f in use], use))
        return out

    def _fit_level1(self, X, y) -> list[Pipeline]:
        return [make_submodel(use, self.seed, self.C).fit(X[:, cols], y) for _, cols, use in self._groups()]

    def _votes(self, models, X) -> np.ndarray:
        return np.column_stack([m.predict_proba(X[:, cols])[:, 1]
                                for m, (_, cols, _) in zip(models, self._groups())])

    def fit(self, X, y, dates=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        groups = self._groups()
        k = len(groups)
        Z = np.full((len(y), k), np.nan)
        if dates is not None and self.n_blocks > 1 and k > 1:
            for tr, te in time_blocks(dates, self.n_blocks):
                if y[tr].sum() >= 20 and y[tr].sum() < tr.sum():
                    Z[te] = self._votes(self._fit_level1(X[tr], y[tr]), X[te])
        ok = ~np.isnan(Z).any(axis=1)
        if ok.any() and 20 <= y[ok].sum() < ok.sum():
            meta = SignedLogit(signs=(1,) * k, C=self.C_meta).fit(_logit(Z[ok]), y[ok])
            self.weights_, self.intercept_, self.stacked_ = meta.coef_[0], float(meta.intercept_[0]), True
        else:
            self.weights_, self.intercept_, self.stacked_ = np.full(k, 1.0 / k), 0.0, False
        self.models_ = self._fit_level1(X, y)
        self.keys_ = [g[0] for g in groups]
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        return self

    def votes(self, X) -> np.ndarray:
        """Each indicator's own probability, one column per indicator in ``keys_``."""
        return self._votes(self.models_, np.asarray(X, dtype=float))

    def decision_function(self, X):
        return _logit(self.votes(X)) @ self.weights_ + self.intercept_

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


def make_model(features=FEATURES, seed: int = cfg.SEED) -> Committee:
    return Committee(features=tuple(features), seed=seed)


# Alternatives that are cross-validated for the comparison table only.
COMPARISON = {
    "committee": "Stacked committee of seven indicator models (the model)",
    "equal": "Equal-weight committee (no meta-learner)",
    "flat": "One sign-constrained logistic regression on all 21 features",
    "boost": "Monotone gradient boosting",
    "forest": "Random forest",
    "vote": "Soft vote of the three above",
}


def _estimator(kind: str, features, seed: int):
    signs = [SIGN[f] for f in features]
    if kind == "committee":
        return Committee(features=tuple(features), seed=seed)
    if kind == "equal":
        return Committee(features=tuple(features), seed=seed, n_blocks=0)
    if kind in ("flat", "logit"):
        return make_submodel(features, seed)
    gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=2.0,
                                        min_samples_leaf=40, class_weight="balanced", monotonic_cst=signs,
                                        random_state=seed)
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=40, max_features="sqrt",
                                class_weight="balanced_subsample", n_jobs=1, random_state=seed)
    if kind == "boost":
        return gb
    if kind == "forest":
        return rf
    if kind == "vote":
        return VotingClassifier([("logit", make_submodel(features, seed)), ("boost", gb), ("forest", rf)],
                                voting="soft")
    raise ValueError(kind)


# --------------------------------------------------------------------------- #
# Row selection
# --------------------------------------------------------------------------- #
def usable(panel: pd.DataFrame, features=FEATURES) -> pd.Series:
    """Rows that can be scored: every feature present."""
    return panel[list(features)].notna().all(axis=1)


def labelled(panel: pd.DataFrame) -> pd.Series:
    """Rows that can be trained or evaluated on: panel series, resolved, not grey."""
    return (panel["series"].isin(cfg.PANEL_IDS) & panel["resolved"]
            & panel["label"].isin([0, 1]) & usable(panel))


def era_of(dates: pd.Series) -> pd.Series:
    out = pd.Series("", index=dates.index, dtype="object")
    for name, a, b in cfg.CV_ERAS:
        out[(dates >= a) & (dates <= b)] = name
    return out


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def classification_metrics(y: np.ndarray, p: np.ndarray, thr: float = THRESHOLD) -> dict:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    out = dict(
        n=int(y.size), positives=int(y.sum()), tp=tp, fp=fp, tn=tn, fn=fn,
        sensitivity=sens, specificity=spec, precision=prec,
        f1=2 * prec * sens / max(prec + sens, 1e-12),
        balanced_accuracy=(sens + spec) / 2,
        accuracy=(tp + tn) / max(y.size, 1),
        base_rate=float(y.mean()) if y.size else 0.0,
    )
    if 0 < y.sum() < y.size:
        out.update(
            roc_auc=float(roc_auc_score(y, p)),
            pr_auc=float(average_precision_score(y, p)),
            brier=float(brier_score_loss(y, p)),
            mcc=float(matthews_corrcoef(y, pred)),
        )
    return out


def _cluster_groups(df: pd.DataFrame) -> list[np.ndarray]:
    keys = (df["series"] + "|" + df["era"]).to_numpy()
    uniq, inv = np.unique(keys, return_inverse=True)
    return [np.where(inv == k)[0] for k in range(len(uniq))]


def bootstrap_ci(df: pd.DataFrame, score_col: str = "oof", n_boot: int = 1000,
                 seed: int = cfg.SEED) -> dict:
    """Cluster bootstrap over (series, era) blocks: week-level and case-level metrics."""
    rng = np.random.default_rng(seed)
    groups = _cluster_groups(df)
    y, p = df["label"].to_numpy(), df[score_col].to_numpy()
    cases = case_table(df, score_col)
    case_key = (cases["series"] + "|" + cases["era"]).to_numpy()
    uniq = np.unique((df["series"] + "|" + df["era"]).to_numpy())
    case_groups = [np.where(case_key == k)[0] for k in uniq]
    ck, cf = cases["kind"].to_numpy(), cases["flagged"].to_numpy()

    ba, auc, cba, csens = [], [], [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[k] for k in pick])
        yy, pp = y[idx], p[idx]
        if 0 < yy.sum() < yy.size:
            m = classification_metrics(yy, pp)
            ba.append(m["balanced_accuracy"]); auc.append(m["roc_auc"])
        cidx = np.concatenate([case_groups[k] for k in pick])
        kk, ff = ck[cidx], cf[cidx]
        if 0 < kk.sum() < kk.size:
            s, sp = ff[kk == 1].mean(), 1 - ff[kk == 0].mean()
            cba.append((s + sp) / 2); csens.append(s)
    q = lambda a: [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]
    return dict(balanced_accuracy=q(ba), roc_auc=q(auc), case_balanced_accuracy=q(cba),
                case_sensitivity=q(csens), n_boot=len(ba), clusters=len(groups))


# --------------------------------------------------------------------------- #
# Era-blocked purged cross-validation
# --------------------------------------------------------------------------- #
def era_folds(df: pd.DataFrame):
    """Yield (era name, train mask, test mask) over a labelled frame."""
    for name, a, b in cfg.CV_ERAS:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        test = (df["date"] >= a) & (df["date"] <= b)
        train = (df["date"] < a - EMBARGO) | (df["date"] > b + EMBARGO)
        if test.sum() and train.sum():
            yield name, train.to_numpy(), test.to_numpy()


def _fit_fold(X, y, dates, tr, te, features, kind, seed, groups):
    est = _estimator(kind, features, seed)
    if isinstance(est, Committee):
        est.fit(X[tr], y[tr], dates=dates[tr])
    else:
        est.fit(X[tr], y[tr])
    p = est.predict_proba(X[te])[:, 1]
    info = {}
    if isinstance(est, Committee):
        info = dict(votes=est.votes(X[te]), keys=est.keys_, weights=est.weights_.tolist(),
                    intercept=est.intercept_, stacked=est.stacked_)
    drops = {}
    if groups and 0 < y[te].sum() < te.sum():
        rng = np.random.default_rng(seed + int(te.sum()))
        base = roc_auc_score(y[te], p)
        for g, cols in groups.items():
            reps = []
            for _ in range(5):
                Xp = X[te].copy()
                Xp[:, cols] = Xp[rng.permutation(Xp.shape[0])][:, cols]
                reps.append(base - roc_auc_score(y[te], est.predict_proba(Xp)[:, 1]))
            drops[g] = (float(np.mean(reps)), int(y[te].sum()))
    return p, info, drops


def cross_validate(panel: pd.DataFrame, features=FEATURES, kind: str = "committee",
                   importance: bool = False, seed: int = cfg.SEED, n_jobs: int = 4) -> tuple[pd.DataFrame, dict]:
    """Out-of-fold scores for every development row (labels settled by ``TRAIN_CUTOFF``).

    ``kind`` names the estimator: "committee" (the model), or one of the
    alternatives in ``COMPARISON``, or "logit" for a single sign-constrained
    logistic regression on ``features``.
    """
    df = panel[development(panel)].copy()
    df["era"] = era_of(df["date"])
    features = list(features)
    X, y, dates = df[features].to_numpy(), df["label"].to_numpy(), df["date"].to_numpy()
    folds = [(name, tr, te) for name, tr, te in era_folds(df) if y[tr].sum() >= 20]
    groups = None
    if importance:
        keys = sorted({FEATURE_GROUP[f] for f in features}, key=[i["key"] for i in INDICATORS].index)
        groups = {g: [i for i, f in enumerate(features) if FEATURE_GROUP[f] == g] for g in keys}
    res = Parallel(n_jobs=min(n_jobs, len(folds)))(
        delayed(_fit_fold)(X, y, dates, tr, te, features, kind, seed, groups) for _, tr, te in folds)

    oof = np.full(len(df), np.nan)
    votes: dict[str, np.ndarray] = {}
    drops: dict[str, list] = {}
    fold_weights = []
    for (name, _, te), (p, info, dr) in zip(folds, res):
        oof[te] = p
        if info:
            for j, k in enumerate(info["keys"]):
                votes.setdefault(k, np.full(len(df), np.nan))[te] = info["votes"][:, j]
            fold_weights.append(dict(era=name, stacked=info["stacked"], intercept=info["intercept"],
                                     weights=dict(zip(info["keys"], info["weights"]))))
        for g, v in dr.items():
            drops.setdefault(g, []).append(v)
    df["oof"] = oof
    for k, arr in votes.items():
        df[f"oof_vote_{k}"] = arr
    df = df[df["oof"].notna()]
    extra = dict(fold_weights=fold_weights)
    if importance:
        extra["permutation"] = {g: float(np.average([d for d, _ in v], weights=[w for _, w in v]))
                                for g, v in drops.items()}
    return df, extra


# --------------------------------------------------------------------------- #
# Episode-level and case-level views
# --------------------------------------------------------------------------- #
def episode_table(scored: pd.DataFrame, score_col: str = "oof", thr: float = THRESHOLD) -> pd.DataFrame:
    """One row per bubble episode: was it flagged before the peak, and how early?"""
    rows = []
    for ep, g in scored[scored["episode"] != ""].groupby("episode"):
        g = g.sort_values("date")
        pre = g[g["weeks_to_peak"].notna()]
        zone = pre[pre["weeks_to_peak"] <= cfg.POSITIVE_ZONE]
        if zone.empty or zone[score_col].isna().all():
            continue
        alarms = zone[zone[score_col] >= thr]
        early = pre[pre[score_col] >= thr]
        series, peak = ep.split(":")
        rows.append(dict(
            episode=ep, series=series, peak_date=peak,
            snapshots=int(len(zone)), alarms=int(len(alarms)),
            max_score=float(zone[score_col].max()), mean_score=float(zone[score_col].mean()),
            score_at_peak=float(zone[score_col].iloc[-1]),
            detected=bool(len(alarms) >= CASE_MIN_ALARMS),
            lead_weeks=float(early["weeks_to_peak"].max()) if len(early) else np.nan,
        ))
    return pd.DataFrame(rows)


def case_table(scored: pd.DataFrame, score_col: str = "oof", thr: float = THRESHOLD) -> pd.DataFrame:
    """Cut the evaluated timeline into cases of ``CASE_WEEKS`` weeks.

    Positive cases are the final 26 weeks of each bubble.  Negative cases are
    consecutive 26-week blocks of normal weeks (blocks with fewer than half
    their snapshots are dropped).  The same rule flags both kinds: at least
    ``CASE_MIN_ALARMS`` snapshots at or above the threshold.
    """
    rows = []
    era = scored["era"] if "era" in scored else era_of(scored["date"])
    scored = scored.assign(era=era)
    for ep, g in scored[scored["label"] == 1].groupby("episode"):
        rows.append(dict(series=g["series"].iloc[0], era=g["era"].iloc[-1], kind=1, case=ep,
                         start=g["date"].min(), snapshots=int(len(g)),
                         alarms=int((g[score_col] >= thr).sum()), max_score=float(g[score_col].max())))
    neg = scored[scored["label"] == 0]
    block = neg["idx"] // CASE_WEEKS
    need = CASE_WEEKS // cfg.EVAL_STEP // 2
    for (sid, b), g in neg.groupby(["series", block]):
        if len(g) >= need:
            rows.append(dict(series=sid, era=g["era"].iloc[0], kind=0, case=f"{sid}:block{int(b)}",
                             start=g["date"].min(), snapshots=int(len(g)),
                             alarms=int((g[score_col] >= thr).sum()), max_score=float(g[score_col].max())))
    out = pd.DataFrame(rows)
    out["flagged"] = out["alarms"] >= CASE_MIN_ALARMS
    return out


def case_metrics(cases: pd.DataFrame) -> dict:
    k, f = cases["kind"].to_numpy(), cases["flagged"].to_numpy()
    tp = int((f & (k == 1)).sum()); fn = int((~f & (k == 1)).sum())
    fp = int((f & (k == 0)).sum()); tn = int((~f & (k == 0)).sum())
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return dict(cases=int(len(cases)), bubble_cases=tp + fn, normal_cases=tn + fp,
                tp=tp, fn=fn, fp=fp, tn=tn, sensitivity=sens, specificity=spec,
                balanced_accuracy=(sens + spec) / 2, accuracy=(tp + tn) / max(len(cases), 1),
                precision=tp / max(tp + fp, 1), weeks=CASE_WEEKS, min_alarms=CASE_MIN_ALARMS)


def false_alarm_clusters(scored: pd.DataFrame, score_col: str = "oof", thr: float = THRESHOLD,
                         gap_weeks: int = 26) -> pd.DataFrame:
    """Runs of alarms on normal weeks (label 0), merged when under ``gap_weeks`` apart."""
    rows = []
    neg = scored[(scored["label"] == 0) & (scored[score_col] >= thr)]
    for sid, g in neg.groupby("series"):
        d = g["date"].sort_values().to_numpy()
        start = prev = d[0]; count = 1
        for x in d[1:]:
            if (x - prev) / np.timedelta64(1, "W") > gap_weeks:
                rows.append(dict(series=sid, start=str(pd.Timestamp(start).date()),
                                 end=str(pd.Timestamp(prev).date()), snapshots=count))
                start, count = x, 0
            prev = x; count += 1
        rows.append(dict(series=sid, start=str(pd.Timestamp(start).date()),
                         end=str(pd.Timestamp(prev).date()), snapshots=count))
    return pd.DataFrame(rows, columns=["series", "start", "end", "snapshots"])


def lppls_lift(scored: pd.DataFrame, score_col: str = "oof", thr: float = THRESHOLD) -> dict:
    """How much a positive LPPLS confidence sharpens an alarm."""
    y = scored["label"].to_numpy().astype(bool)
    alarm = scored[score_col].to_numpy() >= thr
    conf = scored["lppls_conf"].to_numpy() > 0
    rate = lambda m: float(y[m].mean()) if m.any() else None
    return dict(base_rate=float(y.mean()),
                alarm=dict(share=float(alarm.mean()), precision=rate(alarm)),
                lppls=dict(share=float(conf.mean()), precision=rate(conf)),
                both=dict(share=float((alarm & conf).mean()), precision=rate(alarm & conf)),
                alarm_only=dict(share=float((alarm & ~conf).mean()), precision=rate(alarm & ~conf)))


def hard_mode(scored: pd.DataFrame, score_col: str = "oof") -> dict:
    """Discrimination among weeks that are already in an established rally.

    Most normal weeks are easy to tell from a bubble because nothing is going
    up.  This keeps only weeks whose 2-year run-up exceeds ``HARD_MODE_RUNUP``
    sigma and asks the harder question: which strong rallies end in a crash?
    """
    g = scored[scored["runup_104"] >= HARD_MODE_RUNUP]
    y = g["label"].to_numpy()
    out = dict(threshold_sigma=HARD_MODE_RUNUP, n=int(len(g)), positives=int(y.sum()),
               share_of_weeks=float(len(g) / max(len(scored), 1)),
               base_rate=float(y.mean()) if len(g) else None)
    if 0 < y.sum() < len(g):
        out.update(roc_auc=float(roc_auc_score(y, g[score_col])),
                   benchmark_auc=float(roc_auc_score(y, g["bench"])) if "bench" in g else None)
    return out


# --------------------------------------------------------------------------- #
# Univariate evidence for each feature
# --------------------------------------------------------------------------- #
def feature_evidence(panel: pd.DataFrame, n_boot: int = 300, seed: int = cfg.SEED) -> list[dict]:
    df = panel[development(panel)].copy()
    y = df["label"].to_numpy()
    blocks = (df["series"] + "|" + (df["date"].dt.year // 5).astype(str)).to_numpy()
    uniq, inv = np.unique(blocks, return_inverse=True)
    groups = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    picks = [np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
             for _ in range(n_boot)]
    out = []
    for f in FEATURES:
        x = df[f].to_numpy()
        auc = roc_auc_score(y, x)
        boots = [roc_auc_score(y[i], x[i]) for i in picks if 0 < y[i].sum() < i.size]
        pos, neg = x[y == 1], x[y == 0]
        pooled = np.sqrt((pos.var(ddof=1) + neg.var(ddof=1)) / 2)
        u = stats.mannwhitneyu(pos, neg, alternative="two-sided")
        out.append(dict(
            feature=f, group=FEATURE_GROUP[f], sign=SIGN[f], auc=float(auc),
            auc_lo=float(np.quantile(boots, 0.025)), auc_hi=float(np.quantile(boots, 0.975)),
            cohen_d=float((pos.mean() - neg.mean()) / pooled) if pooled > 0 else 0.0,
            mw_p=float(u.pvalue), median_pos=float(np.median(pos)), median_neg=float(np.median(neg)),
            q_pos=[float(v) for v in np.quantile(pos, [0.1, 0.25, 0.5, 0.75, 0.9])],
            q_neg=[float(v) for v in np.quantile(neg, [0.1, 0.25, 0.5, 0.75, 0.9])],
        ))
    return out


# --------------------------------------------------------------------------- #
# Walk-forward scoring
# --------------------------------------------------------------------------- #
def _walk_fit(Xtr, ytr, dtr, Xte, features, seed):
    model = make_model(features, seed).fit(Xtr, ytr, dates=dtr)
    return (model.predict_proba(Xte)[:, 1], model.votes(Xte), model.keys_,
            dict(zip(model.keys_, model.weights_.tolist())), model.stacked_, model)


def walk_forward(panel: pd.DataFrame, seed: int = cfg.SEED, n_jobs: int = 4) -> tuple[pd.DataFrame, list[dict], dict]:
    """Score every usable row with models that only saw fully resolved history.

    A row at date d is only eligible for training once its label is certain:
    the peak it might precede (up to 52 weeks ahead) must itself have had its
    78-week crash horizon, i.e. 130 weeks after d.  The model is refit every
    year from 1985 and every five years before that, once three resolved
    bubble episodes exist.  Returns the committee score and the seven
    indicator votes (indexed like ``panel``), the weights of every refit, and
    the newest refit itself: the model that scores the current year and so the
    one to use live.
    """
    ok, lab = usable(panel), labelled(panel)
    years = panel["date"].dt.year
    plan: list[tuple[int, list[int]]] = []
    for year in range(int(years.min()), int(years.max()) + 1):
        if year >= 1985 or year % 5 == 0 or not plan:
            tr = lab & (panel["date"] <= pd.Timestamp(f"{year}-01-01") - EMBARGO)
            if panel.loc[tr & (panel["label"] == 1), "episode"].nunique() >= 3:
                plan.append((year, [year]))
                continue
        if plan:
            plan[-1][1].append(year)

    feats = list(FEATURES)
    jobs, masks, fit_years = [], [], []
    for fit_year, span in plan:
        tr = lab & (panel["date"] <= pd.Timestamp(f"{fit_year}-01-01") - EMBARGO)
        te = ok & years.isin(span)
        if te.any():
            jobs.append(delayed(_walk_fit)(panel.loc[tr, feats].to_numpy(), panel.loc[tr, "label"].to_numpy(),
                                           panel.loc[tr, "date"].to_numpy(), panel.loc[te, feats].to_numpy(),
                                           feats, seed))
            masks.append(te); fit_years.append((fit_year, int(tr.sum()), panel.loc[tr, "date"].max()))
    out = pd.DataFrame(np.nan, index=panel.index, columns=["score"] + [f"vote_{i['key']}" for i in INDICATORS])
    history, live = [], {}
    for te, (fit_year, n_train, last), (score, votes, keys, weights, stacked, fitted) in zip(
            masks, fit_years, Parallel(n_jobs=n_jobs)(jobs)):
        out.loc[te, "score"] = score
        for j, k in enumerate(keys):
            out.loc[te, f"vote_{k}"] = votes[:, j]
        history.append(dict(year=fit_year, train_rows=n_train, train_end=str(last.date()),
                            stacked=stacked, weights=weights))
        live = dict(model=fitted, refit_year=fit_year, train_rows=n_train, train_end=str(last.date()))
    return out, history, live


# --------------------------------------------------------------------------- #
# Curves and tables for reporting
# --------------------------------------------------------------------------- #
def curves(y: np.ndarray, p: np.ndarray, points: int = 120) -> dict:
    fpr, tpr, thr = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    pick = lambda a: np.unique(np.linspace(0, len(a) - 1, min(points, len(a))).astype(int))
    i, j = pick(fpr), pick(prec)
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    sweep = [dict(threshold=float(t), **{k: classification_metrics(y, p, t)[k]
                                         for k in ("sensitivity", "specificity", "balanced_accuracy", "precision")})
             for t in grid]
    return dict(roc=dict(fpr=fpr[i].round(4).tolist(), tpr=tpr[i].round(4).tolist()),
                pr=dict(recall=rec[j].round(4).tolist(), precision=prec[j].round(4).tolist()),
                thresholds=sweep)


def reliability(y: np.ndarray, p: np.ndarray, edges=(0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0001)) -> list[dict]:
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b)
        if m.sum():
            out.append(dict(lo=float(a), hi=float(min(b, 1.0)), n=int(m.sum()),
                            mean_score=float(p[m].mean()), bubble_rate=float(y[m].mean())))
    return out


def _summary(oof: pd.DataFrame, col: str = "oof") -> dict:
    m = classification_metrics(oof["label"], oof[col])
    ep = episode_table(oof, col)
    eras = [roc_auc_score(g["label"], g[col]) for _, g in oof.groupby("era") if 0 < g["label"].sum() < len(g)]
    return dict(roc_auc=m["roc_auc"], era_auc=float(np.mean(eras)), era_auc_min=float(np.min(eras)),
                pr_auc=m["pr_auc"], balanced_accuracy=m["balanced_accuracy"],
                sensitivity=m["sensitivity"], specificity=m["specificity"],
                episodes_detected=int(ep["detected"].sum()), episodes=int(len(ep)),
                case=case_metrics(case_table(oof, col)))


def ablations(panel: pd.DataFrame, oof: pd.DataFrame, verbose: bool = False) -> dict:
    """Each indicator's own vote, and the committee with each indicator removed."""
    out = {"alone": {}, "without": {}}
    keep = ("roc_auc", "era_auc", "balanced_accuracy", "episodes_detected")
    for ind in INDICATORS:
        a = _summary(oof, f"oof_vote_{ind['key']}")
        rest = [f for f in FEATURES if f not in ind["features"]]
        wo, _ = cross_validate(panel, features=rest)
        b = _summary(wo)
        out["alone"][ind["key"]] = {k: a[k] for k in keep}
        out["without"][ind["key"]] = {k: b[k] for k in keep}
        if verbose:
            print(f"  {ind['key']:<12} alone AUC {a['roc_auc']:.3f}   without AUC {b['roc_auc']:.3f}", flush=True)
    return out


def _jsonable(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


# --------------------------------------------------------------------------- #
# Full training run
# --------------------------------------------------------------------------- #
def train(panel: pd.DataFrame, with_ablations: bool = True, verbose: bool = True) -> dict:
    warnings.filterwarnings("ignore", category=UserWarning)
    cfg.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    india = lambda s: s.str.startswith(INDIA)

    # 1. cross-validated performance on the catalogue era -------------------
    oof, extra = cross_validate(panel, importance=True)
    y, p = oof["label"].to_numpy(), oof["oof"].to_numpy()
    overall = classification_metrics(y, p)
    cases = case_table(oof)
    overall_case = case_metrics(cases)
    overall["ci"] = bootstrap_ci(oof)
    say(f"  week level  AUC {overall['roc_auc']:.3f}  balanced accuracy {overall['balanced_accuracy']:.3f}  "
        f"sens {overall['sensitivity']:.3f}  spec {overall['specificity']:.3f}")
    say(f"  case level  balanced accuracy {overall_case['balanced_accuracy']:.3f}  "
        f"sens {overall_case['sensitivity']:.3f}  spec {overall_case['specificity']:.3f}  "
        f"({overall_case['bubble_cases']} bubble cases, {overall_case['normal_cases']} normal cases)")

    per_era = []
    for name, _, _ in cfg.CV_ERAS:
        g = oof[oof["era"] == name]
        if len(g) and 0 < g["label"].sum() < len(g):
            m = classification_metrics(g["label"], g["oof"])
            c = case_metrics(cases[cases["era"] == name])
            ep = episode_table(g)
            m.update(era=name, episodes=int(len(ep)), episodes_detected=int(ep["detected"].sum()),
                     case_balanced_accuracy=c["balanced_accuracy"], case_specificity=c["specificity"],
                     case_sensitivity=c["sensitivity"])
            per_era.append(m)
    by_region = {}
    for key, mask in (("India", india(oof["series"])), ("Rest of world", ~india(oof["series"]))):
        g = oof[mask]
        if 0 < g["label"].sum() < len(g):
            by_region[key] = dict(classification_metrics(g["label"], g["oof"]),
                                  case=case_metrics(cases[india(cases["series"]) == (key == "India")]))

    episodes = episode_table(oof)
    alarms = false_alarm_clusters(oof)
    years_covered = sum((g["date"].max() - g["date"].min()).days / 365.25 for _, g in oof.groupby("series"))

    # every alternative under the same splits, plus the single strongest feature
    comparison = [dict(key="committee", name=COMPARISON["committee"], **_summary(oof))]
    for key in ("equal", "flat", "boost", "forest", "vote"):
        alt, _ = cross_validate(panel, kind=key)
        comparison.append(dict(key=key, name=COMPARISON[key], **_summary(alt)))
    bench, _ = cross_validate(panel, features=[BENCHMARK_FEATURE], kind="logit")
    comparison.append(dict(key="benchmark", name="Benchmark: 1-year run-up alone", **_summary(bench)))
    for c in comparison:
        say(f"  {c['key']:<10} AUC {c['roc_auc']:.3f}  BA {c['balanced_accuracy']:.3f}  "
            f"episodes {c['episodes_detected']}/{c['episodes']}  case BA {c['case']['balanced_accuracy']:.3f}")
    hard = hard_mode(oof.merge(bench[["series", "idx", "oof"]].rename(columns={"oof": "bench"}),
                               on=["series", "idx"]))

    # 2. walk-forward scores for every row (monitor and backtest) -----------
    wf, wf_history, live = walk_forward(panel)
    scored = pd.concat([panel, wf], axis=1)
    wf_lab = scored[labelled(scored) & scored["score"].notna()].copy()
    wf_lab["era"] = era_of(wf_lab["date"])
    wf_all = dict(classification_metrics(wf_lab["label"], wf_lab["score"]),
                  case=case_metrics(case_table(wf_lab, "score")))
    wf_in = wf_lab[india(wf_lab["series"])]
    wf_india = dict(classification_metrics(wf_in["label"], wf_in["score"]),
                    case=case_metrics(case_table(wf_in, "score")))
    wf_episodes = episode_table(wf_lab, "score")
    say(f"  walk-forward  AUC {wf_all['roc_auc']:.3f}  balanced accuracy {wf_all['balanced_accuracy']:.3f}  "
        f"episodes {int(wf_episodes['detected'].sum())}/{len(wf_episodes)}")

    # 3. the live model is the newest walk-forward refit, so `bulbula score` and the
    #    dashboard's latest scores are the same numbers ------------------------
    final = live["model"]
    joblib.dump(dict(model=final, features=FEATURES, threshold=THRESHOLD,
                     trained_through=live["train_end"], refit_year=live["refit_year"]), MODEL_PATH)

    # 4. a model frozen at TRAIN_CUTOFF, fitted on the development sample only, is
    #    the one judged on the untouched holdout --------------------------------
    fit_rows = development(panel)
    Xf, yf = panel.loc[fit_rows, FEATURES].to_numpy(), panel.loc[fit_rows, "label"].to_numpy()
    frozen = make_model().fit(Xf, yf, dates=panel.loc[fit_rows, "date"].to_numpy())
    ok = usable(panel)
    scored["final"] = np.nan
    scored.loc[ok, "final"] = frozen.predict_proba(panel.loc[ok, FEATURES].to_numpy())[:, 1]
    hold = scored[holdout_rows(scored)]
    holdout = classification_metrics(hold["label"], hold["final"]) if len(hold) else {}
    holdout_eps = episode_table(hold, "final") if len(hold) else pd.DataFrame()
    holdout_case = case_metrics(case_table(hold, "final")) if len(hold) else {}
    say(f"  holdout {cfg.TRAIN_CUTOFF} onward  AUC {holdout.get('roc_auc', float('nan')):.3f}  "
        f"balanced accuracy {holdout.get('balanced_accuracy', float('nan')):.3f}")

    scored = scored.merge(oof[["series", "idx", "oof"]], on=["series", "idx"], how="left")
    scored.to_csv(SCORES_PATH, index=False, float_format="%.6g")

    weights = [dict(key=k, weight=float(w)) for k, w in zip(final.keys_, final.weights_)]
    coefficients = []
    for (key, _, use), sub in zip(final._groups(), final.models_):
        for f, c in zip(use, sub.named_steps["clf"].coef_[0]):
            coefficients.append(dict(feature=f, group=key, sign=SIGN[f], coef=float(c)))

    report = dict(
        threshold=THRESHOLD, features=FEATURES, n_features=len(FEATURES),
        train_rows=int(fit_rows.sum()), train_positives=int(yf.sum()),
        train_episodes=int(panel.loc[fit_rows & (panel["label"] == 1), "episode"].nunique()),
        train_start=str(panel.loc[fit_rows, "date"].min().date()),
        train_end=str(panel.loc[fit_rows, "date"].max().date()),
        knowable_on=cfg.TRAIN_CUTOFF, label_horizon_weeks=cfg.CV_EMBARGO_WEEKS,
        train_series=int(panel.loc[fit_rows, "series"].nunique()),
        cv=dict(overall=overall, case=overall_case, per_era=per_era, by_region=by_region,
                curves=curves(y, p), reliability=reliability(y, p),
                permutation=extra.get("permutation", {}), fold_weights=extra["fold_weights"],
                lppls_lift=lppls_lift(oof), hard_mode=hard),
        comparison=comparison,
        weights=weights, intercept=float(final.intercept_), stacked=bool(final.stacked_),
        coefficients=coefficients,
        live=dict(refit_year=live["refit_year"], train_rows=live["train_rows"], train_end=live["train_end"]),
        frozen=dict(weights=[dict(key=k, weight=float(w)) for k, w in zip(frozen.keys_, frozen.weights_)],
                    intercept=float(frozen.intercept_), stacked=bool(frozen.stacked_)),
        episodes=dict(
            n=int(len(episodes)), detected=int(episodes["detected"].sum()),
            recall=float(episodes["detected"].mean()),
            median_lead_weeks=float(episodes.loc[episodes["detected"], "lead_weeks"].median()),
            table=_jsonable(episodes),
        ),
        false_alarms=dict(
            clusters=int(len(alarms)), series_years=float(years_covered),
            per_decade=float(len(alarms) / max(years_covered, 1e-9) * 10),
            table=_jsonable(alarms),
        ),
        walk_forward=dict(overall=wf_all, india=wf_india, start=str(wf_lab["date"].min().date()),
                          refits=len(wf_history), weight_history=wf_history,
                          episodes=dict(n=int(len(wf_episodes)), detected=int(wf_episodes["detected"].sum()),
                                        table=_jsonable(wf_episodes))),
        holdout=dict(start=cfg.TRAIN_CUTOFF, first=str(hold["date"].min().date()) if len(hold) else None,
                     end=str(hold["date"].max().date()) if len(hold) else None,
                     metrics=holdout, case=holdout_case,
                     episodes=_jsonable(holdout_eps) if len(holdout_eps) else []),
        evidence=feature_evidence(panel),
    )
    if with_ablations:
        report["ablations"] = ablations(panel, oof, verbose=verbose)
    METRICS_PATH.write_text(json.dumps(report, indent=1))
    return report


def load_model() -> dict:
    return joblib.load(MODEL_PATH)


def load_scores() -> pd.DataFrame:
    return pd.read_csv(SCORES_PATH, parse_dates=["date"], dtype={"episode": "string"}).fillna({"episode": ""})


def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text())
