import warnings

import numpy as np
import pandas as pd
import pytest

from bulbula import config as cfg
from bulbula import model
from bulbula.indicators import FEATURES, INDICATORS, SIGN
from conftest import needs_model


def test_signed_logit_respects_the_constraints():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((600, 3))
    # feature 0 helps, feature 1 hurts (but is constrained to be non-negative), feature 2 is free
    z = 1.5 * X[:, 0] - 1.5 * X[:, 1] - 1.0 * X[:, 2] - 1.0
    y = (rng.random(600) < 1 / (1 + np.exp(-z))).astype(int)
    m = model.SignedLogit(signs=(1, 1, 0), C=1.0).fit(X, y)
    assert m.coef_[0, 0] > 0.5
    assert m.coef_[0, 1] == pytest.approx(0.0, abs=1e-9)       # pinned at the bound
    assert m.coef_[0, 2] < -0.3
    p = m.predict_proba(X)
    assert p.shape == (600, 2) and np.allclose(p.sum(1), 1.0)


def test_signed_logit_matches_unconstrained_logistic_when_free():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(1)
    X = rng.standard_normal((800, 4))
    y = (X[:, 0] - 0.5 * X[:, 1] + 0.3 * rng.standard_normal(800) > 0.8).astype(int)
    ours = model.SignedLogit(signs=None, C=0.3).fit(X, y)
    with warnings.catch_warnings():                       # newer scikit-learn renames C; the value is the same
        warnings.simplefilter("ignore", FutureWarning)
        ref = LogisticRegression(C=0.3, class_weight="balanced", max_iter=5000).fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, atol=2e-3)
    np.testing.assert_allclose(ours.intercept_, ref.intercept_, atol=2e-3)


def _signal_data(n=1500, seed=2):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, len(FEATURES)))
    y = (X[:, FEATURES.index("runup_52")] + 0.5 * rng.standard_normal(n) > 1.2).astype(int)
    dates = pd.date_range("1950-01-06", periods=n, freq="W-FRI").to_numpy()
    return X, y, dates


def test_committee_stacks_with_non_negative_weights():
    X, y, dates = _signal_data()
    com = model.make_model().fit(X, y, dates=dates)
    assert com.stacked_
    assert com.keys_ == [i["key"] for i in INDICATORS]
    assert (com.weights_ >= 0).all()
    assert com.keys_[int(np.argmax(com.weights_))] == "runup"      # the indicator that carries the signal
    votes = com.votes(X)
    assert votes.shape == (len(y), 7) and ((votes > 0) & (votes < 1)).all()
    # the score is exactly the weighted sum of the votes' log-odds
    z = np.log(np.clip(votes, 1e-4, 1 - 1e-4) / (1 - np.clip(votes, 1e-4, 1 - 1e-4))) @ com.weights_ + com.intercept_
    np.testing.assert_allclose(com.predict_proba(X)[:, 1], 1 / (1 + np.exp(-z)), atol=1e-12)


def test_committee_falls_back_to_equal_votes_without_dates():
    X, y, _ = _signal_data(n=600)
    com = model.make_model().fit(X, y)
    assert not com.stacked_
    np.testing.assert_allclose(com.weights_, 1 / 7)
    assert com.intercept_ == 0.0


def test_committee_is_monotone_in_every_signed_feature():
    X, y, dates = _signal_data()
    com = model.make_model().fit(X, y, dates=dates)
    base = np.tile(np.median(X, axis=0), (25, 1))
    for f in FEATURES:
        if SIGN[f] == 0:
            continue
        grid = base.copy()
        grid[:, FEATURES.index(f)] = np.linspace(-3, 3, 25)
        p = com.predict_proba(grid)[:, 1]
        assert (np.diff(p) * SIGN[f] >= -1e-9).all(), f


def test_time_blocks_leave_an_embargo_around_each_block():
    dates = pd.date_range("1950-01-06", periods=1500, freq="W-FRI")
    seen = np.zeros(len(dates), dtype=int)
    for tr, te in model.time_blocks(dates.to_numpy()):
        seen += te
        t0, t1 = dates[te].min(), dates[te].max()
        near = (dates >= t0 - model.EMBARGO) & (dates <= t1 + model.EMBARGO)
        assert not tr[near].any()
        assert tr.any()
    assert set(seen) == {1}


def test_metrics_on_a_known_confusion_matrix():
    y = np.array([1] * 10 + [0] * 90)
    p = np.array([0.9] * 8 + [0.1] * 2 + [0.9] * 9 + [0.1] * 81)
    m = model.classification_metrics(y, p)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (8, 2, 9, 81)
    assert m["sensitivity"] == pytest.approx(0.8)
    assert m["specificity"] == pytest.approx(0.9)
    assert m["balanced_accuracy"] == pytest.approx(0.85)
    assert m["accuracy"] == pytest.approx(0.89)
    assert m["precision"] == pytest.approx(8 / 17)


def _toy_panel() -> pd.DataFrame:
    dates = pd.date_range("1890-01-03", str(model.DEV_END.date()), freq="26W-FRI")     # the development sample
    df = pd.DataFrame({"series": "djia", "date": dates, "idx": np.arange(len(dates)) * 26,
                       "label": 0, "resolved": True, "episode": "", "weeks_to_peak": np.nan})
    for f in FEATURES:
        df[f] = 0.0
    return df


def test_era_folds_are_purged_and_cover_each_era_once():
    df = _toy_panel()
    seen = np.zeros(len(df), dtype=int)
    for name, tr, te in model.era_folds(df):
        seen += te
        assert not (tr & te).any()
        t0, t1 = df.loc[te, "date"].min(), df.loc[te, "date"].max()
        gap_before = (t0 - df.loc[tr & (df["date"] < t0).to_numpy(), "date"]).min()
        gap_after = (df.loc[tr & (df["date"] > t1).to_numpy(), "date"] - t1).min()
        for gap in (gap_before, gap_after):
            if pd.notna(gap):
                assert gap > pd.Timedelta(weeks=cfg.CV_EMBARGO_WEEKS)
    assert set(seen) == {1}
    assert cfg.CV_EMBARGO_WEEKS == cfg.GREY_BEFORE + cfg.CRASH_HORIZON
    # the eras end where the development sample does, so no fold reaches into the holdout
    assert model.DEV_END <= pd.Timestamp(cfg.CV_ERAS[-1][2]) <= pd.Timestamp(cfg.TRAIN_CUTOFF)


def test_case_table_applies_one_rule_to_bubbles_and_normal_blocks():
    n = 120
    df = pd.DataFrame({
        "series": "djia", "idx": np.arange(n) * 2, "date": pd.date_range("1950-01-06", periods=n, freq="2W-FRI"),
        "label": 0, "episode": "", "oof": 0.1,
    })
    df.loc[40:53, ["label", "episode"]] = [1, "djia:1953-01-01"]        # one bubble case, 14 snapshots
    df.loc[[44, 50], "oof"] = 0.8                                       # two alarms inside the bubble
    df.loc[[5], "oof"] = 0.9                                            # a lone alarm: not enough to flag
    df.loc[[100, 101, 102], "oof"] = 0.7                                # a false alarm cluster
    cases = model.case_table(df)
    m = model.case_metrics(cases)
    assert m["bubble_cases"] == 1 and m["tp"] == 1
    assert m["fp"] == 1
    assert m["normal_cases"] == cases["kind"].eq(0).sum() >= 7
    assert m["sensitivity"] == 1.0
    assert m["balanced_accuracy"] == pytest.approx((1 + m["tn"] / m["normal_cases"]) / 2)


def _synthetic_panel(start="1960-01-01", end="1992-12-25", seed=0) -> pd.DataFrame:
    """Two markets, a 26-week pre-crash zone every five years, signal in run-up and stretch."""
    rng = np.random.default_rng(seed)
    frames = []
    for sid in ("djia", "nifty50"):
        dates = pd.date_range(start, end, freq="2W-FRI")
        n = len(dates)
        df = pd.DataFrame({"series": sid, "date": dates, "idx": np.arange(n) * 2, "label": 0,
                           "resolved": True, "episode": "", "weeks_to_peak": np.nan})
        X = rng.standard_normal((n, len(FEATURES)))
        for i0 in range(60, n - 20, 130):
            df.loc[i0:i0 + 13, "label"] = 1
            df.loc[i0:i0 + 13, "episode"] = f"{sid}:{dates[i0 + 13].date()}"
            X[i0:i0 + 14, FEATURES.index("runup_52")] += 2.0
            X[i0:i0 + 14, FEATURES.index("stretch_208")] += 1.5
        for j, f in enumerate(FEATURES):
            df[f] = X[:, j]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def walked():
    panel = _synthetic_panel()
    panel.loc[(panel["date"] >= "1964-01-01") & (panel["date"] < "1964-07-01"), "resolved"] = False
    out, history, live = model.walk_forward(panel, n_jobs=1)
    return panel, out, history, live


def test_walk_forward_only_trains_on_settled_history(walked):
    panel, out, history, live = walked
    lab = model.labelled(panel)
    assert [h["year"] for h in history][:3] == [1970, 1975, 1980]        # every five years before 1985
    assert [h["year"] for h in history][3:] == list(range(1985, 1993))   # then every year
    for h in history:
        cutoff = pd.Timestamp(f"{h['year']}-01-01") - model.EMBARGO
        assert pd.Timestamp(h["train_end"]) <= cutoff
        # exactly the labelled rows up to the cutoff: unresolved weeks are left out
        assert h["train_rows"] == int((lab & (panel["date"] <= cutoff)).sum())
        assert h["train_rows"] < int((panel["date"] <= cutoff).sum())
    # a week can only be scored by a model fitted before it
    first = pd.Timestamp(f"{history[0]['year']}-01-01")
    assert out.loc[panel["date"] < first, "score"].isna().all()
    assert out.loc[panel["date"] >= first, "score"].notna().all()
    assert out["score"].dropna().between(0, 1).all()


def test_walk_forward_scores_separate_the_planted_bubbles(walked):
    panel, out, _, _ = walked
    scored = out["score"].notna()
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(panel.loc[scored, "label"], out.loc[scored, "score"]) > 0.9


def test_the_live_model_is_the_newest_refit(walked):
    panel, out, history, live = walked
    assert live["refit_year"] == history[-1]["year"] == 1992
    assert live["train_end"] == history[-1]["train_end"]
    rows = panel["date"].dt.year == 1992
    p = live["model"].predict_proba(panel.loc[rows, FEATURES].to_numpy())[:, 1]
    np.testing.assert_allclose(p, out.loc[rows, "score"].to_numpy(), atol=1e-12)
    votes = live["model"].votes(panel.loc[rows, FEATURES].to_numpy())
    np.testing.assert_allclose(votes[:, live["model"].keys_.index("runup")], out.loc[rows, "vote_runup"].to_numpy(), atol=1e-12)


def test_development_and_holdout_are_a_full_label_horizon_apart():
    dates = pd.date_range("2014-01-03", "2025-12-26", freq="2W-FRI")
    df = pd.DataFrame({"series": "nifty50", "date": dates, "idx": np.arange(len(dates)) * 2,
                       "label": 0, "resolved": True, "episode": "", "weeks_to_peak": np.nan})
    for f in FEATURES:
        df[f] = 0.0
    dev, hold = model.development(df), model.holdout_rows(df)
    assert dev.any() and hold.any() and not (dev & hold).any()
    assert df.loc[dev, "date"].max() <= model.DEV_END
    assert df.loc[hold, "date"].min() > pd.Timestamp(cfg.TRAIN_CUTOFF)
    # the label of the last development week was settled before the holdout begins
    assert model.DEV_END + pd.Timedelta(weeks=cfg.GREY_BEFORE + cfg.CRASH_HORIZON) <= pd.Timestamp(cfg.TRAIN_CUTOFF)
    assert df.loc[hold, "date"].min() - df.loc[dev, "date"].max() > model.EMBARGO


@needs_model
def test_saved_bundle_is_the_live_model_and_matches_the_stored_scores():
    bundle, metrics, scores = model.load_model(), model.load_metrics(), model.load_scores()
    assert bundle["refit_year"] == metrics["live"]["refit_year"] == metrics["walk_forward"]["weight_history"][-1]["year"]
    assert bundle["trained_through"] == metrics["live"]["train_end"]
    assert list(bundle["features"]) == list(FEATURES)
    # the newest stored walk-forward scores are reproduced by the saved model
    rows = scores[(scores["date"].dt.year == bundle["refit_year"]) & scores["score"].notna()]
    assert len(rows) > 100
    p = bundle["model"].predict_proba(rows[FEATURES].to_numpy())[:, 1]
    np.testing.assert_allclose(p, rows["score"].to_numpy(), atol=1e-6)           # scores are stored to six decimals
    # the frozen model that is judged on the holdout never saw a week after DEV_END
    assert pd.Timestamp(metrics["train_end"]) <= model.DEV_END
    assert pd.Timestamp(metrics["holdout"]["first"]) > pd.Timestamp(cfg.TRAIN_CUTOFF)
