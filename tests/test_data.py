import gzip
import json

import numpy as np
import pandas as pd

from bulbula import config as cfg
from bulbula.data import reconstruct, sources, store
from conftest import needs_data


def test_candle_decoder_reverses_the_delta_encoding():
    # newest first; the first element is absolute, each later one is (previous - current); prices x100
    day = 86_400_000
    t0 = pd.Timestamp("2023-11-14T18:30:00Z").value // 10**6          # midnight IST on 15 Nov, in UTC
    arrays = [[t0, day, day], [10000, 100, 100], [10100, 100, 100], [9900, 100, 100],
              [10050, 50, 50], [5, 0, 0]]
    df = sources._decode_candles(gzip.compress(json.dumps(arrays).encode()))
    assert df["date"].dt.strftime("%Y-%m-%d").tolist() == ["2023-11-15", "2023-11-14", "2023-11-13"]
    assert df["close"].tolist() == [100.5, 100.0, 99.5]
    assert df["high"].tolist() == [101.0, 100.0, 99.0]
    assert df["volume"].tolist() == [5, 5, 5]


def test_reconstructed_paths_pass_through_their_anchors():
    for rid, item in reconstruct.load_reconstructed().items():
        w, a = item["weekly"], item["anchors"]
        assert w.index.is_monotonic_increasing and (w > 0).all()
        # the interpolation never overshoots the published quotes
        assert w.max() <= a.max() * 1.0001 and w.min() >= a.min() * 0.9999
        assert item["meta"]["source"]


def test_catalogue_covers_1700_to_2021():
    cat = reconstruct.catalogue()
    years = [int(a["anchors"][0][0][:4]) for a in cat["reconstructed"]] + [n["year"] for n in cat["narrative"]]
    assert min(years) <= 1720
    assert {"named", "case_studies", "reconstructed", "narrative"} <= set(cat)


def test_series_registry_is_consistent():
    assert set(cfg.PANEL_IDS) <= set(cfg.SERIES) and set(cfg.MONITOR_IDS) <= set(cfg.SERIES)
    assert all(cfg.SERIES[s].region == "India" for s in cfg.MONITOR_IDS)
    assert cfg.WINDOWS[0] == 52 and cfg.WINDOWS[-1] == 208 and len(cfg.WINDOWS) == 13


@needs_data
def test_weekly_series_are_clean():
    for sid in cfg.PANEL_IDS:
        w = store.load_weekly(sid)
        assert w.index.is_monotonic_increasing and w.index.is_unique
        assert (w > 0).all() and w.notna().all()
        assert w.index.day_of_week.unique().tolist() == [4]            # Fridays


@needs_data
def test_known_index_levels():
    d = store.load_daily("nifty50")
    assert abs(d.loc["2008-01-08"] - 6287.85) < 1.0                  # the January 2008 closing high
    assert abs(d.loc["2020-03-23"] - 7610.25) < 1.0                  # the Covid low


@needs_data
def test_splices_are_repaired():
    for sid in cfg.SPLICES:
        r = np.log(store.load_daily(sid)).diff().abs()
        for date, _ in cfg.SPLICES[sid]:
            assert r.loc[date] < 0.15, (sid, date)
