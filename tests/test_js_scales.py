"""The dashboard's own scale and path helpers (web/js/scales.js)."""
import json
import shutil
import subprocess

import pytest

from bulbula import config as cfg

NODE = shutil.which("node")
JS = cfg.ROOT / "web" / "js" / "scales.js"
pytestmark = pytest.mark.skipif(NODE is None or not JS.exists(), reason="node is not installed")

RUNNER = """
global.self = global;
require(process.argv[1]);
const S = self.Scales, iso = (d) => d.toISOString().slice(0, 10);
const data = [[0, 1], [1, 2], [2, null], [3, 3], [4, null], [5, 5], [6, 4]];
const x = (p) => p[0] * 10, y = (p) => 100 - p[1] * 10, ok = (p) => p[1] != null;
const years = S.utc().domain([new Date('2003-01-03'), new Date('2009-06-26')]).range([60, 940]);
const months = S.utc().domain([new Date('2007-01-05'), new Date('2008-09-26')]);
const lin = S.linear().domain([3, 4100]).range([50, 900]), lg = S.log().domain([10, 1000]).range([0, 200]);
console.log(JSON.stringify({
  ticks: [S.ticks(0, 1, 5), S.ticks(-3, 47, 5), S.ticks(0.12, 0.19, 4)],
  nice: [S.linear().domain([0.07, 0.93]).nice(5).domain(), S.linear().domain([-12, 187]).nice(5).domain()],
  linear: [lin(3), lin(4100), lin.invert(lin(1234.5))],
  log: [lg(10), lg(100), lg(1000), lg.invert(50)],
  years: years.ticks(9).map(iso), yearLabels: years.ticks(9).map(years.tickFormat()),
  months: months.ticks(7).map(iso), monthLabels: months.ticks(7).map(months.tickFormat()),
  utcEnds: [years(new Date('2003-01-03')), years(new Date('2009-06-26')), iso(years.invert(500))],
  line: S.linePath(data, x, y, ok), area: S.areaPath(data.slice(0, 2), x, y, 100, ok), empty: S.linePath([[0, null]], x, y, ok),
  nearest: [0, 2.4, 2.6, 6.5, 12.4, 12.6, 99].map((v) => S.nearestIndex([[1], [4], [9], [16]], v, (d) => d[0])),
}));
"""


@pytest.fixture(scope="module")
def out():
    res = subprocess.run([NODE, "-e", RUNNER, str(JS)], capture_output=True, text=True, timeout=60, check=True)
    return json.loads(res.stdout)


def test_linear_ticks_are_round_numbers_inside_the_domain(out):
    assert out["ticks"][0] == [0, 0.2, 0.4, 0.6, 0.8, 1]
    assert out["ticks"][1] == [0, 10, 20, 30, 40]
    assert out["ticks"][2] == [0.12, 0.14, 0.16, 0.18]
    assert out["nice"] == [[0, 1], [-50, 200]]


def test_scales_map_and_invert(out):
    assert out["linear"][:2] == [50, 900]
    assert out["linear"][2] == pytest.approx(1234.5)
    assert out["log"][:3] == pytest.approx([0, 100, 200])
    assert out["log"][3] == pytest.approx(10 ** 1.5)
    assert out["utcEnds"][:2] == [60, 940]
    assert out["utcEnds"][2] == "2006-03-31"                     # halfway between the two ends, 1,183 days in


def test_calendar_ticks_fall_on_year_and_quarter_starts(out):
    assert out["years"] == [f"{y}-01-01" for y in range(2004, 2010)]
    assert out["yearLabels"] == [str(y) for y in range(2004, 2010)]
    assert out["months"] == ["2007-04-01", "2007-07-01", "2007-10-01", "2008-01-01", "2008-04-01", "2008-07-01"]
    assert out["monthLabels"] == ["Apr", "Jul", "Oct", "2008", "Apr", "Jul"]


def test_paths_break_at_missing_points(out):
    assert out["line"] == "M0,90L10,80M30,70ZM50,50L60,60"       # a lone point is closed so it still draws
    assert out["area"] == "M0,90L10,80L10,100L0,100Z"
    assert out["empty"] is None


def test_nearest_index_picks_the_closest_point(out):
    assert out["nearest"] == [0, 0, 1, 2, 2, 3, 3]
