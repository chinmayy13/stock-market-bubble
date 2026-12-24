/* Scales, ticks and path builders for the charts. Small on purpose: the dashboard needs
 * linear, log and calendar axes, a line and an area with gaps, and a nearest-point search.
 */
(function (root) {
  'use strict';
  const DAY = 864e5;

  // tick step of 1, 2 or 5 times a power of ten that gives about `count` ticks
  function tickStep(lo, hi, count) {
    const raw = (hi - lo) / Math.max(1, count), p = Math.pow(10, Math.floor(Math.log10(raw))), e = raw / p;
    return (e >= Math.sqrt(50) ? 10 : e >= Math.sqrt(10) ? 5 : e >= Math.SQRT2 ? 2 : 1) * p;
  }
  function ticks(lo, hi, count) {
    if (!(hi > lo)) return [lo];
    const step = tickStep(lo, hi, count), out = [];
    for (let i = Math.ceil(lo / step - 1e-9); i <= Math.floor(hi / step + 1e-9); i++) out.push(+(i * step).toPrecision(12));
    return out;
  }

  // a scale maps a domain interval onto a pixel interval through a transform (identity or log)
  function scale(fwd, inv, wrap) {
    let d = [0, 1], r = [0, 1];
    const span = () => fwd(+d[1]) - fwd(+d[0]);
    const sc = (v) => r[0] + ((fwd(+v) - fwd(+d[0])) / span()) * (r[1] - r[0]);
    sc.domain = (x) => (x ? ((d = [x[0], x[1]]), sc) : d.slice());
    sc.range = (x) => (x ? ((r = [x[0], x[1]]), sc) : r.slice());
    sc.invert = (px) => wrap(inv(fwd(+d[0]) + ((px - r[0]) / (r[1] - r[0])) * span()));
    return sc;
  }
  function linear() {
    const sc = scale((v) => v, (v) => v, (v) => v);
    sc.ticks = (n) => ticks(sc.domain()[0], sc.domain()[1], n || 5);
    // widen the domain to round numbers; repeated until the step settles, because widening can change it
    sc.nice = (n) => {
      let last = null;
      for (let pass = 0; pass < 10; pass++) {
        const [a, b] = sc.domain();
        if (!(b > a)) break;
        const step = tickStep(a, b, n || 5);
        if (step === last) break;
        sc.domain([+(Math.floor(a / step + 1e-9) * step).toPrecision(12), +(Math.ceil(b / step - 1e-9) * step).toPrecision(12)]);
        last = step;
      }
      return sc;
    };
    sc.tickFormat = () => (v) => String(v);
    return sc;
  }
  function log() { return scale(Math.log, Math.exp, (v) => v); }

  // calendar scale in UTC: ticks on week, month, quarter or year boundaries
  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  function utc() {
    const sc = scale((v) => v, (v) => v, (v) => new Date(v));
    sc.ticks = (n) => {
      const a = +sc.domain()[0], b = +sc.domain()[1], out = [];
      if (!(b > a)) return [new Date(a)];
      const target = (b - a) / Math.max(1, n || 6);
      const table = [['week', 7 * DAY, 1], ['month', 30 * DAY, 1], ['month', 91 * DAY, 3], ['year', 365 * DAY, 1]];
      let i = table.findIndex((t) => t[1] > target);
      if (i < 0) {                                           // more than a year apart: every 1, 2, 5, 10 ... years
        const step = Math.max(1, tickStep(a / (365.25 * DAY), b / (365.25 * DAY), n || 6));
        for (let y = Math.ceil(new Date(a).getUTCFullYear() / step) * step; ; y += step) {
          const t = Date.UTC(y, 0, 1);
          if (t > b) break;
          if (t >= a) out.push(new Date(t));
        }
        return out;
      }
      if (i > 0 && target / table[i - 1][1] < table[i][1] / target) i--;   // the nearer of the two neighbours
      const [unit, , step] = table[i], start = new Date(a);
      if (unit === 'week') {
        let t = Date.UTC(start.getUTCFullYear(), start.getUTCMonth(), start.getUTCDate());
        t += ((8 - new Date(t).getUTCDay()) % 7) * DAY;      // first Monday
        for (; t <= b; t += 7 * DAY) if (t >= a) out.push(new Date(t));
      } else if (unit === 'month') {
        for (let mth = Math.ceil(start.getUTCMonth() / step) * step, y = start.getUTCFullYear(); ; mth += step) {
          const t = Date.UTC(y, mth, 1);
          if (t > b) break;
          if (t >= a) out.push(new Date(t));
        }
      } else {
        for (let y = start.getUTCFullYear(); ; y++) {
          const t = Date.UTC(y, 0, 1);
          if (t > b) break;
          if (t >= a) out.push(new Date(t));
        }
      }
      return out;
    };
    sc.tickFormat = () => (v) => {
      const t = new Date(v);
      if (t.getUTCMonth() === 0 && t.getUTCDate() === 1) return String(t.getUTCFullYear());
      if (t.getUTCDate() === 1) return MONTHS[t.getUTCMonth()];
      return `${t.getUTCDate()} ${MONTHS[t.getUTCMonth()]}`;
    };
    return sc;
  }

  // path through the defined points, broken wherever one is missing
  function runs(data, defined) {
    const out = [];
    let cur = null;
    for (const p of data) {
      if (defined(p)) { if (!cur) out.push((cur = [])); cur.push(p); } else cur = null;
    }
    return out;
  }
  const pt = (x, y) => `${+x.toFixed(2)},${+y.toFixed(2)}`;
  function linePath(data, x, y, defined) {
    const d = runs(data, defined).map((run) => 'M' + run.map((p) => pt(x(p), y(p))).join('L') + (run.length === 1 ? 'Z' : '')).join('');
    return d || null;
  }
  function areaPath(data, x, y, base, defined) {
    const d = runs(data, defined).map((run) =>
      'M' + run.map((p) => pt(x(p), y(p))).join('L') + 'L' + pt(x(run[run.length - 1]), base) + 'L' + pt(x(run[0]), base) + 'Z').join('');
    return d || null;
  }

  // index of the element of sorted `data` whose key is closest to `x`
  function nearestIndex(data, x, key) {
    let lo = 0, hi = data.length;
    while (lo < hi) { const mid = (lo + hi) >>> 1; if (key(data[mid]) < x) lo = mid + 1; else hi = mid; }
    if (lo >= data.length) return data.length - 1;
    return lo > 0 && x - key(data[lo - 1]) < key(data[lo]) - x ? lo - 1 : lo;
  }

  root.Scales = { ticks, tickStep, linear, log, utc, linePath, areaPath, nearestIndex };
})(typeof self !== 'undefined' ? self : this);
