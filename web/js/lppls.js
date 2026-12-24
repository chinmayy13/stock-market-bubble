/* LPPLS calibration in the browser.
 *
 * A line-for-line port of the Python engine (src/bulbula/lppls.py): the
 * Filimonov-Sornette linearisation plus differential evolution over
 * (tc, m, omega).  Loaded as a plain script so it works on the page and inside
 * the Web Worker.  Time is normalised per window: the last observation is 0,
 * the first about -1, and tc is in window lengths after the last observation.
 */
(function (root) {
  'use strict';
  const EPS = 1e-9;
  const FILTER = { m: [0.01, 1.2], omega: [2, 25], tc: [-0.05, 0.10], minOsc: 2.5, minDamping: 0.8, minR2: 0.90 };
  const SEARCH = { tc: [-0.2, 0.2], m: [0, 2], w: [1, 50] };

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Solve the 4x4 normal equations in place (Gaussian elimination, partial pivoting).
  function solve4(M, b) {
    const n = 4;
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      if (Math.abs(M[p][c]) < 1e-300) return null;
      if (p !== c) { const t = M[p]; M[p] = M[c]; M[c] = t; const tb = b[p]; b[p] = b[c]; b[c] = tb; }
      for (let r = c + 1; r < n; r++) {
        const f = M[r][c] / M[c][c];
        if (f === 0) continue;
        for (let k = c; k < n; k++) M[r][k] -= f * M[c][k];
        b[r] -= f * b[c];
      }
    }
    const x = [0, 0, 0, 0];
    for (let r = n - 1; r >= 0; r--) {
      let s = b[r];
      for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
      x[r] = s / M[r][r];
    }
    return x;
  }

  // Closed-form linear step for one candidate.  y must be centred.
  function linearStep(y, tau, yy, tc, m, w, wantBeta) {
    const n = y.length;
    let Sf = 0, Sg = 0, Sh = 0, Sff = 0, Sfg = 0, Sfh = 0, Sgg = 0, Sgh = 0, Shh = 0;
    let Sy = 0, Sfy = 0, Sgy = 0, Shy = 0;
    for (let i = 0; i < n; i++) {
      const ln = Math.log(Math.abs(tc - tau[i]) + EPS);
      const f = Math.exp(m * ln), a = w * ln;
      const g = f * Math.cos(a), h = f * Math.sin(a), v = y[i];
      Sf += f; Sg += g; Sh += h;
      Sff += f * f; Sfg += f * g; Sfh += f * h; Sgg += g * g; Sgh += g * h; Shh += h * h;
      Sy += v; Sfy += f * v; Sgy += g * v; Shy += h * v;
    }
    const ridge = 1e-10 * (n + Sff + Sgg + Shh);
    const M = [
      [n + ridge, Sf, Sg, Sh],
      [Sf, Sff + ridge, Sfg, Sfh],
      [Sg, Sfg, Sgg + ridge, Sgh],
      [Sh, Sfh, Sgh, Shh + ridge],
    ];
    const rhs = [Sy, Sfy, Sgy, Shy];
    const beta = solve4(M, rhs.slice());
    if (!beta) return { sse: Infinity, beta: null };
    const sse = Math.max(yy - (beta[0] * Sy + beta[1] * Sfy + beta[2] * Sgy + beta[3] * Shy), 0);
    return wantBeta ? { sse, beta } : { sse };
  }

  function diagnose(yc, tau, mean, L, p, sse, beta) {
    const [tc, m, w] = p, n = yc.length;
    let sst = 0;
    for (let i = 0; i < n; i++) sst += yc[i] * yc[i];
    const C = Math.hypot(beta[2], beta[3]);
    const tcPos = Math.max(tc, 1 / L);
    // pure power-law fit at the same (tc, m) to measure what the oscillation adds
    let fb = 0; const f = new Float64Array(n);
    for (let i = 0; i < n; i++) { f[i] = Math.exp(m * Math.log(Math.abs(tc - tau[i]) + EPS)); fb += f[i]; }
    fb /= n;
    let sfy = 0, sff = 0;
    for (let i = 0; i < n; i++) { const d = f[i] - fb; sfy += d * yc[i]; sff += d * d; }
    const slope = sfy / Math.max(sff, 1e-18);
    let ssePl = 0;
    for (let i = 0; i < n; i++) { const e = yc[i] - slope * (f[i] - fb); ssePl += e * e; }
    const rec = {
      window: L, tc, tc_weeks: tc * L, m, w,
      A: beta[0] + mean, B: beta[1], C1: beta[2], C2: beta[3],
      r2: 1 - sse / Math.max(sst, 1e-18), rmse: Math.sqrt(sse / n),
      oscillations: (w / (2 * Math.PI)) * Math.log((tcPos + 1) / tcPos),
      damping: (m * Math.abs(beta[1])) / Math.max(w * C, 1e-18),
      lp_gain: Math.min(1, Math.max(0, 1 - sse / Math.max(ssePl, 1e-18))),
    };
    rec.qualified = qualify(rec);
    return rec;
  }

  /* +1 qualified positive bubble, -1 qualified negative bubble, 0 otherwise. */
  function qualify(r, flt) {
    flt = flt || FILTER;
    const ok = r.m >= flt.m[0] && r.m <= flt.m[1] && r.w >= flt.omega[0] && r.w <= flt.omega[1]
      && r.tc >= flt.tc[0] && r.tc <= flt.tc[1] && r.oscillations >= flt.minOsc
      && r.damping >= flt.minDamping && r.r2 >= flt.minR2;
    return ok ? (r.B < 0 ? 1 : -1) : 0;
  }

  /* Which filters a fit passes, for the lab's checklist. */
  function checks(r, flt) {
    flt = flt || FILTER;
    return [
      { key: 'm', label: 'Exponent m in [0.01, 1.2]', pass: r.m >= flt.m[0] && r.m <= flt.m[1], value: r.m },
      { key: 'w', label: 'Frequency \u03c9 in [2, 25]', pass: r.w >= flt.omega[0] && r.w <= flt.omega[1], value: r.w },
      { key: 'tc', label: 'Critical time within \u22125% to +10% of the window', pass: r.tc >= flt.tc[0] && r.tc <= flt.tc[1], value: r.tc },
      { key: 'osc', label: 'At least 2.5 oscillations', pass: r.oscillations >= flt.minOsc, value: r.oscillations },
      { key: 'damp', label: 'Damping at least 0.8', pass: r.damping >= flt.minDamping, value: r.damping },
      { key: 'r2', label: 'Fit explains at least 90% of variance', pass: r.r2 >= flt.minR2, value: r.r2 },
      { key: 'b', label: 'B < 0 (accelerating upward)', pass: r.B < 0, value: r.B },
    ];
  }

  function prepare(y, L) {
    const seg = y.slice(y.length - L);
    let mean = 0;
    for (let i = 0; i < L; i++) mean += seg[i];
    mean /= L;
    const yc = new Float64Array(L), tau = new Float64Array(L);
    let yy = 0;
    for (let i = 0; i < L; i++) { yc[i] = seg[i] - mean; tau[i] = (i - (L - 1)) / L; yy += yc[i] * yc[i]; }
    return { yc, tau, yy, mean };
  }

  /* Differential evolution (current-to-best/1/bin with dithered step). */
  function fitWindow(y, L, opts) {
    opts = opts || {};
    const pop = opts.pop || 40, gens = opts.generations || 45;
    const rnd = mulberry32(opts.seed != null ? opts.seed : 12345 + L);
    const { yc, tau, yy, mean } = prepare(y, L);
    const lo = [SEARCH.tc[0], SEARCH.m[0], SEARCH.w[0]], hi = [SEARCH.tc[1], SEARCH.m[1], SEARCH.w[1]];
    const P = [], cost = new Float64Array(pop);
    const k = Math.floor(pop / 3);
    for (let s = 0; s < pop; s++) {
      const x = s < k
        ? [0.10 * rnd(), 0.1 + 0.8 * rnd(), 4 + 11 * rnd()]
        : [lo[0] + (hi[0] - lo[0]) * rnd(), lo[1] + (hi[1] - lo[1]) * rnd(), lo[2] + (hi[2] - lo[2]) * rnd()];
      P.push(x);
      cost[s] = linearStep(yc, tau, yy, x[0], x[1], x[2]).sse;
    }
    for (let g = 0; g < gens; g++) {
      let b = 0;
      for (let s = 1; s < pop; s++) if (cost[s] < cost[b]) b = s;
      const best = P[b].slice();
      for (let s = 0; s < pop; s++) {
        const r1 = P[Math.floor(rnd() * pop)], r2 = P[Math.floor(rnd() * pop)];
        const F = 0.4 + 0.5 * rnd(), force = Math.floor(rnd() * 3), x = P[s], t = [0, 0, 0];
        for (let d = 0; d < 3; d++) {
          let v = (rnd() < 0.9 || d === force) ? x[d] + F * (best[d] - x[d]) + F * (r1[d] - r2[d]) : x[d];
          if (v < lo[d]) v = 2 * lo[d] - v;
          if (v > hi[d]) v = 2 * hi[d] - v;
          t[d] = Math.min(hi[d], Math.max(lo[d], v));
        }
        const c = linearStep(yc, tau, yy, t[0], t[1], t[2]).sse;
        if (c < cost[s]) { P[s] = t; cost[s] = c; }
      }
    }
    let b = 0;
    for (let s = 1; s < pop; s++) if (cost[s] < cost[b]) b = s;
    const fin = linearStep(yc, tau, yy, P[b][0], P[b][1], P[b][2], true);
    return diagnose(yc, tau, mean, L, P[b], fin.sse, fin.beta);
  }

  function fitWindows(y, windows, opts) {
    return windows.filter(L => L <= y.length).map(L => fitWindow(y, L, opts));
  }

  /* Solve only the linear parameters for hand-chosen (tc, m, w). */
  function fitLinear(y, L, tc, m, w) {
    const { yc, tau, yy, mean } = prepare(y, L);
    const fin = linearStep(yc, tau, yy, tc, m, w, true);
    if (!fin.beta) return null;
    return diagnose(yc, tau, mean, L, [tc, m, w], fin.sse, fin.beta);
  }

  /* Model log-price at offsets j = -(nObs-1) .. ahead from the last observation. */
  function curve(rec, nObs, ahead) {
    ahead = ahead || 0;
    const out = [];
    for (let j = -(nObs - 1); j <= ahead; j++) {
      const tau = j / rec.window;
      if (tau >= rec.tc - 0.5 / rec.window) { out.push(null); continue; }
      const ln = Math.log(Math.abs(rec.tc - tau) + EPS), f = Math.exp(rec.m * ln), a = rec.w * ln;
      out.push(rec.A + rec.B * f + rec.C1 * f * Math.cos(a) + rec.C2 * f * Math.sin(a));
    }
    return out;
  }

  root.LPPLS = { FILTER, SEARCH, fitWindow, fitWindows, fitLinear, curve, qualify, checks };
})(typeof self !== 'undefined' ? self : this);
