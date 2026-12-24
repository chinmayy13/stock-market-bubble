/* LPPL lab: calibrate the model in the browser, on real prices or on a bubble you design. */
(function () {
  'use strict';
  const B = window.B, { h, fmt } = B;
  const WEEK = 7 * 864e5, SYN_L = 156;
  const FAIL = { m: 'exponent', w: 'frequency', tc: 'critical time', osc: 'oscillations', damp: 'damping', r2: 'fit', b: 'direction' };

  // one background worker; a new job replaces a running one
  let worker = null, jobId = 0;
  function fitJob(y, windows, onProgress) {
    const id = ++jobId;
    return new Promise((resolve) => {
      const local = () => {                                   // fallback when workers are unavailable
        const fits = windows.filter((L) => L <= y.length).map((L) => { const r = window.LPPLS.fitWindow(y, L, {}); r.checks = window.LPPLS.checks(r); return r; });
        resolve({ fits, threaded: false });
      };
      try {
        if (worker) worker.terminate();
        worker = new Worker('js/worker.js');
        worker.onmessage = (e) => {
          if (e.data.id !== id) return;
          if (e.data.done) resolve({ fits: e.data.fits, threaded: true });
          else if (onProgress) onProgress(e.data.progress / e.data.total);
        };
        worker.onerror = () => { worker = null; if (id === jobId) local(); };
        worker.postMessage({ id, y, windows, opts: {} });
      } catch (err) { worker = null; local(); }
    });
  }
  // small seeded generator so a synthetic bubble can be reproduced
  function rng(seed) {
    let a = seed >>> 0;
    const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    return () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u());
  }
  const checkList = (rec) => h('ul', { class: 'checks' }, (rec.checks || window.LPPLS.checks(rec)).map((c) =>
    h('li', {}, B.icon(c.pass ? 'yes' : 'no', c.pass ? 'var(--good)' : 'var(--crit)'), h('span', { text: c.label }), h('span', { class: 'mono', text: fmt.num(c.value, Math.abs(c.value) < 10 ? 2 : 1) }))));

  B.view('lab', {
    title: 'LPPL lab',
    data: ['summary'],
    async render(root, S) {
      const st = B.state.lab;
      if (!['real', 'synthetic'].includes(st.mode)) st.mode = 'real';
      if (!S.series.some((x) => x.id === st.series)) st.series = 'nifty50';
      if (!(st.seed > 0)) st.seed = 7;
      if (st.noise == null) st.noise = 1.5;
      if (st.amp == null) st.amp = 0.03;
      if (!(st.tcw > 0)) st.tcw = 8;
      B.cleanup = () => { jobId++; if (worker) { worker.terminate(); worker = null; } };

      root.appendChild(B.head('LPPL lab', 'Fit a bubble yourself',
        'The log-periodic power law singularity model says that in a bubble the log price climbs faster and faster toward a critical time, wobbling in oscillations that speed up as that time nears. This page runs the same calibration as the Python engine, live in your browser.'));

      root.appendChild(B.card('The model', null,
        h('div', { class: 'formula', text: 'ln p(t) = A + B\u00b7(tc \u2212 t)^m + (tc \u2212 t)^m \u00b7 [ C1\u00b7cos(\u03c9\u00b7ln(tc \u2212 t)) + C2\u00b7sin(\u03c9\u00b7ln(tc \u2212 t)) ]' }),
        h('div', { class: 'grid g-3' },
          h('p', { class: 'note' }, h('strong', { text: 'tc, the critical time. ' }), 'The date the growth rate would become infinite. It marks the most likely end of the regime, which is usually a crash but can be a plateau.'),
          h('p', { class: 'note' }, h('strong', { text: 'm, the exponent. ' }), 'Between 0 and 1 the price accelerates toward tc. B must be negative for the price to be rising into it.'),
          h('p', { class: 'note' }, h('strong', { text: '\u03c9, the log-frequency. ' }), 'How fast the oscillations bunch up. C1 and C2 set their size and phase.')),
        h('p', { class: 'note', text: `For any trial values of tc, m and \u03c9 the other four parameters have an exact least-squares solution, so the search runs over three numbers only (Filimonov and Sornette, 2013). Differential evolution explores them with 40 candidates for 45 generations. A fit counts as a bubble signature only if it passes every filter listed beside the chart.` })));

      const modes = h('div', { class: 'chips', role: 'group', 'aria-label': 'Data to fit' });
      const body = h('div', { class: 'grid' });
      root.append(modes, body);
      const drawModes = () => B.clear(modes).append(...[['real', 'Real index'], ['synthetic', 'Synthetic bubble']].map(([k, label]) => {
        const b = h('button', { class: 'chip', type: 'button', 'aria-pressed': String(st.mode === k), text: label });
        b.addEventListener('click', () => { st.mode = k; drawModes(); show(); });
        return b;
      }));

      const slider = (label, key, min, max, step, text, onChange) => {
        const out = h('output', { text: text(st[key]) }), input = h('input', { type: 'range', min, max, step, value: st[key], 'aria-label': label });
        input.addEventListener('input', () => { st[key] = +input.value; out.textContent = text(st[key]); onChange(); });
        const el = h('label', { class: 'field' }, h('span', { class: 'field-row' }, label, out), input);
        el.set = (v) => { st[key] = v; input.value = v; out.textContent = text(v); };
        el.input = input;
        return el;
      };
      const paramsTable = (rows) => B.table([
        { label: 'Parameter', cell: (r) => r[0] }, { label: rows[0].length > 2 ? 'True' : 'Fitted', cls: 'r n', cell: (r) => r[1] },
        ...(rows[0].length > 2 ? [{ label: 'Recovered', cls: 'r n', cell: (r) => r[2] }] : []),
      ], rows);

      // ------------------------------------------------------------ real prices
      async function showReal() {
        B.resizers = [];
        B.clear(body).appendChild(h('div', { class: 'loading', text: 'Loading\u2026' }));
        const D = await B.load('series/' + st.series);
        if (st.mode !== 'real' || D.id !== st.series) return;
        const dates = D.weekly.dates, close = D.weekly.close, n = dates.length, minEnd = S.windows[0] + 8;
        const y = close.map(Math.log);
        const idxOf = (iso) => { const i = dates.findIndex((d) => d >= iso); return i < 0 ? n - 1 : i; };
        if (st.end == null || st.end >= n || st.end < minEnd) st.end = st.series === 'nifty50' ? idxOf('2007-11-30') : D.peaks.length ? Math.max(minEnd, D.peaks[D.peaks.length - 1].idx - 6) : n - 1;
        st.weeks = Math.max(S.windows[0], Math.min(S.windows[S.windows.length - 1], st.weeks || 156));
        const dateAt = (i) => (i < n ? B.utc(dates[i]) : new Date(+B.utc(dates[n - 1]) + (i - n + 1) * WEEK));
        let result = null, pending = null;

        const sel = h('select', { 'aria-label': 'Index' }, S.series.map((x) => h('option', { value: x.id, selected: x.id === st.series, text: x.name })));
        sel.addEventListener('change', () => { st.series = sel.value; st.end = null; showReal(); });
        const queue = () => { clearTimeout(pending); pending = setTimeout(fit, 90); };
        const endS = slider('Fit data up to', 'end', minEnd, n - 1, 1, (v) => fmt.date(dates[v]), queue);
        const winS = slider('Window length', 'weeks', S.windows[0], S.windows[S.windows.length - 1], 1, (v) => `${v} weeks`, queue);
        const presets = h('div', { class: 'chips' }, h('span', { class: 'chip-label', text: 'Six weeks before the peak of' }));
        D.peaks.forEach((p) => {
          if (p.idx - 6 < minEnd) return;
          const b = h('button', { class: 'chip', type: 'button', text: fmt.monthYear(p.date) });
          b.addEventListener('click', () => { endS.set(p.idx - 6); fit(); });
          presets.appendChild(b);
        });
        const latest = h('button', { class: 'chip', type: 'button', text: 'Latest week' });
        latest.addEventListener('click', () => { endS.set(n - 1); fit(); });
        presets.appendChild(latest);

        const chartEl = h('div'), side = h('div', { class: 'stack' }), strip = h('div'), status = h('p', { class: 'note', text: 'Fitting\u2026' });
        const bar = h('div', { class: 'progress' }, h('i'));
        B.clear(body).append(
          B.card('Choose what to fit', 'Drag either slider and the calibration reruns.', h('div', { class: 'controls' }, h('label', { class: 'field' }, h('span', { text: 'Index' }), sel), endS, winS), presets, bar, status),
          h('div', { class: 'grid g-side' }, B.card('Fit', 'Log scale. The curve is fitted only to the weeks inside the window and then runs on to its critical time.', chartEl), B.card('Parameters and filters', null, side)),
          B.card('The same week through thirteen windows', 'The Monitor\u2019s LPPLS confidence is the share of these nested windows that pass every filter.', strip));

        B.lineChart(chartEl, () => {
          if (!result) return { height: 460, x: { type: 'time', domain: [dateAt(0), dateAt(1)] }, y: { domain: [0, 1] }, series: [], hover: false };
          const { rec, end, L } = result, a = Math.max(0, end - Math.max(L, 156) - 12), b = Math.min(n - 1, end + 60);
          const ahead = Math.max(0, Math.min(Math.ceil(rec.tc * L) + 1, 60));
          const cv = window.LPPLS.curve(rec, L, ahead).map((v, t) => [dateAt(end - L + 1 + t), v == null ? null : Math.exp(v)]);
          const past = [], next = [];
          for (let i = a; i <= end; i++) past.push([B.utc(dates[i]), close[i]]);
          for (let i = end; i <= b; i++) next.push([B.utc(dates[i]), close[i]]);
          let lo = Infinity, hi = -Infinity;
          for (let i = a; i <= b; i++) { lo = Math.min(lo, close[i]); hi = Math.max(hi, close[i]); }
          const tcDate = dateAt(end + Math.round(rec.tc * L)), xEnd = new Date(Math.max(+dateAt(Math.max(b, end + 26)), +tcDate + 4 * WEEK));
          return {
            height: 460, label: `${D.name}: LPPLS fit to the ${L} weeks ending ${fmt.date(dates[end])}`,
            x: { type: 'time', domain: [dateAt(a), xEnd] }, y: { log: true, domain: [lo * 0.94, hi * 1.1], format: fmt.price },
            series: [{ name: 'Weekly close used for the fit and before', tipName: 'Close', color: 'var(--s1)', data: past, format: fmt.price },
              ...(next.length > 1 ? [{ name: 'What happened next', tipName: 'Close (later)', color: 'var(--ink-3)', data: next, dash: '4 4', width: 1.6, format: fmt.price }] : []),
              { name: 'LPPLS fit', color: 'var(--s2)', data: cv, tip: false }],
            bands: [{ x0: dateAt(end - L + 1), x1: dateAt(end), color: 'var(--s2)', opacity: 0.06 }],
            legend: [{ name: 'Window being fitted', color: 'var(--s2)' }],
            vlines: [{ x: dateAt(end), color: 'var(--ink)', dash: '0', legend: 'Last week used' }, { x: tcDate, color: 'var(--s2)', legend: 'Fitted critical time' }],
            points: D.peaks.filter((p) => p.idx >= a && p.idx <= b).map((p) => ({ x: dateAt(p.idx), y: close[p.idx], color: 'var(--crit)', legend: 'Bubble peak, known in hindsight' })),
            tipTolerance: 5 * WEEK, tipTitle: (x) => 'Week ending ' + fmt.date(B.iso(x)),
          };
        });

        async function fit() {
          const end = st.end, L = st.weeks, t0 = performance.now();
          status.textContent = 'Fitting\u2026';
          bar.firstChild.style.width = '0%';
          const out = await fitJob(y.slice(0, end + 1), [L, ...S.windows], (f) => { bar.firstChild.style.width = Math.round(f * 100) + '%'; });
          if (st.mode !== 'real' || end !== st.end || L !== st.weeks || !chartEl.isConnected) return;
          bar.firstChild.style.width = '100%';
          const rec = out.fits[0], nested = out.fits.slice(1), q = window.LPPLS.qualify(rec);
          result = { rec, end, L };
          const tcWeeks = rec.tc * L, tcDate = dateAt(end + Math.round(tcWeeks));
          status.textContent = `Fitted the chosen window and ${B.plural(nested.length, 'nested window')} in ${((performance.now() - t0) / 1000).toFixed(2)} s${out.threaded ? ' on a background thread' : ''}.`;
          const nextPeak = D.peaks.find((p) => p.idx >= end && p.idx - end <= 78);
          B.clear(side).append(
            h('div', {}, q === 1 ? h('span', { class: 'pill froth big' }, B.icon('Froth', 'var(--serious)'), 'Bubble signature') : q === -1 ? h('span', { class: 'pill watch big' }, B.icon('Watch', 'var(--warn)'), 'Accelerating fall') : h('span', { class: 'pill calm big' }, B.icon('Calm', 'var(--good)'), 'No signature')),
            paramsTable([
              ['Critical time tc', `${fmt.date(B.iso(tcDate))}`],
              ['Distance from the last week', tcWeeks >= 0 ? `${fmt.num(tcWeeks, 1)} weeks ahead` : `${fmt.num(-tcWeeks, 1)} weeks back`],
              ['Exponent m', fmt.num(rec.m)], ['Log-frequency \u03c9', fmt.num(rec.w, 1)], ['B', fmt.signed(rec.B, 3)],
              ['Oscillations in the window', fmt.num(rec.oscillations, 1)], ['Damping', fmt.num(rec.damping)], ['R\u00b2', fmt.num(rec.r2, 3)],
            ]),
            checkList(rec),
            h('p', { class: 'note', text: nextPeak ? `Hindsight: the bubble peaked on ${fmt.date(nextPeak.date)}, ${B.plural(nextPeak.idx - end, 'week')} after the last week used. The fit put the critical time ${B.plural(Math.abs(Math.round(end + tcWeeks - nextPeak.idx)), 'week')} ${end + tcWeeks < nextPeak.idx ? 'before' : 'after'} that.` : 'Hindsight: no bubble peak followed within 18 months of this week.' }));
          const nq = nested.filter((r) => window.LPPLS.qualify(r) === 1).length;
          B.clear(strip).append(
            h('p', { style: { fontSize: '16px' } }, h('strong', { text: `${nq} of ${nested.length} windows qualify. ` }), `LPPLS confidence ${fmt.pct(nq / nested.length)}.`),
            B.table([
              { label: 'Window', cls: 'n', cell: (r) => `${r.window} wk` },
              { label: 'Qualifies', cell: (r) => { const k = window.LPPLS.qualify(r); return k === -1 ? h('span', { class: 'no' }, B.icon('no', 'var(--ink-3)'), 'falling') : B.yesno(k === 1); } },
              { label: 'Critical time', cls: 'r n', cell: (r) => `${fmt.signed(r.tc * r.window, 1)} wk` },
              { label: 'm', cls: 'r n', cell: (r) => fmt.num(r.m) }, { label: '\u03c9', cls: 'r n', cell: (r) => fmt.num(r.w, 1) },
              { label: 'Oscillations', cls: 'r n', cell: (r) => fmt.num(r.oscillations, 1) }, { label: 'Damping', cls: 'r n', cell: (r) => fmt.num(r.damping) },
              { label: 'R\u00b2', cell: (r) => B.barCell(r.r2, fmt.num(r.r2, 3), { min: 0.8, max: 1, ref: 0.9, cls: 'neutral' }) },
              { label: 'Fails on', cell: (r) => h('span', { class: 'muted', text: window.LPPLS.checks(r).filter((c) => !c.pass).map((c) => FAIL[c.key] || c.key).join(', ') || 'nothing' }) },
            ], nested),
            h('p', { class: 'note', text: 'Each calibration is a random search, so a rerun can change a borderline window. The Python engine fits the same thirteen windows for every week of every index: ' + fmt.int(S.project.calibrations) + ' calibrations in all.' }));
          B.fireResize();
        }
        fit();
      }

      // ------------------------------------------------------------ synthetic bubble
      function showSynthetic() {
        B.resizers = [];
        let result = null, pending = null;
        const queue = () => { clearTimeout(pending); pending = setTimeout(fit, 90); };
        const chartEl = h('div'), side = h('div', { class: 'stack' }), status = h('p', { class: 'note', text: 'Fitting\u2026' });
        const again = h('button', { class: 'btn', type: 'button', text: 'New noise' });
        again.addEventListener('click', () => { st.seed = (st.seed * 7 + 13) % 100000; fit(); });
        B.clear(body).append(
          B.card('Design a bubble', `A ${SYN_L}-week price path is generated from the formula with the parameters below, noise is added, and the calibration is asked to find the parameters again.`,
            h('div', { class: 'controls' },
              slider('Exponent m', 'm', 0.1, 0.9, 0.05, (v) => (+v).toFixed(2), queue),
              slider('Log-frequency \u03c9', 'w', 4, 14, 0.5, (v) => (+v).toFixed(1), queue),
              slider('Weeks to the critical time', 'tcw', 1, 30, 1, (v) => String(v), queue),
              slider('Oscillation size', 'amp', 0.01, 0.1, 0.005, (v) => (+v).toFixed(3), queue),
              slider('Noise in the log price', 'noise', 0, 5, 0.25, (v) => `${(+v).toFixed(2)}%`, queue)),
            h('div', { class: 'chips' }, again, status)),
          h('div', { class: 'grid g-side' }, B.card('Truth against fit', 'Log scale, with the price indexed to 100 at the start.', chartEl), B.card('Was it recovered?', null, side)));

        const gen = () => {
          const L = SYN_L, tc = st.tcw / L, Bp = -0.9, noise = rng(st.seed), y = [], truth = [];
          for (let i = 0; i < L; i++) {
            const tau = (i - (L - 1)) / L, ln = Math.log(tc - tau), f = Math.exp(st.m * ln);
            truth.push(Bp * f + st.amp * f * Math.cos(st.w * ln));
            y.push(truth[i] + (st.noise / 100) * noise());
          }
          const A = Math.log(100) - truth[0];
          return { y: y.map((v) => v + A), truth: truth.map((v) => v + A), tc, Bp, A };
        };
        B.lineChart(chartEl, () => {
          if (!result) return { height: 460, x: { type: 'linear', domain: [0, 1] }, y: { domain: [0, 1] }, series: [], hover: false };
          const { g, rec } = result, L = SYN_L, wk = (i) => i - (L - 1);
          const ahead = Math.max(0, Math.min(Math.ceil(rec.tc * L) + 1, 40));
          const cv = window.LPPLS.curve(rec, L, ahead).map((v, t) => [wk(t), v == null ? null : Math.exp(v)]);
          const hi = Math.max(...g.y.map(Math.exp)), lo = Math.min(...g.y.map(Math.exp));
          return {
            height: 460, label: 'Synthetic bubble, the curve that generated it and the fitted curve',
            x: { type: 'linear', domain: [-(L - 1), Math.max(st.tcw, rec.tc * L, 4) + 4], format: (v) => `${Math.round(v)}`, title: 'weeks from the last observation' },
            y: { log: true, domain: [lo * 0.95, hi * 1.25], format: (v) => fmt.num(v, 0) },
            series: [{ name: 'Generated prices (with noise)', tipName: 'Price', color: 'var(--s1)', data: g.y.map((v, i) => [wk(i), Math.exp(v)]), width: 1.4, format: (v) => fmt.num(v, 1) },
              { name: 'True curve', color: 'var(--ink-2)', data: g.truth.map((v, i) => [wk(i), Math.exp(v)]), dash: '5 4', width: 1.6, format: (v) => fmt.num(v, 1) },
              { name: 'LPPLS fit', color: 'var(--s2)', data: cv, tip: false }],
            vlines: [{ x: st.tcw, color: 'var(--ink-2)', legend: 'True critical time' }, { x: rec.tc * L, color: 'var(--s2)', legend: 'Fitted critical time' }],
            tipTitle: (x) => `Week ${Math.round(x)}`,
          };
        });
        async function fit() {
          const g = gen(), key = JSON.stringify([st.m, st.w, st.tcw, st.amp, st.noise, st.seed]), t0 = performance.now();
          status.textContent = 'Fitting\u2026';
          const out = await fitJob(g.y, [SYN_L]);
          if (st.mode !== 'synthetic' || key !== JSON.stringify([st.m, st.w, st.tcw, st.amp, st.noise, st.seed]) || !chartEl.isConnected) return;
          const rec = out.fits[0], q = window.LPPLS.qualify(rec), C = Math.hypot(rec.C1, rec.C2);
          result = { g, rec };
          status.textContent = `Fitted in ${((performance.now() - t0) / 1000).toFixed(2)} s. Noise seed ${st.seed}.`;
          const trueDamp = (st.m * Math.abs(g.Bp)) / (st.w * st.amp), tcErr = rec.tc * SYN_L - st.tcw;
          B.clear(side).append(
            h('div', {}, q === 1 ? h('span', { class: 'pill froth big' }, B.icon('Froth', 'var(--serious)'), 'Bubble signature found') : h('span', { class: 'pill calm big' }, B.icon('Calm', 'var(--good)'), 'Not recognised as a bubble')),
            paramsTable([
              ['Critical time (weeks ahead)', String(st.tcw), fmt.num(rec.tc * SYN_L, 1)],
              ['Exponent m', (+st.m).toFixed(2), fmt.num(rec.m)],
              ['Log-frequency \u03c9', (+st.w).toFixed(1), fmt.num(rec.w, 1)],
              ['B', fmt.signed(g.Bp, 2), fmt.signed(rec.B, 2)],
              ['Oscillation size', (+st.amp).toFixed(3), fmt.num(C, 3)],
              ['Damping', fmt.num(trueDamp), fmt.num(rec.damping)],
              ['R\u00b2', '', fmt.num(rec.r2, 3)],
            ]),
            checkList(rec),
            h('p', { class: 'note', text: `The critical time is off by ${fmt.num(Math.abs(tcErr), 1)} weeks. ${trueDamp < 0.8 ? 'The oscillation you asked for is large relative to the trend, so the true curve itself fails the damping filter: the price would have to fall during the bubble. ' : ''}Raise the noise and watch the critical time and the exponent drift while R\u00b2 stays high: a close fit does not mean the parameters are pinned down, which is why the filters and the many windows matter.` }));
          B.fireResize();
        }
        fit();
      }

      const show = () => (st.mode === 'real' ? showReal() : showSynthetic());
      drawModes();
      await show();
      root.appendChild(h('p', { class: 'foot', text: 'Filter ranges follow the LPPLS confidence indicator of Sornette, Demos, Zhang, Cauwels, Filimonov and Zhang (2015), adapted to weekly data. The browser code is a port of the Python engine and is checked against it in the test suite.' }));
    },
  });
})();
