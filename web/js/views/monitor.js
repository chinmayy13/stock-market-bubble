/* Monitor: the score for one index at one week, with a time machine. */
(function () {
  'use strict';
  const B = window.B, { h, fmt } = B;
  const WEEK = 7 * 864e5;
  // a range of weeks relative to the chosen week, in words
  const span = (a, b) => (a === b ? (a < 0 ? `${-a} wk ago` : `${a} wk out`)
    : b <= 0 ? `${-b} to ${-a} wk ago` : a >= 0 ? `${a} to ${b} wk out` : `${-a} wk ago to ${b} wk out`);

  B.view('monitor', {
    title: 'Monitor',
    data: ['summary'],
    async render(root, S) {
      const st = B.state.monitor;
      if (!S.series.some((x) => x.id === st.series && x.id !== 'sp500')) st.series = 'nifty50';
      let timer = null;
      const stop = () => { if (timer) { clearInterval(timer); timer = null; } };
      // the committee is refitted each January; these are the weights that produced a given week's score
      const weightsAt = (iso) => {
        const y = +iso.slice(0, 4);
        let w = null;
        for (const rec of S.weight_history || []) if (rec.year <= y) w = rec.weights;
        return w || S.weights;
      };
      B.cleanup = stop;

      root.appendChild(B.head('Monitor', 'Is the market in a bubble this week?',
        'Seven indicators read the price history up to a chosen week. A committee model turns their votes into one score from 0 to 1. Above 0.5 the week looks more like the run-up to a crash than like a normal week.'));

      // ---- series picker
      const india = S.series.filter((x) => x.monitor), world = S.series.filter((x) => !x.monitor && x.id !== 'sp500');
      const latest = Object.fromEntries(S.monitor.map((m) => [m.id, m]));
      const picker = h('div', { class: 'chips', role: 'group', 'aria-label': 'Index' });
      const chip = (x) => {
        const m = latest[x.id];
        const b = h('button', { class: 'chip', type: 'button', 'aria-pressed': String(x.id === st.series), 'data-id': x.id },
          m ? h('span', { class: 'dot', style: { background: B.stateOf(m.score).color } }) : null, x.name);
        if (m) b.title = `Latest score ${fmt.score(m.score)}, ${B.stateOf(m.score).name}`;
        b.addEventListener('click', () => { stop(); st.series = x.id; st.k = null; show(); });
        return b;
      };
      picker.append(h('span', { class: 'chip-label', text: 'India' }), ...india.map(chip),
        h('span', { class: 'chip-label', style: { marginLeft: '10px' }, text: 'Global history' }), ...world.map(chip));
      root.appendChild(picker);

      const body = h('div', { class: 'grid' });
      root.appendChild(body);

      async function show() {
        picker.querySelectorAll('.chip').forEach((c) => c.setAttribute('aria-pressed', String(c.dataset.id === st.series)));
        B.resizers = [];
        B.clear(body).appendChild(h('div', { class: 'loading', text: 'Loading\u2026' }));
        const D = await B.load('series/' + st.series);
        if (st.series !== D.id) return;
        const snap = D.snap, dates = D.weekly.dates, close = D.weekly.close, n = dates.length;
        const valid = [];
        snap.score.forEach((v, j) => { if (v != null) valid.push(j); });
        const last = valid.length - 1;
        if (st.k == null || st.k > last || st.k < 0) st.k = last;
        const dateAt = (i) => (i < n ? B.utc(dates[i]) : new Date(+B.utc(dates[n - 1]) + (i - n + 1) * WEEK));
        const fitsAt = new Map();
        (D.qfits || []).forEach((q) => { if (!fitsAt.has(q[0])) fitsAt.set(q[0], []); fitsAt.get(q[0]).push(q); });

        // ---- static frame
        const num = h('div', { class: 'score-num num' });
        const pillBox = h('div');
        const meta = h('div', { class: 'score-meta' });
        const flowerEl = h('div');
        const facts = h('dl', { class: 'facts' });
        const hind = h('p', { class: 'note' });
        const scoreCard = B.card(null, null,
          h('div', {}, h('div', { class: 'eyebrow', text: 'Bubble score' }), h('div', { class: 'score-top' }, num, pillBox)),
          meta, flowerEl,
          h('p', { class: 'note', text: 'Each petal is one indicator voting on its own. A faded petal had zero weight in that year\u2019s committee. The dashed ring marks 0.5.' }),
          facts, hind);
        scoreCard.classList.add('score-card');

        const priceEl = h('div');
        const priceCard = B.card('Price and LPPLS fits', 'Log scale, weekly closes. A curve appears when a calibration passes every filter; it runs on to its predicted critical time.', priceEl);
        B.tableToggle(priceCard, priceEl, () => {
          const i = snap.idx[valid[st.k]], rows = B.thin(Math.min(260, i + 1), 52).map((r) => i - Math.min(260, i + 1) + 1 + r);
          return B.table([{ label: 'Week ending', cell: (r) => fmt.date(dates[r]) }, { label: 'Close', cls: 'r n', cell: (r) => fmt.price(close[r]) }], rows, { scroll: true });
        });

        const slider = h('input', { type: 'range', id: 'tm-slider', min: 0, max: last, step: 1, value: st.k, 'aria-label': 'Week to analyse' });
        const tmDate = h('div', { class: 'tm-date' });
        const playBtn = h('button', { class: 'btn', type: 'button', text: 'Play 18 months' });
        const presets = h('div', { class: 'chips' });
        const tmCard = B.card('Time machine', 'Drag to any week since the first score. Everything above is recomputed from what was known that week; the dashed line shows what happened next.',
          h('div', { class: 'tm' }, tmDate, slider, playBtn), presets);

        const histEl = h('div');
        const histCard = B.card('Score history', 'Walk-forward scores: each one comes from a model trained only on bubbles that had fully played out by then. Click the chart to travel to that week.', histEl);
        B.tableToggle(histCard, histEl, () => B.table([
          { label: 'Week ending', cell: (j) => fmt.date(dates[snap.idx[j]]) },
          { label: 'Score', cls: 'r n', cell: (j) => fmt.score(snap.score[j]) },
          { label: 'LPPLS confidence', cls: 'r n', cell: (j) => fmt.pct(snap.conf[j]) },
        ], B.thin(valid.length, 80).map((p) => valid[p]), { scroll: true }));

        const indEl = h('div');
        const indCard = B.card('The seven votes', 'What each indicator says on its own for the chosen week, and how much that year\u2019s committee listened to it. The committee is refitted every January on the bubbles that have fully played out.', indEl);

        const sectors = h('div', { class: 'sector-grid' });
        S.monitor.forEach((m) => {
          const b = h('button', { class: 'sector', type: 'button', 'aria-pressed': String(m.id === st.series) },
            h('span', { class: 'nm', text: m.name }),
            h('span', { class: 'row' }, h('span', { class: 'sc', text: fmt.score(m.score) }), B.pill(m.score)),
            B.spark(m.spark, { ref: 0.5, color: B.stateOf(m.score).color }));
          b.addEventListener('click', () => { stop(); st.series = m.id; st.k = null; show(); });
          sectors.appendChild(b);
        });
        const sectorCard = B.card('Indian indices this week', `Latest scores, week ending ${fmt.date(S.as_of)}. The sparkline covers the past three years; the dashed line is 0.5.`, sectors);

        const sc = S.scorecard, perTen = Math.round((1 - sc.case_specificity) * 10);
        const trust = h('div', { class: 'callout' },
          h('strong', { text: 'How far to trust the score. ' }),
          `In cross-validation it ranked a pre-crash week above a normal week ${fmt.pct(sc.roc_auc)} of the time. It flagged ${sc.detected} of ${sc.episodes} historical bubbles before their peak, and it also raised an alarm in about ${perTen} of every 10 normal half-years. A high score is a reason to review risk. It does not give a crash date, and most alarms pass without a crash.`,
          ' ', h('a', { href: '#model', text: 'See the full scorecard' }), '.');

        B.clear(body).append(
          h('div', { class: 'grid g-hero' }, scoreCard, h('div', { class: 'stack' }, priceCard, tmCard)),
          histCard,
          h('div', { class: 'grid g-side' }, h('div', { class: 'stack' }, indCard, trust), sectorCard));

        // ---- presets
        const addPreset = (label, title, pos) => {
          const b = h('button', { class: 'chip', type: 'button', title, text: label });
          b.addEventListener('click', () => { stop(); setK(pos); });
          presets.appendChild(b);
        };
        presets.appendChild(h('span', { class: 'chip-label', text: 'Jump to' }));
        D.peaks.forEach((p) => {
          const target = p.idx - 8;
          let best = -1;
          valid.forEach((j, pos) => { if (snap.idx[j] <= target) best = pos; });
          if (best >= 0) addPreset(fmt.monthYear(dates[snap.idx[valid[best]]]), `About two months before the ${fmt.monthYear(p.date)} peak${p.name ? ' (' + p.name + ')' : ''}`, best);
        });
        addPreset('Latest', 'The most recent week', last);

        // ---- score history (redrawn when the chosen week moves)
        const scoreData = valid.map((j) => [B.utc(dates[snap.idx[j]]), snap.score[j]]);
        const confData = valid.map((j) => [B.utc(dates[snap.idx[j]]), snap.conf[j]]);
        const zones = D.peaks.map((p) => ({ x0: dateAt(Math.max(0, p.idx - 26)), x1: dateAt(p.idx), color: 'var(--crit)', opacity: 0.16 }));
        B.lineChart(histEl, () => ({
          height: 230, label: `Bubble score history for ${D.name}`,
          x: { type: 'time', domain: [scoreData[0][0], scoreData[scoreData.length - 1][0]] },
          y: { domain: [0, 1], nice: false, tickValues: [0, 0.25, 0.5, 0.75, 1], format: (v) => v.toFixed(2) },
          series: [
            { name: 'Bubble score', color: 'var(--s1)', data: scoreData, area: true, width: 1.6 },
            { name: 'LPPLS confidence (share of windows that qualify)', tipName: 'LPPLS confidence', color: 'var(--s2)', data: confData, width: 1.4 },
          ],
          legend: [{ name: 'Alarm line at 0.5', color: 'var(--ink-3)', kind: 'dash' },
            { name: 'Final 26 weeks before a bubble peak (known only in hindsight)', color: 'var(--crit)' }],
          bands: zones, hlines: [{ y: 0.5 }],
          vlines: [{ x: B.utc(dates[snap.idx[valid[st.k]]]), color: 'var(--ink)', dash: '0', label: 'chosen week' }],
          tipTitle: (x) => 'Week ending ' + fmt.date(B.iso(x)),
          onClick: (x) => { stop(); let best = 0, gap = Infinity; scoreData.forEach((d, pos) => { const g = Math.abs(d[0] - x); if (g < gap) { gap = g; best = pos; } }); setK(best); },
        }));

        // ---- price chart (redrawn when the chosen week moves)
        B.lineChart(priceEl, () => {
          const j = valid[st.k], i = snap.idx[j];
          const a = Math.max(0, i - 260), b = Math.min(n - 1, i + 78);
          const past = [], future = [];
          for (let r = a; r <= i; r++) past.push([B.utc(dates[r]), close[r]]);
          for (let r = i; r <= b; r++) future.push([B.utc(dates[r]), close[r]]);
          let lo = Infinity, hi = -Infinity;
          for (let r = a; r <= b; r++) { lo = Math.min(lo, close[r]); hi = Math.max(hi, close[r]); }
          const series = [{ name: 'Weekly close up to the chosen week', tipName: 'Close', color: 'var(--s1)', data: past, format: fmt.price }];
          if (future.length > 1) series.push({ name: 'What happened next', tipName: 'Close (later)', color: 'var(--ink-3)', data: future, dash: '4 4', width: 1.6, format: fmt.price });
          const fits = fitsAt.get(i) || [];
          let seenPos = false, seenNeg = false, xEnd = dateAt(Math.max(b, Math.min(i + 40, i + 78)));
          fits.forEach((q) => {
            const L = S.windows[q[1]], rec = { window: L, tc: q[3], m: q[4], w: q[5], A: q[6], B: q[7], C1: q[8], C2: q[9] };
            const ahead = Math.max(0, Math.min(Math.ceil(rec.tc * L) + 1, 60));
            const curve = window.LPPLS.curve(rec, L, ahead);
            const data = curve.map((v, t) => [dateAt(i - L + 1 + t), v == null ? null : Math.exp(v)]).filter((d) => d[0] >= dateAt(a));
            const pos = q[2] > 0, first = pos ? !seenPos : !seenNeg;
            if (pos) seenPos = true; else seenNeg = true;
            series.push({ name: first ? (pos ? 'LPPLS fit (bubble signature)' : 'LPPLS fit (accelerating fall)') : null, color: pos ? 'var(--s2)' : 'var(--s3)', data, width: 1.5, opacity: 0.9, tip: false, legend: first });
          });
          const vlines = [{ x: dateAt(i), color: 'var(--ink)', dash: '0', legend: 'Chosen week' }];
          const bands = [];
          if (snap.tc50[j] != null && snap.conf[j] > 0) {
            const t50 = dateAt(i + Math.round(snap.tc50[j])), t20 = dateAt(i + Math.round(snap.tc20[j])), t80 = dateAt(i + Math.round(snap.tc80[j]));
            vlines.push({ x: t50, color: 'var(--s2)', legend: 'Predicted critical time (shaded: the range across windows)' });
            bands.push({ x0: t20, x1: new Date(Math.max(+t80, +t20 + WEEK)), color: 'var(--s2)', opacity: 0.14 });
            if (t80 > xEnd) xEnd = t80;
          }
          const points = D.peaks.filter((p) => p.idx >= a && p.idx <= b).map((p) => ({ x: dateAt(p.idx), y: close[p.idx], color: 'var(--crit)', legend: 'Bubble peak, known in hindsight' }));
          return {
            height: 400, label: `${D.name} weekly close with LPPLS fits`,
            x: { type: 'time', domain: [dateAt(a), xEnd] },
            y: { log: true, domain: [lo * 0.94, hi * 1.08], format: fmt.price },
            series, vlines, bands, points, forceLegend: true, tipTolerance: 5 * WEEK,
            tipTitle: (x) => 'Week ending ' + fmt.date(B.iso(x)),
          };
        });

        // ---- everything that depends on the chosen week
        function update() {
          const j = valid[st.k], i = snap.idx[j], score = snap.score[j], W = weightsAt(dates[i]);
          num.textContent = fmt.score(score);
          B.clear(pillBox).appendChild(B.pill(score, true));
          const prev = st.k >= 7 ? snap.score[valid[st.k - 7]] : null;
          B.clear(meta).append(h('span', { text: `${D.name}, week ending ${fmt.date(dates[i])}` }),
            h('span', { text: prev == null ? '' : `${fmt.score(prev) === fmt.score(score) ? 'Unchanged from' : prev < score ? 'Up from' : 'Down from'} ${fmt.score(prev)} about three months earlier` }));
          B.flower(flowerEl, S.indicators.map((ind) => ({
            name: ind.name, short: ind.name.split(' ')[0] === 'LPPLS' ? 'LPPLS' : ind.name.replace(' and acceleration', '').replace(' oscillations', '').replace(' persistence', '').replace(' regime', '').replace(' root', ''),
            vote: snap.votes[ind.key][j], weight: W[ind.key] || 0,
          })), score);

          const nq = snap.qpos[j].toString(2).split('1').length - 1, nw = snap.nwin[j];
          const yr = i >= 52 ? close[i] / close[i - 52] - 1 : null;
          B.clear(facts).append(
            h('div', {}, h('dt', { text: 'Close' }), h('dd', { text: fmt.price(close[i]) })),
            h('div', {}, h('dt', { text: 'Change over a year' }), h('dd', { text: fmt.spct(yr) })),
            h('div', {}, h('dt', { text: 'LPPLS confidence' }), h('dd', { text: `${nq} of ${nw} windows` })),
            h('div', {}, h('dt', { text: 'Predicted critical time' }), h('dd', { text: nq && snap.tc50[j] != null
              ? `${fmt.monthYear(B.iso(dateAt(i + Math.round(snap.tc50[j]))))} (${span(Math.round(snap.tc20[j]), Math.round(snap.tc80[j]))})` : 'none: no window qualifies' })));

          const nextPeak = D.peaks.find((p) => p.idx >= i && p.idx - i <= 52);
          const lastPeak = [...D.peaks].reverse().find((p) => p.idx < i && i - p.idx <= 78);
          hind.textContent = nextPeak
            ? `Hindsight: this was ${nextPeak.idx - i} weeks before the ${fmt.monthYear(nextPeak.date)} peak, which was followed by a fall of ${fmt.pct(-nextPeak.crash_pct)}.`
            : lastPeak ? `Hindsight: the ${fmt.monthYear(lastPeak.date)} bubble peak was ${i - lastPeak.idx} weeks earlier.`
              : !snap.resolved[j] ? 'Too recent to judge: a bubble peak is only confirmed after its 18-month crash window.'
                : 'Hindsight: no bubble peak followed within a year of this week.';

          tmDate.replaceChildren(h('small', { text: 'Week ending' }), fmt.date(dates[i]));
          slider.value = st.k;
          slider.setAttribute('aria-valuetext', fmt.date(dates[i]));

          const f = snap.features, val = (k) => f[k][j];
          const reading = {
            lppls: () => `${nq} of ${nw} windows pass the bubble filters`,
            logperiodic: () => `${fmt.num(val('lp_osc'), 1)} oscillations; ${fmt.pct(val('lp_band'))} of windows in the frequency band`,
            explosive: () => `BSADF ${fmt.signed(val('bsadf'))} against a 95% critical value of ${S.bsadf_cv.cv95}`,
            runup: () => `One-year run-up ${fmt.signed(val('runup_52'), 1)}\u03c3, two-year ${fmt.signed(val('runup_104'), 1)}\u03c3`,
            stretch: () => `${fmt.signed(val('stretch_208'), 1)}\u03c3 from the 4-year mean`,
            volatility: () => `Recent volatility ${fmt.num(val('vol_ratio'))}\u00d7 its two-year level`,
            herding: () => `${fmt.pct(val('up_frac'))} up weeks in a year; trend straightness ${fmt.num(val('trend_r2'))}`,
          };
          B.clear(indEl).appendChild(B.table([
            { label: 'Indicator', cell: (ind) => h('div', {}, h('strong', { text: ind.name }), h('div', { class: 'muted', style: { fontSize: '12.5px' }, text: reading[ind.key]() })) },
            { label: 'Vote', cell: (ind) => { const v = snap.votes[ind.key][j]; return h('div', { class: 'vote' }, B.bar(v ?? 0, { ref: 0.5, color: v == null ? null : B.stateOf(v).color }), h('span', { class: 'num', text: fmt.score(v) })); } },
            { label: 'Reads as', cell: (ind) => B.pill(snap.votes[ind.key][j]) },
            { label: 'Weight that year', cls: 'r n', cell: (ind) => (W[ind.key] || 0).toFixed(2) },
          ], S.indicators));
        }

        function setK(pos) {
          st.k = Math.max(0, Math.min(last, pos));
          update();
          B.fireResize();
        }
        slider.addEventListener('input', () => { stop(); setK(+slider.value); });
        const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        playBtn.addEventListener('click', () => {
          if (timer) { stop(); playBtn.textContent = 'Play 18 months'; return; }
          const end = Math.min(last, st.k + 39);
          if (st.k >= last) return;
          if (still) { setK(end); return; }
          playBtn.textContent = 'Pause';
          timer = setInterval(() => {
            if (st.k >= end || !playBtn.isConnected) { stop(); playBtn.textContent = 'Play 18 months'; return; }
            setK(st.k + 1);
          }, 140);
        });
        update();
      }
      await show();
    },
  });
})();
