/* Atlas: every bubble in the project on one timeline, with the story and the LPPLS fit for each. */
(function () {
  'use strict';
  const B = window.B, { h, s, fmt } = B;
  const WEEK = 7 * 864e5;
  const KINDS = {
    model: { label: 'Found by the rule in real prices', short: 'Real prices, rule-detected', color: 'var(--s1)', shape: 'circle' },
    case: { label: 'Real prices, LPPLS fit only', short: 'Real prices, case study', color: 'var(--s3)', shape: 'square' },
    reconstructed: { label: 'Reconstructed from published quotes', short: 'Reconstructed', color: 'var(--s2)', shape: 'diamond' },
    narrative: { label: 'Documented, no price series here', short: 'Narrative only', color: 'var(--ink-3)', shape: 'ring' },
  };
  const LANES = ['India', 'USA', 'Europe', 'Asia', 'Global'];
  const RANGES = { all: ['Whole record', 1700, 2030], modern: ['Since 1880', 1880, 2030], recent: ['Since 1985', 1985, 2030] };
  const FILTERS = {
    all: ['All', () => true],
    india: ['India', (e) => e.india],
    real: ['Real price data', (e) => e.kind === 'model' || e.kind === 'case'],
    reconstructed: ['Reconstructed', (e) => e.kind === 'reconstructed'],
    narrative: ['Narrative', (e) => e.kind === 'narrative'],
  };

  function mark(kind, x, y, r) {
    const k = KINDS[kind];
    if (k.shape === 'circle') return s('circle', { cx: x, cy: y, r, fill: k.color });
    if (k.shape === 'square') return s('rect', { x: x - r + 0.5, y: y - r + 0.5, width: 2 * r - 1, height: 2 * r - 1, rx: 1.5, fill: k.color });
    if (k.shape === 'diamond') return s('path', { d: `M${x},${y - r - 1}L${x + r + 1},${y}L${x},${y + r + 1}L${x - r - 1},${y}Z`, fill: k.color });
    return s('circle', { cx: x, cy: y, r: r - 1.5, fill: 'var(--surface)', stroke: k.color, 'stroke-width': 2 });
  }
  const legendMark = (kind) => { const svg = s('svg', { viewBox: '0 0 16 16', width: 14, height: 14, 'aria-hidden': 'true' }); svg.appendChild(mark(kind, 8, 8, 6)); return svg; };

  B.view('atlas', {
    title: 'Atlas',
    data: ['atlas', 'summary'],
    render(root, A, S) {
      const st = B.state.atlas, eps = A.episodes, byId = Object.fromEntries(eps.map((e) => [e.id, e]));
      if (!st.range) st.range = 'all';
      if (!byId[st.sel]) st.sel = byId['nifty50-2008-01-04'] ? 'nifty50-2008-01-04' : eps[0].id;
      const c = A.counts, held = eps.filter((e) => e.split === 'holdout').length, gap = eps.filter((e) => e.split === 'embargo').length;
      const splitTag = (e) => (e.split === 'holdout' ? h('span', { class: 'tag on', text: 'held out' }) : e.split === 'embargo' ? h('span', { class: 'tag', text: 'embargo gap' }) : null);

      const years = eps.map((e) => +(e.peak ? e.peak.slice(0, 4) : e.year)).filter((y) => y > 0);
      const latest = eps.filter((e) => e.peak).reduce((a, b) => (a.peak > b.peak ? a : b));
      root.appendChild(B.head('Atlas', `Three centuries of bubbles, ${Math.min(...years)} to ${Math.max(...years)}`,
        `${eps.length} episodes, from John Law\u2019s Mississippi Company to the ${latest.market} peak of ${fmt.monthYear(latest.peak)}. They are kept in four groups, because the evidence behind them differs, and only the first group trains or tests the model.`));

      root.appendChild(h('div', { class: 'grid g-4' },
        B.tile(String(c.model), 'Found by rule in real prices', `Weekly index data from 1885. These train and test the model. ${held} peaked after 2021 and are held out${gap ? `; ${gap} fell in the gap between the two and ${gap === 1 ? 'is' : 'are'} scored walk-forward only` : ''}.`),
        B.tile(String(c.case), 'Real prices, fit only', 'Real data the model does not score: under three years of history before the peak, or an index that duplicates one already in the model. They get an LPPLS fit.'),
        B.tile(String(c.reconstructed), 'Reconstructed', 'Price paths interpolated between quotes published by historians. Illustrative only: never used in training or in any metric.'),
        B.tile(String(c.narrative), 'Narrative only', 'Well-documented manias with no price series in this project.')));

      // ---- timeline
      const filterBox = h('div', { class: 'chips', role: 'group', 'aria-label': 'Filter episodes' });
      const rangeBox = h('div', { class: 'chips', role: 'group', 'aria-label': 'Time range' });
      const tlEl = h('div', { class: 'chart timeline' });
      const tlCard = B.card('Timeline', 'Each mark is one bubble peak, in the lane of its region. Marks stack where peaks coincide. Select one to read its story.',
        h('div', { style: { display: 'flex', flexWrap: 'wrap', gap: '8px 24px', justifyContent: 'space-between' } }, filterBox, rangeBox),
        h('div', { class: 'legend' }, Object.entries(KINDS).map(([k, v]) => h('span', {}, legendMark(k), v.label))),
        tlEl,
        h('p', { class: 'note', text: `The crowding after 1990 reflects where the data is, not how often bubbles happen: ${S.project.series_monitor} Indian indices start in the 1990s and 2000s, while before 1885 the project has no weekly prices at all.` }));
      root.appendChild(tlCard);
      B.tableToggle(tlCard, tlEl, () => listTable(true));

      const detail = h('div');
      root.appendChild(detail);
      const listBox = h('div');
      root.appendChild(B.card('All episodes', 'Sorted by date. Run-up is the rise into the peak; the fall is measured from the peak to the low that followed.', listBox));

      const shown = () => eps.filter(FILTERS[st.filter] ? FILTERS[st.filter][1] : FILTERS.all[1]);
      function chips() {
        B.clear(filterBox).append(...Object.entries(FILTERS).map(([k, [label, fn]]) => {
          const b = h('button', { class: 'chip', type: 'button', 'aria-pressed': String(st.filter === k), text: `${label} (${eps.filter(fn).length})` });
          b.addEventListener('click', () => { st.filter = k; chips(); drawTimeline(); drawList(); });
          return b;
        }));
        B.clear(rangeBox).append(...Object.entries(RANGES).map(([k, [label]]) => {
          const b = h('button', { class: 'chip', type: 'button', 'aria-pressed': String(st.range === k), text: label });
          b.addEventListener('click', () => { st.range = k; chips(); drawTimeline(); });
          return b;
        }));
      }

      function drawTimeline() {
        if (!tlEl.isConnected || tlEl.hidden) return;
        B.clear(tlEl);
        const W = Math.max(300, tlEl.clientWidth), m = { l: 58, r: 14, t: 6, b: 24 }, R = 5, rowH = 12;
        const [, y0, y1] = RANGES[st.range];
        const x = Scales.linear().domain([y0, y1]).range([m.l, W - m.r]);
        const list = shown().filter((e) => e.year >= y0 && e.year <= y1).sort((a, b) => a.year - b.year);
        // dodge within each lane: first row whose last mark is far enough to the left
        const lanes = LANES.map((name) => {
          const rows = [], items = [];
          list.filter((e) => e.region === name).forEach((e) => {
            const px = x(e.year);
            let r = rows.findIndex((last) => px - last >= 1.5 * R);
            if (r < 0) { r = rows.length; rows.push(px); } else rows[r] = px;
            items.push({ e, px, r });
          });
          return { name, items, n: Math.max(1, rows.length) };
        });
        let y = m.t;
        lanes.forEach((ln) => { ln.top = y; ln.h = ln.n * rowH + 12; y += ln.h; });
        const H = y + m.b;
        const svg = s('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'group', 'aria-label': 'Timeline of bubble peaks by region' });
        tlEl.appendChild(svg);
        const step = y1 - y0 > 200 ? 50 : y1 - y0 > 100 ? 20 : 5;
        for (let t = Math.ceil(y0 / step) * step; t <= y1; t += step) {
          svg.appendChild(s('line', { x1: x(t), x2: x(t), y1: m.t, y2: H - m.b, stroke: 'var(--line)' }));
          svg.appendChild(s('text', { x: x(t), y: H - m.b + 15, 'text-anchor': 'middle', text: t }));
        }
        lanes.forEach((ln) => {
          svg.appendChild(s('line', { class: 'lane', x1: m.l - 50, x2: W - m.r, y1: ln.top + ln.h, y2: ln.top + ln.h }));
          svg.appendChild(s('text', { class: 'lane-label', x: m.l - 50, y: ln.top + ln.h - 8, text: ln.name }));
          ln.items.forEach(({ e, px, r }) => {
            const cy = ln.top + ln.h - 10 - r * rowH;
            const g = s('g', { class: 'mark' + (e.id === st.sel ? ' sel' : ''), tabindex: 0, role: 'button', 'aria-label': `${e.name}, ${Math.floor(e.year)}` });
            if (e.id === st.sel) g.appendChild(s('circle', { cx: px, cy, r: R + 4, fill: 'none', stroke: 'var(--ink)', 'stroke-width': 2 }));
            g.appendChild(mark(e.kind, px, cy, R));
            g.appendChild(s('circle', { cx: px, cy, r: R + 3, fill: 'transparent' }));
            g.addEventListener('click', () => select(e.id));
            g.addEventListener('keydown', (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); select(e.id); } });
            B.hint(g, e.name, [{ name: 'Peak', value: e.peak ? fmt.monthYear(e.peak) : String(Math.floor(e.year)) }, { name: 'Region', value: e.region },
              ...(e.crash_pct != null ? [{ name: 'Fall after the peak', value: fmt.pct(e.crash_pct) }] : []), KINDS[e.kind].short]);
            svg.appendChild(g);
          });
        });
      }

      const flagged = (e) => (e.kind === 'model' ? B.yesno(e.detected, e.lead_weeks != null ? `Yes, ${Math.round(e.lead_weeks)} wk early` : 'Yes', 'No') : h('span', { class: 'faint', text: 'not scored' }));
      function listTable(all) {
        const rows = (all ? eps : shown()).slice().sort((a, b) => a.year - b.year);
        return B.table([
          { label: 'Peak', cls: 'n', cell: (e) => (e.peak ? fmt.monthYear(e.peak) : String(Math.floor(e.year))) },
          { label: 'Episode', cell: (e) => h('span', { class: 'chips' }, h('strong', { text: e.name }), splitTag(e)) },
          { label: 'Region', cell: (e) => e.region },
          { label: 'Evidence', cell: (e) => h('span', { class: 'yes' }, legendMark(e.kind), KINDS[e.kind].short) },
          { label: 'Run-up', cls: 'r n', cell: (e) => (e.runup_pct == null ? '' : fmt.gain(e.runup_pct)) },
          { label: 'Fall', cls: 'r n', cell: (e) => (e.crash_pct == null ? '' : fmt.pct(e.crash_pct)) },
          { label: 'Flagged before the peak', cell: flagged },
        ], rows, { scroll: true, onRow: (e) => { select(e.id); detail.scrollIntoView({ behavior: 'smooth', block: 'start' }); }, selected: (e) => e.id === st.sel });
      }
      const drawList = () => B.clear(listBox).appendChild(listTable(false));

      function drawDetail() {
        const e = byId[st.sel], k = KINDS[e.kind];
        B.resizers = B.resizers.filter((fn) => fn.keep);
        const facts = h('dl', { class: 'facts' });
        const fact = (dt, dd) => facts.appendChild(h('div', {}, h('dt', { text: dt }), h('dd', {}, dd)));
        if (e.market) fact('Market', e.market);
        fact('Peak', e.peak ? fmt.date(e.peak) : `around ${Math.floor(e.year)}`);
        if (e.runup_pct != null) fact('Rise into the peak', `${fmt.gain(e.runup_pct)}${e.runup_weeks ? ` in ${e.runup_weeks} weeks` : ''}`);
        if (e.crash_pct != null) fact('Fall after the peak', `${fmt.pct(e.crash_pct)}${e.crash_weeks ? ` in ${e.crash_weeks} weeks` : ''}`);
        if (e.kind === 'model') {
          fact('Flagged before the peak', flagged(e));
          fact('Highest score in the final 26 weeks', fmt.score(e.max_score));
        }
        const f = e.fit;
        if (f) {
          const err = Math.round(f.tc_error_weeks);
          fact('LPPLS critical time', `${fmt.date(f.tc_date)}: ${err === 0 ? 'the week of the peak' : `${Math.abs(err)} wk ${err < 0 ? 'before' : 'after'} the peak`}`);
          fact('Fit quality', `R\u00b2 ${fmt.num(f.r2, 3)}, m ${fmt.num(f.m)}, \u03c9 ${fmt.num(f.w, 1)}`);
          fact('Passes every LPPLS filter', B.yesno(f.qualified === 1));
        }
        const story = h('div', { class: 'atlas-story' },
          h('div', { class: 'chips' }, h('span', { class: 'yes' }, legendMark(e.kind), h('strong', { text: k.label })), h('span', { class: 'tag', text: e.region }), splitTag(e)),
          h('h2', { text: e.name }), h('p', { text: e.story }), facts,
          e.source ? h('p', { class: 'note', text: 'Source of the quotes: ' + e.source }) : null);

        const chartEl = h('div'), scoreEl = h('div'), left = h('div', { class: 'stack' });
        B.clear(detail).appendChild(h('section', { class: 'card' }, h('div', { class: 'atlas-detail' }, left, story)));
        if (!e.path) {
          left.appendChild(h('div', { class: 'callout' }, h('strong', { text: 'No price series for this one. ' }),
            'It is included because historians document it as a bubble. The project has no weekly prices for it, so there is nothing to fit or score.'));
        } else {
          const P = e.path, dts = P.dates.map(B.utc), n = dts.length;
          const dateAt = (i) => (i < n ? dts[i] : new Date(+dts[n - 1] + (i - n + 1) * WEEK));
          const recon = e.kind === 'reconstructed';
          const series = [{ name: recon ? 'Reconstructed path (interpolated)' : 'Weekly close', tipName: recon ? 'Reconstructed' : 'Close', color: 'var(--s1)', data: dts.map((d, i) => [d, P.close[i]]), dash: recon ? '5 3' : null, format: fmt.price }];
          const vlines = [], points = [{ x: dts[P.peak_i], y: P.close[P.peak_i], color: 'var(--crit)', legend: 'Peak' }];
          let hi = Math.max(...P.close), lo = Math.min(...P.close);
          if (f) {
            const cv = f.curve.map((v, t) => [dateAt(f.curve_from + t), v]).filter((d) => d[1] != null && d[1] > 0);
            series.push({ name: `LPPLS fit made ${f.lead_weeks} weeks before the peak`, color: 'var(--s2)', data: cv, width: 2, tip: false });
            vlines.push({ x: dateAt(f.end_i), color: 'var(--ink-2)', legend: 'Last week the fit could see' });
            vlines.push({ x: B.utc(f.tc_date), color: 'var(--s2)', legend: 'Critical time the fit predicted' });
            hi = Math.max(hi, ...cv.map((d) => d[1]).filter((v) => v < hi * 3));
          }
          if (recon) (P.anchors || []).forEach((a) => points.push({ x: B.utc(a[0]), y: a[1], color: 'var(--ink)', r: 3.5, legend: 'Published quote' }));
          left.appendChild(chartEl);
          B.lineChart(chartEl, {
            height: 330, label: `${e.name}: price path into and after the peak`,
            x: { type: 'time', domain: [dts[0], dts[n - 1]] }, y: { log: true, domain: [lo * 0.92, hi * 1.1], format: fmt.price },
            series, vlines, points, forceLegend: true, tipTitle: (d) => fmt.date(B.iso(d)),
          });
          if (recon) left.appendChild(h('p', { class: 'note', text: `This path is drawn through ${P.anchors.length} published quotes (the dark dots) with smooth interpolation between them. The weekly wiggles are not data, so the fit shows only that the published shape is LPPLS-like. It is not evidence for the model.` }));
          if (e.score && e.score.i.length) {
            left.appendChild(scoreEl);
            B.lineChart(scoreEl, {
              height: 150, label: `${e.name}: bubble score before and after the peak`,
              x: { type: 'time', domain: [dts[0], dts[n - 1]] }, y: { domain: [0, 1], nice: false, tickValues: [0, 0.5, 1], format: (v) => v.toFixed(1) },
              series: [{ name: e.split === 'holdout' ? 'Bubble score from the model frozen at the end of 2021' : e.split === 'embargo' ? 'Bubble score (walk-forward)' : 'Bubble score from a model that never saw this era', tipName: 'Score', color: 'var(--s1)', data: e.score.i.map((i, t) => [dts[i], e.score.v[t]]), area: true, format: fmt.score }],
              hlines: [{ y: 0.5 }], vlines: [{ x: dts[P.peak_i], color: 'var(--crit)', label: 'peak' }], forceLegend: true,
              legend: [{ name: 'Alarm line at 0.5', color: 'var(--ink-3)', kind: 'dash' }], tipTitle: (d) => 'Week ending ' + fmt.date(B.iso(d)),
            });
            if (e.split === 'development') left.appendChild(h('p', { class: 'note', text: 'Gaps in the score are weeks left out of scoring as ambiguous: those 27 to 52 weeks before the peak and the 13 after it.' }));
          } else if (e.kind === 'case') {
            left.appendChild(h('p', { class: 'note', text: 'No score: the classifier needs three years of weekly history before it will score a week, and this series starts too close to the peak.' }));
          }
        }
      }

      function select(id) { st.sel = id; drawTimeline(); drawDetail(); drawList(); }
      drawTimeline.keep = true;
      B.onResize(drawTimeline);
      chips(); drawTimeline(); drawDetail(); drawList();
    },
  });
})();
