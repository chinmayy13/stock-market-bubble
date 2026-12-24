/* Bulbula charts: one line-chart primitive, a sparkline and the seven-petal score flower. */
(function () {
  'use strict';
  const B = window.B, { h, s } = B;

  function logTicks(lo, hi) {
    const out = [];
    for (let k = Math.floor(Math.log10(lo)); k <= Math.ceil(Math.log10(hi)); k++) {
      for (const mant of [1, 2, 5]) { const v = mant * Math.pow(10, k); if (v >= lo && v <= hi) out.push(v); }
    }
    if (out.length < 3) return Scales.ticks(lo, hi, 5);
    if (out.length > 7) return out.filter((v) => /^1/.test(v.toExponential()));
    return out;
  }

  /* lineChart(el, cfg)
     cfg.x      { type: 'time' | 'linear', domain: [a, b], format: fn, ticks: n }
     cfg.y      { domain: [a, b], log: bool, format: fn, ticks: n, nice: bool }
     cfg.series [{ name, color, data: [[x, y], ...], dash, width, area, opacity, tip: false, legend: false }]
     cfg.bands  [{ x0, x1, color, opacity }]            vertical shaded intervals
     cfg.hlines [{ y, label, color, dash }]
     cfg.vlines [{ x, label, color, dash }]
     cfg.points [{ x, y, color, r, label }]
     cfg.legend extra legend entries [{ name, color, kind: 'box' | 'dash' }]
     cfg.onClick(xValue), cfg.tipTitle(xValue), cfg.tipExtra(xValue) -> rows
  */
  B.lineChart = function (el, cfg) {
    el.classList.add('chart');
    const draw = () => {
      if (!el.isConnected || el.hidden) return;
      const c = typeof cfg === 'function' ? cfg() : cfg;
      B.clear(el);
      const shown = c.series.filter((d) => d.legend !== false && d.name);
      // reference lines and marked points can be named in the legend instead of on the plot,
      // which keeps labels from piling up when several sit at nearly the same date
      const seen = new Set();
      const extra = [...(c.legend || []),
        ...(c.vlines || []).filter((l) => l.legend).map((l) => ({ name: l.legend, color: l.color || 'var(--ink-2)', kind: l.dash === '0' ? 'line' : 'dash' })),
        ...(c.points || []).filter((q) => q.legend).map((q) => ({ name: q.legend, color: q.color || 'var(--ink)', kind: 'dot' })),
      ].filter((d) => !seen.has(d.name) && seen.add(d.name));
      if (shown.length + extra.length > 1 || c.forceLegend) {
        el.appendChild(h('div', { class: 'legend' },
          shown.map((d) => h('span', {}, h('i', { class: d.dash ? 'dash' : null, style: { borderColor: d.color } }), d.name)),
          extra.map((d) => h('span', {}, h('i', { class: d.kind || 'box', style: d.kind === 'dash' || d.kind === 'line' ? { borderColor: d.color } : { background: d.color } }), d.name))));
      }
      const W = Math.max(280, el.clientWidth), H = c.height || 260;
      const m = Object.assign({ t: 10, r: 14, b: 26, l: 50 }, c.margin);
      if (c.x.title) m.b += 16;                              // room for the axis titles
      if (c.y.title) m.t += 16;
      const svg = s('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': c.label || 'Chart' });
      el.appendChild(svg);
      const xs = (c.x.type === 'time' ? Scales.utc() : Scales.linear()).domain(c.x.domain).range([m.l, W - m.r]);
      const ys = (c.y.log ? Scales.log() : Scales.linear()).domain(c.y.domain).range([H - m.b, m.t]);
      if (!c.y.log && c.y.nice !== false) ys.nice(c.y.ticks || 5);
      const yf = c.y.format || ((v) => v), xf = c.x.format || (c.x.type === 'time' ? null : (v) => v);
      const g = (cls) => { const n = s('g', { class: cls }); svg.appendChild(n); return n; };

      // grid and axes
      const grid = g('grid');
      const yt = c.y.tickValues || (c.y.log ? logTicks(ys.domain()[0], ys.domain()[1]) : ys.ticks(c.y.ticks || 5));
      yt.forEach((v) => {
        grid.appendChild(s('line', { x1: m.l, x2: W - m.r, y1: ys(v), y2: ys(v) }));
        grid.appendChild(s('text', { x: m.l - 8, y: ys(v), dy: '0.32em', 'text-anchor': 'end', text: yf(v) }));
      });
      const nx = c.x.ticks || Math.max(3, Math.floor((W - m.l - m.r) / 90));
      const xt = c.x.tickValues || xs.ticks(nx);
      const xfmt = xf || xs.tickFormat(nx);
      xt.forEach((v) => grid.appendChild(s('text', { x: xs(v), y: H - m.b + 16, 'text-anchor': 'middle', text: xfmt(v) })));
      svg.appendChild(s('line', { class: 'axis-line', x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }));
      if (c.y.title) svg.appendChild(s('text', { x: 2, y: m.t - 10, text: c.y.title }));
      if (c.x.title) svg.appendChild(s('text', { x: W - m.r, y: H - 4, 'text-anchor': 'end', text: c.x.title }));

      const clipX = (v) => Math.max(m.l, Math.min(W - m.r, xs(v)));
      const clipY = (v) => Math.max(m.t, Math.min(H - m.b, ys(v)));
      (c.bands || []).forEach((b) => {
        const x0 = clipX(b.x0), x1 = clipX(b.x1);
        if (x1 > x0) svg.appendChild(s('rect', { x: x0, y: m.t, width: x1 - x0, height: H - m.b - m.t, fill: b.color, opacity: b.opacity ?? 0.12 }));
      });
      (c.hbands || []).forEach((b) => {
        const y0 = clipY(b.y1), y1 = clipY(b.y0);
        if (y1 > y0) svg.appendChild(s('rect', { x: m.l, y: y0, width: W - m.r - m.l, height: y1 - y0, fill: b.color, opacity: b.opacity ?? 0.08 }));
      });
      (c.hlines || []).forEach((l) => {
        svg.appendChild(s('line', { x1: m.l, x2: W - m.r, y1: ys(l.y), y2: ys(l.y), stroke: l.color || 'var(--ink-3)', 'stroke-dasharray': l.dash || '4 3', 'stroke-width': 1 }));
        if (l.label) svg.appendChild(s('text', { class: 'anno', x: m.l + 6, y: ys(l.y) - 5, 'text-anchor': 'start', text: l.label }));
      });

      const inDomain = (v) => v != null && isFinite(v) && (!c.y.log || v > 0);
      const px = (d) => xs(d[0]), py = (d) => clipY(d[1]), ok = (d) => inDomain(d[1]);
      c.series.forEach((d) => {
        if (d.area) {
          const base = ys(Math.max(ys.domain()[0], d.base ?? ys.domain()[0]));
          svg.appendChild(s('path', { d: Scales.areaPath(d.data, px, py, base, ok), fill: d.color, opacity: 0.1 }));
        }
        svg.appendChild(s('path', { class: 'series', d: Scales.linePath(d.data, px, py, ok), stroke: d.color, 'stroke-width': d.width || 2,
          'stroke-dasharray': d.dash || null, opacity: d.opacity ?? 1 }));
      });
      (c.vlines || []).forEach((l) => {
        const x = xs(l.x);
        if (x < m.l - 1 || x > W - m.r + 1) return;
        svg.appendChild(s('line', { x1: x, x2: x, y1: m.t, y2: H - m.b, stroke: l.color || 'var(--ink-2)', 'stroke-dasharray': l.dash || '2 3', 'stroke-width': 1.2 }));
        if (l.label) {
          const right = x > W - m.r - 110;
          svg.appendChild(s('text', { class: 'anno', x: x + (right ? -5 : 5), y: m.t + 10 + (l.row || 0) * 13, 'text-anchor': right ? 'end' : 'start', text: l.label }));
        }
      });
      (c.points || []).forEach((p) => {
        if (!inDomain(p.y)) return;
        const x = xs(p.x), y = ys(p.y);
        if (x < m.l - 1 || x > W - m.r + 1) return;
        svg.appendChild(s('circle', { cx: x, cy: y, r: p.r || 4.5, fill: p.color || 'var(--ink)', stroke: 'var(--surface)', 'stroke-width': 2 }));
        if (p.label) svg.appendChild(s('text', { class: 'anno', x, y: y - 9, 'text-anchor': x > W - m.r - 60 ? 'end' : x < m.l + 60 ? 'start' : 'middle', text: p.label }));
      });

      // hover layer: crosshair, focus dots, tooltip
      const tipSeries = c.series.filter((d) => d.tip !== false && d.data.length);
      if (!tipSeries.length || c.hover === false) return;
      const cross = s('line', { class: 'cross', y1: m.t, y2: H - m.b, visibility: 'hidden' });
      const dots = tipSeries.map((d) => s('circle', { class: 'focus', r: 4, fill: d.color, visibility: 'hidden' }));
      svg.appendChild(cross); dots.forEach((d) => svg.appendChild(d));
      const hit = s('rect', { class: 'hit', x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b });
      svg.appendChild(hit);
      const nearest = (evt) => {
        const box = svg.getBoundingClientRect(), xv = +xs.invert((evt.clientX - box.left) * (W / box.width));
        // snap to the nearest point of the densest series
        const lead = tipSeries.reduce((a, b) => (b.data.length > a.data.length ? b : a));
        const i = Scales.nearestIndex(lead.data, xv, (d) => +d[0]);
        return lead.data[Math.max(0, Math.min(lead.data.length - 1, i))][0];
      };
      const move = (evt) => {
        const x0 = nearest(evt);
        cross.setAttribute('x1', xs(x0)); cross.setAttribute('x2', xs(x0)); cross.setAttribute('visibility', 'visible');
        const rows = [];
        tipSeries.forEach((d, k) => {
          const i = bis(d.data, +x0), p = d.data[Math.max(0, Math.min(d.data.length - 1, i))];
          const span = Math.abs(+p[0] - +x0), tol = c.tipTolerance ?? Infinity;
          if (!inDomain(p[1]) || span > tol) { dots[k].setAttribute('visibility', 'hidden'); return; }
          dots[k].setAttribute('cx', xs(p[0])); dots[k].setAttribute('cy', clipY(p[1])); dots[k].setAttribute('visibility', 'visible');
          rows.push({ name: d.tipName || d.name, color: d.color, value: (d.format || yf)(p[1]) });
        });
        if (c.tipExtra) rows.push(...(c.tipExtra(x0) || []));
        B.tip.show(evt, c.tipTitle ? c.tipTitle(x0) : xfmt(x0), rows);
      };
      hit.addEventListener('pointermove', move);
      hit.addEventListener('pointerleave', () => { cross.setAttribute('visibility', 'hidden'); dots.forEach((d) => d.setAttribute('visibility', 'hidden')); B.tip.hide(); });
      if (c.onClick) { hit.style.cursor = 'pointer'; hit.addEventListener('click', (evt) => c.onClick(nearest(evt))); }
    };
    draw();
    B.onResize(draw);
    return { redraw: draw };
  };

  // sparkline with an emphasised endpoint; values in [0, 1] by default
  B.spark = function (values, o = {}) {
    const W = 160, H = 28, n = values.length, lo = o.min ?? 0, hi = o.max ?? 1;
    const x = (i) => 2 + (i / Math.max(1, n - 1)) * (W - 6), y = (v) => H - 3 - ((v - lo) / (hi - lo)) * (H - 6);
    const pts = values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`);
    const svg = s('svg', { class: 'spark', viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: 'none', 'aria-hidden': 'true' });
    if (o.ref != null) svg.appendChild(s('line', { x1: 0, x2: W, y1: y(o.ref), y2: y(o.ref), stroke: 'var(--axis)', 'stroke-dasharray': '2 3', 'vector-effect': 'non-scaling-stroke' }));
    svg.appendChild(s('polygon', { points: `${x(0)},${H} ${pts.join(' ')} ${x(n - 1)},${H}`, fill: 'var(--ink-3)', opacity: 0.12 }));
    svg.appendChild(s('polyline', { points: pts.join(' '), fill: 'none', stroke: 'var(--ink-2)', 'stroke-width': 1.5, 'vector-effect': 'non-scaling-stroke', 'stroke-linejoin': 'round' }));
    svg.appendChild(s('circle', { cx: x(n - 1), cy: y(values[n - 1]), r: 2.6, fill: o.color || 'var(--ink)' }));
    return svg;
  };

  /* The score flower. Seven petals, one per indicator; petal length is that indicator's own
     vote (0 to 1), colour is the vote's state, and a faded petal carries no weight in the
     committee. The dashed ring is the 0.5 decision line. */
  B.flower = function (el, items, score) {
    const R = 104, r0 = 26, cx = 170, cy = 150, n = items.length;
    const len = (v) => r0 + Math.max(0, Math.min(1, v || 0)) * (R - r0);
    const petal = (v) => {
      const L = len(v), wdt = 15 + 9 * Math.max(0, Math.min(1, v || 0));
      return `M0,${-r0 + 4} C${wdt},${-r0 - 6} ${wdt},${-L + 14} 0,${-L} C${-wdt},${-L + 14} ${-wdt},${-r0 - 6} 0,${-r0 + 4}Z`;
    };
    let svg = el.querySelector('svg');
    if (!svg) {
      el.classList.add('flower');
      svg = s('svg', { viewBox: '0 0 340 300', role: 'img' });
      el.appendChild(svg);
      [0.25, 0.5, 0.75, 1].forEach((v) => svg.appendChild(s('circle', { class: 'ring' + (v === 0.5 ? ' half' : ''), cx, cy, r: len(v) })));
      const la = Math.PI / n;                                   // halfway between the first two petals
      svg.appendChild(s('text', { x: cx + Math.sin(la) * (len(0.5) + 4), y: cy - Math.cos(la) * (len(0.5) + 4), class: 'v', 'text-anchor': 'start', text: '0.5' }));
      items.forEach((it, i) => {
        const a = (i / n) * 360, rad = ((a - 90) * Math.PI) / 180;
        svg.appendChild(s('line', { class: 'spoke', x1: cx, y1: cy, x2: cx + Math.cos(rad) * R, y2: cy + Math.sin(rad) * R }));
        const p = s('path', { class: 'petal', transform: `translate(${cx},${cy}) rotate(${a})`, 'data-i': i, tabindex: 0 });
        svg.appendChild(p);
        const lx = cx + Math.cos(rad) * (R + 16), ly = cy + Math.sin(rad) * (R + 16);
        const anchor = Math.abs(Math.cos(rad)) < 0.25 ? 'middle' : Math.cos(rad) > 0 ? 'start' : 'end';
        svg.appendChild(s('text', { x: lx, y: ly, 'text-anchor': anchor, 'data-l': i, text: it.short }));
        svg.appendChild(s('text', { class: 'v', x: lx, y: ly + 13, 'text-anchor': anchor, 'data-v': i }));
      });
      svg.appendChild(s('circle', { class: 'core', cx, cy, r: r0 - 3 }));
    }
    svg.setAttribute('aria-label', `Indicator votes: ${items.map((it) => `${it.short} ${it.vote == null ? 'n/a' : it.vote.toFixed(2)}`).join(', ')}. Committee score ${score == null ? 'n/a' : score.toFixed(2)}.`);
    items.forEach((it, i) => {
      const p = svg.querySelector(`path[data-i="${i}"]`), v = it.vote;
      p.setAttribute('d', petal(v));
      p.setAttribute('fill', v == null ? 'var(--line)' : B.stateOf(v).color);
      p.setAttribute('class', 'petal' + (it.weight > 0 ? '' : ' zero'));
      p.onpointermove = (e) => B.tip.show(e, it.name, [
        { name: 'Vote on its own', value: v == null ? 'n/a' : v.toFixed(2) },
        { name: 'Weight in the committee', value: it.weight.toFixed(2) },
        it.weight > 0 ? 'Counts toward the score.' : 'Shown for context. Its weight is zero.']);
      p.onpointerleave = B.tip.hide;
      svg.querySelector(`text[data-v="${i}"]`).textContent = v == null ? 'n/a' : v.toFixed(2);
    });
  };
})();
