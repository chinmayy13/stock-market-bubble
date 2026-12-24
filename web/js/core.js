/* Bulbula dashboard core: DOM helper, formatting, data loading, state, router. */
(function () {
  'use strict';
  const B = (window.B = { views: {}, order: [], cache: {}, resizers: [] });
  const SVG_NS = 'http://www.w3.org/2000/svg';

  // ---------------------------------------------------------------- DOM helper
  // h('div', {class: 'x', onclick: fn}, 'text', childNode, [more])
  function build(ns, tag, attrs, kids) {
    const el = ns ? document.createElementNS(ns, tag) : document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k === 'text') el.textContent = v;
      else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
      else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? '' : v);
    }
    const add = (c) => {
      if (c == null || c === false) return;
      if (Array.isArray(c)) c.forEach(add);
      else el.appendChild(c instanceof Node ? c : document.createTextNode(String(c)));
    };
    kids.forEach(add);
    return el;
  }
  B.h = (tag, attrs, ...kids) => build(null, tag, attrs, kids);
  B.s = (tag, attrs, ...kids) => build(SVG_NS, tag, attrs, kids);
  B.clear = (el) => { el.replaceChildren(); return el; };

  // ---------------------------------------------------------------- formatting
  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const nf = (d) => new Intl.NumberFormat('en-IN', { minimumFractionDigits: d, maximumFractionDigits: d });
  B.fmt = {
    num: (v, d = 2) => (v == null || isNaN(v) ? 'n/a' : nf(d).format(v)),
    int: (v) => (v == null || isNaN(v) ? 'n/a' : nf(0).format(Math.round(v))),
    score: (v) => (v == null || isNaN(v) ? 'n/a' : v.toFixed(2)),
    pct: (v, d = 0) => (v == null || isNaN(v) ? 'n/a' : (v < 0 ? '\u2212' : '') + Math.abs(v * 100).toFixed(d) + '%'),
    spct: (v, d = 0) => (v == null || isNaN(v) ? 'n/a' : (v >= 0 ? '+' : '\u2212') + Math.abs(v * 100).toFixed(d) + '%'),
    signed: (v, d = 2) => (v == null || isNaN(v) ? 'n/a' : (v >= 0 ? '+' : '\u2212') + Math.abs(v).toFixed(d)),
    // multiples for very large run-ups: +9,114% reads better as 92x
    gain: (v) => (v == null || isNaN(v) ? 'n/a' : v >= 9 ? nf(0).format(v + 1) + '\u00d7' : '+' + (v * 100).toFixed(0) + '%'),
    date: (iso) => { if (!iso) return 'n/a'; const [y, m, d] = String(iso).slice(0, 10).split('-'); return `${+d} ${MONTHS[+m - 1]} ${y}`; },
    monthYear: (iso) => { if (!iso) return 'n/a'; const [y, m] = String(iso).slice(0, 10).split('-'); return `${MONTHS[+m - 1]} ${y}`; },
    price: (v) => (v == null || isNaN(v) ? 'n/a' : v >= 1000 ? nf(0).format(v) : v >= 10 ? nf(1).format(v) : nf(2).format(v)),
    rupees: (v) => {
      if (v == null || isNaN(v)) return 'n/a';
      const a = Math.abs(v), sign = v < 0 ? '\u2212' : '';
      if (a >= 1e7) return `${sign}\u20b9${(a / 1e7).toFixed(2)} crore`;
      if (a >= 1e5) return `${sign}\u20b9${(a / 1e5).toFixed(2)} lakh`;
      return `${sign}\u20b9${nf(0).format(a)}`;
    },
    // compact rupees for axis ticks: lakh (L) and crore (cr)
    rupeesShort: (v) => {
      const a = Math.abs(v), sign = v < 0 ? '\u2212' : '';
      if (a >= 1e7) return `${sign}\u20b9${(a / 1e7).toFixed(a >= 1e8 ? 0 : 1)} cr`;
      if (a >= 1e5) return `${sign}\u20b9${(a / 1e5).toFixed(a >= 1e6 ? 0 : 1)} L`;
      return `${sign}\u20b9${nf(0).format(a)}`;
    },
    weeks: (v) => (v == null || isNaN(v) ? 'n/a' : `${Math.round(v)} wk`),
  };
  // lower-case the first letter of a name for use mid-sentence, leaving acronyms alone
  B.lc = (name) => (/^[A-Z]{2,}/.test(name) ? name : name.charAt(0).toLowerCase() + name.slice(1));
  B.list = (items) => (items.length < 2 ? items.join('') : items.slice(0, -1).join(', ') + ' or ' + items[items.length - 1]);
  B.plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
  B.utc = (iso) => new Date(iso + 'T00:00:00Z');
  B.iso = (d) => d.toISOString().slice(0, 10);

  // ---------------------------------------------------------------- data
  B.load = function (name) {
    if (!B.cache[name]) {
      B.cache[name] = fetch(`data/${name}.json`).then((r) => {
        if (!r.ok) throw new Error(`Could not load data/${name}.json (${r.status}). Run "bulbula export" and reload.`);
        return r.json();
      });
      B.cache[name].catch(() => { delete B.cache[name]; });
    }
    return B.cache[name];
  };

  // ---------------------------------------------------------------- score states
  const ICONS = {
    Calm: 'M5 12.5l4.2 4.2L19 7',                                                   // check
    Watch: 'M2.5 12s3.5-6.5 9.5-6.5S21.5 12 21.5 12s-3.5 6.5-9.5 6.5S2.5 12 2.5 12zM12 9.2a2.8 2.8 0 100 5.6 2.8 2.8 0 000-5.6z', // eye
    Froth: 'M12 4l9 16H3L12 4zM12 10v4.5M12 17.2v.3',                               // warning triangle
    Critical: 'M8 3h8l5 5v8l-5 5H8l-5-5V8l5-5zM12 7.5v6M12 16.4v.3',                // octagon
    yes: 'M5 12.5l4.2 4.2L19 7',
    no: 'M6 6l12 12M18 6L6 18',
  };
  B.STATES = [
    { name: 'Calm', lo: 0, hi: 0.25, color: 'var(--good)' },
    { name: 'Watch', lo: 0.25, hi: 0.5, color: 'var(--warn)' },
    { name: 'Froth', lo: 0.5, hi: 0.75, color: 'var(--serious)' },
    { name: 'Critical', lo: 0.75, hi: 1.01, color: 'var(--crit)' },
  ];
  B.stateOf = (score) => B.STATES.find((s) => score < s.hi) || B.STATES[3];
  B.icon = (name, color) => B.s('svg', { viewBox: '0 0 24 24', 'aria-hidden': 'true' },
    B.s('path', { d: ICONS[name], fill: 'none', stroke: color || 'currentColor', 'stroke-width': 2.2, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
  B.pill = (score, big) => {
    if (score == null || isNaN(score)) return B.h('span', { class: 'tag', text: 'no score yet' });
    const st = B.stateOf(score);
    return B.h('span', { class: `pill ${st.name.toLowerCase()}${big ? ' big' : ''}` }, B.icon(st.name, st.color), st.name);
  };
  B.yesno = (flag, yes = 'Yes', no = 'No') => B.h('span', { class: flag ? 'yes' : 'no' },
    B.icon(flag ? 'yes' : 'no', flag ? 'var(--good)' : 'var(--crit)'), flag ? yes : no);

  // ---------------------------------------------------------------- tooltip
  const tipEl = () => document.getElementById('tip');
  B.tip = {
    show(evt, title, rows) {
      const el = tipEl();
      B.clear(el);
      if (title) el.appendChild(B.h('div', { class: 't', text: title }));
      (rows || []).forEach((r) => {
        if (typeof r === 'string') { el.appendChild(B.h('div', { text: r })); return; }
        el.appendChild(B.h('div', { class: 'row' },
          B.h('span', {}, r.color ? B.h('i', { style: { background: r.color } }) : null, r.name),
          B.h('b', { text: r.value })));
      });
      el.hidden = false;
      const pad = 14, w = el.offsetWidth, hgt = el.offsetHeight;
      let x = evt.clientX + pad, y = evt.clientY + pad;
      if (x + w > window.innerWidth - 8) x = evt.clientX - w - pad;
      if (y + hgt > window.innerHeight - 8) y = evt.clientY - hgt - pad;
      el.style.left = Math.max(8, x) + 'px';
      el.style.top = Math.max(8, y) + 'px';
    },
    hide() { const el = tipEl(); if (el) el.hidden = true; },
  };
  // give any element a hover/focus tooltip
  B.hint = (el, title, rows) => {
    el.addEventListener('pointermove', (e) => B.tip.show(e, title, typeof rows === 'function' ? rows() : rows));
    el.addEventListener('pointerleave', B.tip.hide);
    return el;
  };

  // ---------------------------------------------------------------- shared pieces
  B.card = function (title, sub, ...body) {
    const tools = B.h('div', { class: 'card-tools' });
    const head = B.h('div', { class: 'card-head' },
      B.h('div', {}, B.h('h3', { text: title }), sub ? B.h('p', { class: 'sub', text: sub }) : null), tools);
    const el = B.h('section', { class: 'card' }, title ? head : null, body);
    el.tools = tools;
    return el;
  };
  B.tile = (big, label, cap, unit) => B.h('div', { class: 'tile' },
    B.h('div', { class: 'big' }, big, unit ? B.h('small', { text: ' ' + unit }) : null),
    B.h('div', { class: 'label', text: label }), cap ? B.h('div', { class: 'cap', text: cap }) : null);
  B.head = (eyebrow, title, lede) => B.h('header', { class: 'view-head' },
    B.h('div', { class: 'eyebrow', text: eyebrow }), B.h('h1', { text: title }), lede ? B.h('p', { class: 'lede', text: lede }) : null);

  // table from column specs: {label, cls, cell: (row) => Node|string}
  B.table = function (cols, rows, opts = {}) {
    const thead = B.h('thead', {}, B.h('tr', {}, cols.map((c) => B.h('th', { class: c.cls && c.cls.includes('r') ? 'r' : null, text: c.label }))));
    const tbody = B.h('tbody', {}, rows.map((r, i) => {
      const tr = B.h('tr', { class: [opts.onRow ? 'click' : '', opts.selected && opts.selected(r) ? 'sel' : ''].join(' ').trim() || null },
        cols.map((c) => B.h('td', { class: c.cls || null }, c.cell(r, i))));
      if (opts.onRow) { tr.tabIndex = 0; tr.addEventListener('click', () => opts.onRow(r)); tr.addEventListener('keydown', (e) => { if (e.key === 'Enter') opts.onRow(r); }); }
      return tr;
    }));
    return B.h('div', { class: 'table-wrap' + (opts.scroll ? ' scroll-y' : '') }, B.h('table', {}, thead, tbody));
  };
  // inline bar: value in [min, max], optional interval and reference tick
  B.bar = function (v, o = {}) {
    const min = o.min ?? 0, max = o.max ?? 1, pos = (x) => Math.max(0, Math.min(100, ((x - min) / (max - min)) * 100));
    const bar = B.h('div', { class: 'bar' + (o.cls ? ' ' + o.cls : '') });
    if (o.dot) bar.appendChild(B.h('span', { class: 'dotm', style: { left: pos(v) + '%', background: o.color || null } }));
    else bar.appendChild(B.h('i', { style: { width: pos(v) + '%', background: o.color || null } }));
    if (o.lo != null && o.hi != null) bar.appendChild(B.h('span', { class: 'whisk', style: { left: pos(o.lo) + '%', width: pos(o.hi) - pos(o.lo) + '%' } }));
    if (o.ref != null) bar.appendChild(B.h('span', { class: 'tick', style: { left: `calc(${pos(o.ref)}% - 1px)` } }));
    return bar;
  };
  B.barCell = (v, text, o) => B.h('div', { class: 'barcell' }, B.bar(v, o), B.h('span', { class: 'v', text }));

  // chart/table toggle for a card: getTable() returns a table node
  B.tableToggle = function (card, chartEl, getTable) {
    let tableEl = null;
    const btn = B.h('button', { class: 'btn small', type: 'button', 'aria-pressed': 'false', text: 'Table' });
    btn.addEventListener('click', () => {
      const on = btn.getAttribute('aria-pressed') !== 'true';
      btn.setAttribute('aria-pressed', String(on));
      if (on) { tableEl = getTable(); chartEl.after(tableEl); chartEl.hidden = true; }
      else { if (tableEl) tableEl.remove(); chartEl.hidden = false; B.fireResize(); }
    });
    card.tools.appendChild(btn);
  };
  // evenly thin a long series for a readable table
  B.thin = (n, max = 60) => { const step = Math.max(1, Math.ceil(n / max)); const out = []; for (let i = n - 1; i >= 0; i -= step) out.push(i); return out.reverse(); };

  // ---------------------------------------------------------------- state that survives a reload
  B.state = {
    monitor: { series: 'nifty50', k: null },
    atlas: { sel: null, filter: 'all' },
    research: { q: '' },
    risk: { series: 'nifty50', amber: 0.5, red: 0.7, eAmber: 0.6, eRed: 0.25, memory: 26, cost: 10, portfolio: 1000000, equity: 70, scenario: 3 },
    lab: { series: 'nifty50', end: null, weeks: 156, m: 0.5, w: 8, tc: 0.05 },
    ui: { theme: 'auto' },
  };
  const hot = window.claude && window.claude.hot;
  function restore(data) {
    if (!data || typeof data !== 'object') return;
    for (const k of Object.keys(B.state)) if (data[k] && typeof data[k] === 'object') Object.assign(B.state[k], data[k]);
  }
  try { hot && hot.snapshot && hot.snapshot(() => B.state); } catch (e) { /* state simply will not persist */ }

  // ---------------------------------------------------------------- resize
  B.onResize = (fn) => B.resizers.push(fn);
  B.fireResize = () => B.resizers.forEach((fn) => { try { fn(); } catch (e) { /* a detached chart */ } });
  let rt = null, lastW = window.innerWidth;
  window.addEventListener('resize', () => {
    if (window.innerWidth === lastW) return;
    lastW = window.innerWidth;
    clearTimeout(rt); rt = setTimeout(B.fireResize, 120);
  });

  // ---------------------------------------------------------------- router
  B.view = function (name, def) { B.views[name] = def; B.order.push(name); };
  let token = 0;
  async function route() {
    const name = B.views[location.hash.slice(1)] ? location.hash.slice(1) : B.order[0];
    const def = B.views[name], main = document.getElementById('main'), my = ++token;
    document.querySelectorAll('.nav a').forEach((a) => {
      if (a.getAttribute('href') === '#' + name) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
    });
    B.resizers = [];
    B.tip.hide();
    if (B.cleanup) { try { B.cleanup(); } catch (e) { /* ignore */ } B.cleanup = null; }
    const root = B.h('div', { class: 'view' }, B.h('div', { class: 'loading', text: 'Loading ' + def.title + '\u2026' }));
    main.replaceChildren(root);
    try {
      const data = await Promise.all((def.data || []).map(B.load));
      if (my !== token) return;
      B.clear(root);
      await def.render(root, ...data);
    } catch (err) {
      if (my !== token) return;
      B.clear(root).appendChild(B.h('div', { class: 'error' }, B.h('strong', { text: 'This view could not load. ' }), String(err.message || err)));
      console.error(err);
    }
    window.scrollTo(0, 0);
  }

  B.start = function () {
    const boot = (data) => {
      restore(data);
      B.theme.set(B.state.ui.theme);
      window.addEventListener('hashchange', route);
      B.load('summary').then((s) => {
        const foot = document.getElementById('asof');
        if (foot) foot.textContent = `Data to ${B.fmt.date(s.as_of)}`;
      }).catch(() => {});
      route();
    };
    if (hot && hot.ready) hot.ready(boot); else boot((hot && hot.data) || {});
  };

  // ---------------------------------------------------------------- theme
  // Auto follows the viewer's data-theme stamp or the system setting. Light and Dark are the
  // reader's pick: data-pick on <html>, which the stylesheet ranks above both. Charts take
  // their colours from CSS variables, so a switch needs no redraw.
  const THEME_KEY = 'bulbula.theme';
  const isPick = (t) => t === 'light' || t === 'dark';
  B.theme = {
    get: () => { const t = document.documentElement.getAttribute('data-pick'); return isPick(t) ? t : 'auto'; },
    set(choice) {
      const root = document.documentElement, pick = isPick(choice) ? choice : 'auto';
      if (pick === 'auto') root.removeAttribute('data-pick'); else root.setAttribute('data-pick', pick);
      B.state.ui.theme = pick;
      try {
        if (pick === 'auto') localStorage.removeItem(THEME_KEY); else localStorage.setItem(THEME_KEY, pick);
      } catch (e) { /* storage is unavailable: the pick lasts for this visit */ }
      document.querySelectorAll('.theme button').forEach((b) => b.setAttribute('aria-pressed', String(b.value === pick)));
    },
    bind(group) {
      group.addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) B.theme.set(b.value); });
      B.theme.set(B.theme.get());
    },
  };
})();
