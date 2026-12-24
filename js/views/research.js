/* Research: the literature study that picked the seven indicators. */
(function () {
  'use strict';
  const B = window.B, { h, s, fmt } = B;

  B.view('research', {
    title: 'Research',
    data: ['literature', 'summary'],
    render(root, L, S) {
      const st = B.state.research;
      const fams = [...L.families].sort((a, b) => a.rank - b.rank), famBy = Object.fromEntries(fams.map((f) => [f.key, f]));
      const indName = Object.fromEntries(S.indicators.map((i) => [i.key, i.name]));
      const papers = [...L.papers].sort((a, b) => a.year - b.year || a.id.localeCompare(b.id));
      const kinds = Object.entries(L.kinds).sort((a, b) => b[1] - a[1]), schools = Object.entries(L.schools).sort((a, b) => b[1] - a[1]);
      const hidden = fams.filter((f) => !f.observable), top = fams[0];

      root.appendChild(B.head('Research', `Crash precursors in ${L.n_papers} papers`,
        `Each paper on bubbles and crashes, published ${L.year_min} to ${L.year_max}, was coded for the precursors it proposes, tests or documents. Counting and weighting those codes ranks ${L.n_families} families of precursor. The seven best-supported families that can be measured from price alone became the model\u2019s indicators.`));

      root.appendChild(h('div', { class: 'grid g-4' },
        B.tile(String(L.n_papers), 'Papers coded', `${kinds.map(([k, n]) => `${n} ${k}`).join(', ')}.`),
        B.tile(String(L.n_families), 'Precursor families', `${fams.filter((f) => f.observable).length} can be measured from price history; ${hidden.length} need other data.`),
        B.tile(String(L.n_selected), 'Selected as indicators', 'The best-supported price-observable families.'),
        B.tile(fmt.pct(top.share), 'Share citing the top family', `${top.name}: ${top.papers} papers (95% interval ${fmt.pct(top.share_lo)} to ${fmt.pct(top.share_hi)}).`)));

      // ---- ranking
      const maxShare = Math.max(...fams.map((f) => f.share_hi));
      root.appendChild(B.card('Evidence ranking of the precursor families',
        'The bar is the share of papers that cite the family; the whisker is a 95% bootstrap interval from resampling papers. Rank uses an evidence weight that counts empirical tests above theory and discounts papers from the same research school.',
        B.table([
          { label: 'Rank', cls: 'n', cell: (f) => `${f.rank}` },
          { label: 'Family', cell: (f) => h('div', {}, h('strong', { text: f.name }), h('div', { class: 'muted', style: { fontSize: '12.5px', maxWidth: '52ch' }, text: f.note })) },
          { label: 'Papers', cls: 'r n', cell: (f) => String(f.papers) },
          { label: 'Share of papers', cell: (f) => B.barCell(f.share, fmt.pct(f.share), { min: 0, max: maxShare * 1.05, lo: f.share_lo, hi: f.share_hi, cls: f.selected ? '' : 'neutral' }) },
          { label: 'Rank range', cls: 'n', cell: (f) => (f.rank_lo === f.rank_hi ? `${f.rank_lo}` : `${f.rank_lo} to ${f.rank_hi}`) },
          { label: 'Outcome', cell: (f) => (f.selected ? h('span', { class: 'tag on', text: indName[f.indicator] || 'selected' })
            : h('span', { class: 'tag', text: f.observable ? 'observable, ranked too low' : 'needs data beyond price' })) },
          { label: 'Selected in resamples', cls: 'r n', cell: (f) => (f.selection_stability == null ? 'n/a' : fmt.pct(f.selection_stability)) },
        ], fams),
        h('p', { class: 'note', text: `Left out: ${hidden.map((f) => B.lc(f.name)).join(', ')}. The literature supports them, some strongly, but they need volume, credit or issuance data that does not exist for every market back to the 1880s. That is a limit of this project, not a finding that they do not matter.` })));

      // ---- paper by family matrix
      const mEl = h('div', { class: 'table-wrap' });
      const cw = 15, rh = 20, left = 196, topPad = 30;
      const W = left + papers.length * cw + 8, H = topPad + fams.length * rh + 6;
      const svg = s('svg', { class: 'matrix', width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Which paper cites which family' });
      fams.forEach((f, r) => {
        svg.appendChild(s('text', { x: left - 8, y: topPad + r * rh + 13, 'text-anchor': 'end', text: f.name.length > 30 ? f.name.slice(0, 29) + '\u2026' : f.name, style: f.selected ? 'font-weight:600;fill:var(--ink)' : null }));
      });
      let lastDecade = null;
      papers.forEach((p, cI) => {
        const x = left + cI * cw, dec = Math.floor(p.year / 10) * 10;
        if (dec !== lastDecade) { lastDecade = dec; svg.appendChild(s('text', { x, y: 12, text: `${dec}s` })); svg.appendChild(s('line', { x1: x - 1.5, x2: x - 1.5, y1: 16, y2: H - 4, stroke: 'var(--axis)' })); }
        fams.forEach((f, r) => {
          const on = p.families.includes(f.key);
          svg.appendChild(s('rect', { class: 'cell' + (on ? '' : ' off'), x: x + 1, y: topPad + r * rh + 2, width: cw - 3, height: rh - 5, rx: 2, opacity: on ? (f.selected ? 1 : 0.45) : 0.55 }));
        });
        const hit = s('rect', { class: 'col-hit', x, y: topPad, width: cw, height: fams.length * rh });
        B.hint(hit, `${p.authors} (${p.year})`, [p.title, `${p.venue}. ${p.kind}, ${p.school} school.`, 'Cites: ' + p.families.map((k) => B.lc(famBy[k].name)).join('; ')]);
        svg.appendChild(hit);
      });
      mEl.appendChild(svg);
      const mCard = B.card('Which paper supports which family', 'One column per paper in order of publication, one row per family. Selected families are in full colour. Hover a column for the paper.', mEl);
      root.appendChild(mCard);
      B.tableToggle(mCard, mEl, () => paperTable(papers));

      // ---- co-occurrence + schools
      const jk = L.jaccard.keys, jm = L.jaccard.matrix, pairs = [];
      for (let a = 0; a < jk.length; a++) for (let b = a + 1; b < jk.length; b++) if (jm[a][b] > 0) pairs.push({ a: famBy[jk[a]], b: famBy[jk[b]], v: jm[a][b] });
      pairs.sort((x, y) => y.v - x.v);
      const twins = pairs.filter((p) => p.v >= 0.999);
      root.appendChild(h('div', { class: 'grid g-2' },
        B.card('Families that are studied together', 'Jaccard overlap: of the papers that cite either family, the share that cite both.',
          B.table([
            { label: 'Pair', cell: (p) => `${p.a.name} + ${p.b.name}` },
            { label: 'Overlap', cell: (p) => B.barCell(p.v, fmt.pct(p.v), { min: 0, max: 1 }) },
          ], pairs.slice(0, 8)),
          twins.length ? h('p', { class: 'note', text: `${twins[0].a.name} and ${B.lc(twins[0].b.name)} are cited by exactly the same papers. They are two halves of the LPPLS model, so their paper counts are one body of evidence, not two.` }) : null),
        B.card('Where the papers come from', 'Papers from one school tend to cite each other\u2019s precursors, so each paper\u2019s weight is discounted by the size of its school.',
          B.table([
            { label: 'Research school', cell: ([k]) => k },
            { label: 'Papers', cell: ([, n]) => B.barCell(n, String(n), { min: 0, max: schools[0][1], cls: 'neutral' }) },
          ], schools),
          h('p', { class: 'note', text: `The critical-point school is the largest because LPPLS is this project\u2019s subject. Without the discount it would dominate the ranking by volume.` }))));

      // ---- paper list with search
      const q = h('input', { type: 'search', placeholder: 'Filter by author, title, venue or family', value: st.q || '', 'aria-label': 'Filter papers', style: { width: 'min(420px, 100%)' } });
      const listBox = h('div'), count = h('span', { class: 'muted', style: { fontSize: '13px' } });
      function paperTable(rows) {
        return B.table([
          { label: 'Year', cls: 'n', cell: (p) => String(p.year) },
          { label: 'Authors', cell: (p) => p.authors },
          { label: 'Title', cell: (p) => h('div', {}, p.title, h('div', { class: 'muted', style: { fontSize: '12.5px' }, text: p.venue })) },
          { label: 'Type', cell: (p) => h('span', { class: 'tag', text: p.kind }) },
          { label: 'Families cited', cell: (p) => h('div', { class: 'chips' }, p.families.map((k) => h('span', { class: 'tag' + (famBy[k].selected ? ' on' : ''), text: famBy[k].name }))) },
        ], rows, { scroll: true });
      }
      function drawList() {
        const needle = (st.q || '').trim().toLowerCase();
        const rows = !needle ? papers : papers.filter((p) => [p.authors, p.title, p.venue, p.kind, p.school, String(p.year), ...p.families.map((k) => famBy[k].name)].join(' ').toLowerCase().includes(needle));
        count.textContent = `${rows.length} of ${papers.length} papers`;
        B.clear(listBox).appendChild(rows.length ? paperTable(rows) : h('p', { class: 'note', text: 'No paper matches that filter.' }));
      }
      q.addEventListener('input', () => { st.q = q.value; drawList(); });
      root.appendChild(B.card('The papers', null, h('div', { class: 'chips' }, q, count), listBox));
      drawList();

      root.appendChild(h('p', { class: 'foot', text: 'The choice of papers and the coding of each one are a judgement made for this project. The citations were checked against publisher, RePEc, NBER and arXiv records in December 2026; the coding was not checked against the papers\u2019 text. Both live in data/catalogue/literature.csv so they can be checked and changed; check a paper\u2019s coding against its text before quoting it.' }));
    },
  });
})();
