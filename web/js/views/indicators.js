/* Indicators: what each of the seven measures, and how much evidence the data gives it. */
(function () {
  'use strict';
  const B = window.B, { h, s, fmt } = B;

  // two box strips on one scale: normal weeks above, pre-crash weeks below (10/25/50/75/90th percentiles)
  function strips(qNeg, qPos) {
    const lo = Math.min(qNeg[0], qPos[0]), hi = Math.max(qNeg[4], qPos[4]), W = 150, H = 26;
    const x = (v) => (hi > lo ? 3 + ((v - lo) / (hi - lo)) * (W - 6) : W / 2);
    const row = (q, y, color) => [
      s('line', { x1: x(q[0]), x2: x(q[4]), y1: y, y2: y, stroke: color, 'stroke-width': 1.5 }),
      s('rect', { x: x(q[1]), y: y - 4, width: Math.max(2, x(q[3]) - x(q[1])), height: 8, rx: 2, fill: color }),
      s('line', { x1: x(q[2]), x2: x(q[2]), y1: y - 6, y2: y + 6, stroke: 'var(--ink)', 'stroke-width': 2 }),
    ];
    const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img',
      'aria-label': `Normal weeks median ${fmt.num(qNeg[2])}, pre-crash weeks median ${fmt.num(qPos[2])}` }, row(qNeg, 7, 'var(--s1)'), row(qPos, 19, 'var(--s2)'));
    return B.hint(svg, 'Middle 80% of weeks, with the middle half and the median', [
      { name: 'Normal weeks', color: 'var(--s1)', value: `${fmt.num(qNeg[0])} to ${fmt.num(qNeg[4])}, median ${fmt.num(qNeg[2])}` },
      { name: 'Pre-crash weeks', color: 'var(--s2)', value: `${fmt.num(qPos[0])} to ${fmt.num(qPos[4])}, median ${fmt.num(qPos[2])}` }]);
  }

  B.view('indicators', {
    title: 'Indicators',
    data: ['summary', 'model'],
    render(root, S, M) {
      const weights = S.weights, alone = M.ablations.alone, without = M.ablations.without, perm = M.cv.permutation;
      const ev = Object.fromEntries(M.evidence.map((e) => [e.feature, e]));
      const coef = Object.fromEntries(M.coefficients.map((c) => [c.feature, c.coef]));
      const ranked = [...S.indicators].sort((a, b) => alone[b.key].roc_auc - alone[a.key].roc_auc);
      const zero = S.indicators.filter((i) => !(weights[i.key] > 0));

      root.appendChild(B.head('Indicators', 'Seven leading indicators of a bubble',
        `The literature study ranked ${S.project.families} families of bubble precursor. These are the seven best-supported ones that can be measured from weekly closing prices alone, the only data that exists for every market back to the 1880s. Each is computed using nothing after the week it describes.`));

      root.appendChild(h('div', { class: 'callout' },
        h('strong', { text: 'Evidence from cross-validation. ' }),
        `Tested one at a time, ${B.lc(ranked[0].name)} and ${B.lc(ranked[1].name)} separate pre-crash weeks from normal weeks best (AUC ${fmt.score(alone[ranked[0].key].roc_auc)} and ${fmt.score(alone[ranked[1].key].roc_auc)}). `,
        `LPPLS confidence, the indicator the theory puts first, reaches ${fmt.score(alone.lppls.roc_auc)} on its own. ${zero.length ? `Once the others are present, the committee in use now (the ${S.live.refit_year} refit) gives no weight to ${B.list(zero.map((i) => B.lc(i.name)))}.` : 'The committee in use now gives every indicator some weight.'} ${weights.logperiodic > 0 ? `The oscillation features taken from the same LPPLS fits carry a weight of ${fmt.score(weights.logperiodic)} in this refit, though not in every one.` : 'The oscillation features taken from the same LPPLS fits get no weight either.'}`));

      // ---- overview
      const overview = B.card('The seven at a glance',
        'AUC is the chance that a random pre-crash week scores higher than a random normal week: 0.5 is a coin toss, 1.0 is perfect. All figures come from era-blocked cross-validation.',
        B.table([
          { label: 'Indicator', cell: (i) => h('a', { href: '#indicators', onclick: (e) => { e.preventDefault(); document.getElementById('ind-' + i.key).scrollIntoView({ behavior: 'smooth', block: 'start' }); } }, h('strong', { text: i.name })) },
          { label: 'Papers citing it', cls: 'n', cell: (i) => `${i.papers} of ${S.project.papers}` },
          { label: 'AUC on its own', cell: (i) => B.barCell(alone[i.key].roc_auc, fmt.score(alone[i.key].roc_auc), { min: 0.4, max: 0.9, ref: 0.5, dot: true }) },
          { label: 'AUC of the other six without it', cell: (i) => B.barCell(without[i.key].roc_auc, fmt.score(without[i.key].roc_auc), { min: 0.4, max: 0.9, ref: 0.5, dot: true }) },
          { label: 'Weight in the committee', cell: (i) => B.barCell(weights[i.key] || 0, (weights[i.key] || 0).toFixed(2), { min: 0, max: 0.6, cls: 'accent' }) },
          { label: 'AUC lost when shuffled', cls: 'r n', cell: (i) => fmt.num(Math.max(0, perm[i.key] || 0), 3) },
        ], S.indicators),
        h('p', { class: 'note', text: `The full committee scores ${fmt.score(M.cv.overall.roc_auc)}. Dropping any single indicator changes that by ${fmt.num(Math.max(...S.indicators.map((i) => Math.abs(without[i.key].roc_auc - M.cv.overall.roc_auc))), 3)} at most, so no one indicator is essential. The tick on each bar marks 0.5.` }));
      root.appendChild(overview);

      root.appendChild(h('div', { class: 'legend' },
        h('span', {}, h('i', { class: 'box', style: { background: 'var(--s1)', opacity: 1 } }), 'Normal weeks'),
        h('span', {}, h('i', { class: 'box', style: { background: 'var(--s2)', opacity: 1 } }), 'Pre-crash weeks: the 26 weeks before a bubble peak, and the peak week'),
        h('span', { text: 'Each strip spans the 10th to 90th percentile; the box is the middle half; the dark tick is the median.' })));

      // ---- one card per indicator
      S.indicators.forEach((ind, k) => {
        const w = weights[ind.key] || 0;
        const card = B.card(`${k + 1}. ${ind.name}`, ind.short,
          h('p', { style: { fontSize: '16px', maxWidth: '70ch' } }, h('strong', { text: ind.question })),
          h('p', { class: 'note', text: ind.how }),
          h('div', { class: 'chips' },
            h('span', { class: 'tag' + (w > 0 ? ' on' : ''), text: w > 0 ? `committee weight ${w.toFixed(2)}` : 'zero weight in the committee' }),
            h('span', { class: 'tag', text: `AUC alone ${fmt.score(alone[ind.key].roc_auc)}` }),
            h('span', { class: 'tag', text: `flags ${alone[ind.key].episodes_detected} of ${M.episodes.n} bubbles alone` }),
            h('span', { class: 'tag', text: `${ind.papers} papers` })),
          B.table([
            { label: 'Feature', cell: (f) => h('span', {}, S.feature_labels[f], f === ind.headline ? h('span', { class: 'tag', style: { marginLeft: '8px' }, text: 'headline' }) : null) },
            { label: 'Theory says', cell: (f) => (S.feature_sign[f] > 0 ? 'higher means more bubble-like' : 'no fixed direction') },
            { label: 'Normal vs pre-crash weeks', cell: (f) => strips(ev[f].q_neg, ev[f].q_pos) },
            { label: 'AUC alone (95% interval)', cell: (f) => B.barCell(ev[f].auc, fmt.score(ev[f].auc), { min: 0.3, max: 0.9, ref: 0.5, dot: true, lo: ev[f].auc_lo, hi: ev[f].auc_hi }) },
            { label: 'Coefficient', cls: 'r n', cell: (f) => fmt.signed(coef[f], 2) },
          ], ind.features));
        card.id = 'ind-' + ind.key;
        root.appendChild(card);
      });

      root.appendChild(h('p', { class: 'foot', text: 'Coefficients are from each indicator\u2019s own logistic model on rank-gaussianised features, so they are comparable within a card. Where theory fixes a direction the coefficient is constrained to be non-negative, which is why some are exactly zero. An AUC below 0.5 means the feature is lower, not higher, before crashes.' }));
    },
  });
})();
