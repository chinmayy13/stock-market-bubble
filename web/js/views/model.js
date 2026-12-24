/* Model scorecard: every out-of-sample number, including the unflattering ones. */
(function () {
  'use strict';
  const B = window.B, { h, fmt } = B;
  const pc = (v, d = 0) => fmt.pct(v, d), sc = (v) => fmt.score(v), int = fmt.int;

  // 2 x 2 outcome table for one level of evaluation
  function confusion(unit, pos, neg, tp, fn, fp, tn) {
    return B.table([
      { label: '', cell: (r) => h('strong', { text: r.name }) },
      { label: 'Alarm raised', cls: 'r n', cell: (r) => `${int(r.a)} ${r.aLabel}` },
      { label: 'No alarm', cls: 'r n', cell: (r) => `${int(r.b)} ${r.bLabel}` },
      { label: 'Rate', cell: (r) => B.barCell(r.rate, pc(r.rate), { min: 0, max: 1, ref: 0.5 }) },
      { label: '', cell: (r) => h('span', { class: 'muted', text: r.rateName }) },
    ], [
      { name: `${pos} (${int(tp + fn)})`, a: tp, aLabel: 'caught', b: fn, bLabel: 'missed', rate: tp / (tp + fn), rateName: 'sensitivity' },
      { name: `${neg} (${int(fp + tn)})`, a: fp, aLabel: 'false alarms', b: tn, bLabel: 'quiet', rate: tn / (fp + tn), rateName: 'specificity' },
    ]);
  }

  B.view('model', {
    title: 'Model scorecard',
    data: ['model', 'summary'],
    render(root, M, S) {
      const cv = M.cv, o = cv.overall, cs = cv.case, ci = o.ci, wf = M.walk_forward, ho = M.holdout;
      const names = Object.fromEntries(S.series.map((x) => [x.id, x.name]));
      const indName = Object.fromEntries(S.indicators.map((i) => [i.key, i.name]));
      const bench = M.comparison.find((c) => c.key === 'benchmark'), me = M.comparison.find((c) => c.key === 'committee');
      const trees = M.comparison.filter((c) => c.key === 'boost' || c.key === 'forest');
      const bestAlone = [...S.indicators].sort((a, b) => M.ablations.alone[b.key].roc_auc - M.ablations.alone[a.key].roc_auc)[0];
      const frozenW = Object.fromEntries(M.frozen.weights.map((w) => [w.key, w.weight]));
      const fpShare = cs.fp / cs.normal_cases;

      root.appendChild(B.head('Model scorecard', 'How good is the score, honestly?',
        `The model is a committee: seven small logistic models, one per indicator, and a second layer that learns how much to trust each. It was developed on ${int(M.train_rows)} weekly snapshots of ${M.train_series} markets from ${M.train_start.slice(0, 4)} to ${fmt.monthYear(M.train_end)}, containing ${M.train_episodes} bubbles. Every figure below is out of sample: first cross-validation that holds out a whole era at a time, then a walk-forward replay, then a holdout.`));

      root.appendChild(h('div', { class: 'grid g-4' },
        B.tile(sc(o.roc_auc), 'ROC AUC', `The chance that a pre-crash week outranks a normal week. 95% interval ${sc(ci.roc_auc[0])} to ${sc(ci.roc_auc[1])}.`),
        B.tile(pc(o.balanced_accuracy), 'Balanced accuracy', `The average of sensitivity and specificity at the 0.5 alarm line. 95% interval ${pc(ci.balanced_accuracy[0])} to ${pc(ci.balanced_accuracy[1])}.`),
        B.tile(`${M.episodes.detected} of ${M.episodes.n}`, 'Bubbles flagged before the peak', `Two or more alarm weeks in the final 26. The first alarm came a median of ${Math.round(M.episodes.median_lead_weeks)} weeks before the peak, out of the 26 counted.`),
        B.tile(pc(fpShare), 'Normal half-years with a false alarm', `${int(cs.fp)} of ${int(cs.normal_cases)}. Only ${pc(cs.precision)} of flagged half-years ended in a crash.`)));

      root.appendChild(h('div', { class: 'callout' },
        h('strong', { text: 'Why there is no single accuracy figure. ' }),
        `Only ${pc(o.base_rate, 1)} of weeks are pre-crash weeks, so a model that never raised an alarm would be ${pc(1 - o.base_rate)} accurate and useless. Raw accuracy here is ${pc(o.accuracy, 1)} by week and ${pc(cs.accuracy, 1)} by half-year. Balanced accuracy, which counts both kinds of week equally, is the fairer summary, and AUC does not depend on where the alarm line sits.`));

      // ---- outcomes
      root.appendChild(h('div', { class: 'grid g-2' },
        B.card('Week by week', `Each of ${int(o.n)} weekly snapshots, scored by a model that never saw its era.`,
          confusion('weeks', 'Pre-crash weeks', 'Normal weeks', o.tp, o.fn, o.fp, o.tn),
          h('p', { class: 'note', text: `When the alarm is on, the week turns out to be pre-crash ${pc(o.precision)} of the time, against ${pc(o.base_rate, 1)} for a week picked at random.` })),
        B.card('Half-year by half-year', `The same scores grouped into ${cs.weeks}-week cases. A case is flagged when ${cs.min_alarms} or more of its weeks raise an alarm.`,
          confusion('cases', 'Bubble half-years', 'Normal half-years', cs.tp, cs.fn, cs.fp, cs.tn),
          h('p', { class: 'note', text: `False alarms come in runs: ${M.false_alarms.clusters} separate alarm spells in ${int(M.false_alarms.series_years)} market-years, about ${fmt.num(M.false_alarms.per_decade, 1)} per market per decade.` }))));

      // ---- ROC and PR
      const roc = cv.curves.roc.fpr.map((x, i) => [x, cv.curves.roc.tpr[i]]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      const pr = cv.curves.pr.recall.map((x, i) => [x, cv.curves.pr.precision[i]]).sort((a, b) => a[0] - b[0]);
      const rocEl = h('div'), prEl = h('div');
      const rocCard = B.card('ROC curve', 'Bubbles caught against false alarms as the alarm line moves. The dot is the 0.5 line used throughout.', rocEl);
      const prCard = B.card('Precision and recall', 'Of the weeks flagged, how many were pre-crash, against how many pre-crash weeks were flagged.', prEl);
      root.appendChild(h('div', { class: 'grid g-2' }, rocCard, prCard));
      B.lineChart(rocEl, {
        height: 300, label: 'ROC curve', margin: { l: 44 },
        x: { type: 'linear', domain: [0, 1], format: (v) => pc(v), title: 'false-alarm rate' }, y: { domain: [0, 1], nice: false, format: (v) => pc(v), title: 'share of pre-crash weeks caught' },
        series: [{ name: `Committee (AUC ${sc(o.roc_auc)})`, tipName: 'Caught', color: 'var(--s1)', data: roc, format: (v) => pc(v) },
          { name: 'Coin toss (AUC 0.50)', color: 'var(--ink-3)', data: [[0, 0], [1, 1]], dash: '4 4', width: 1.4, tip: false }],
        points: [{ x: 1 - o.specificity, y: o.sensitivity, color: 'var(--ink)', label: 'alarm line 0.5' }],
        tipTitle: (x) => `False-alarm rate ${pc(x)}`,
      });
      B.lineChart(prEl, {
        height: 300, label: 'Precision-recall curve', margin: { l: 44 },
        x: { type: 'linear', domain: [0, 1], format: (v) => pc(v), title: 'recall' }, y: { domain: [0, Math.min(1, Math.max(...pr.map((d) => d[1])) * 1.1)], format: (v) => pc(v), title: 'precision' },
        series: [{ name: `Committee (area ${sc(o.pr_auc)})`, tipName: 'Precision', color: 'var(--s1)', data: pr, format: (v) => pc(v) }],
        hlines: [{ y: o.base_rate }], legend: [{ name: `Base rate ${pc(o.base_rate, 1)}: what flagging at random achieves`, color: 'var(--ink-3)', kind: 'dash' }],
        points: [{ x: o.sensitivity, y: o.precision, color: 'var(--ink)', label: 'alarm line 0.5' }],
        tipTitle: (x) => `Recall ${pc(x)}`,
      });
      B.tableToggle(rocCard, rocEl, () => B.table([{ label: 'False-alarm rate', cls: 'n', cell: (d) => pc(d[0], 1) }, { label: 'Pre-crash weeks caught', cls: 'n', cell: (d) => pc(d[1], 1) }], B.thin(roc.length, 30).map((i) => roc[i]), { scroll: true }));
      B.tableToggle(prCard, prEl, () => B.table([{ label: 'Recall', cls: 'n', cell: (d) => pc(d[0], 1) }, { label: 'Precision', cls: 'n', cell: (d) => pc(d[1], 1) }], B.thin(pr.length, 30).map((i) => pr[i]), { scroll: true }));

      // ---- threshold sweep and reliability
      const sweep = cv.curves.thresholds, best = sweep.reduce((a, b) => (b.balanced_accuracy > a.balanced_accuracy ? b : a));
      const swEl = h('div'), relEl = h('div');
      const swCard = B.card('Moving the alarm line', 'A lower line catches more bubbles and raises more false alarms.', swEl,
        h('p', { class: 'note', text: `${Math.abs(best.threshold - 0.5) < 1e-9 ? `Balanced accuracy happens to peak at the 0.5 line in use (${pc(o.balanced_accuracy, 1)}).` : `Balanced accuracy peaks at a line of ${best.threshold.toFixed(2)} (${pc(best.balanced_accuracy, 1)}) against ${pc(o.balanced_accuracy, 1)} at 0.5.`} The line was fixed at 0.5 before testing and left there, because picking the peak would be tuning on the test data.` }));
      const rel = cv.reliability.filter((r) => r.n > 0), top = rel[rel.length - 1];
      const relCard = B.card('What a score has meant', 'Weeks grouped by score, against how often they turned out to be pre-crash weeks.', relEl,
        h('p', { class: 'note', text: `The score is not a probability. Training weights the rare pre-crash weeks up so the model does not ignore them, which inflates every score. Weeks scoring ${top.lo.toFixed(1)} to ${top.hi.toFixed(1)} were pre-crash ${pc(top.bubble_rate)} of the time.` }));
      root.appendChild(h('div', { class: 'grid g-2' }, swCard, relCard));
      B.lineChart(swEl, {
        height: 280, label: 'Sensitivity, specificity and balanced accuracy by alarm line', margin: { l: 44 },
        x: { type: 'linear', domain: [0.05, 0.95], format: (v) => v.toFixed(1), title: 'alarm line' }, y: { domain: [0, 1], nice: false, format: (v) => pc(v) },
        series: [
          { name: 'Sensitivity', color: 'var(--s1)', data: sweep.map((d) => [d.threshold, d.sensitivity]), format: (v) => pc(v) },
          { name: 'Specificity', color: 'var(--s2)', data: sweep.map((d) => [d.threshold, d.specificity]), format: (v) => pc(v) },
          { name: 'Balanced accuracy', color: 'var(--s3)', data: sweep.map((d) => [d.threshold, d.balanced_accuracy]), format: (v) => pc(v) },
        ],
        vlines: [{ x: 0.5, color: 'var(--ink)', label: 'line in use' }], tipTitle: (x) => `Alarm line ${(+x).toFixed(2)}`,
      });
      B.lineChart(relEl, {
        height: 280, label: 'Observed pre-crash rate by score', margin: { l: 44 },
        x: { type: 'linear', domain: [0, 1], format: (v) => v.toFixed(1), title: 'score' }, y: { domain: [0, 1], nice: false, format: (v) => pc(v) },
        series: [{ name: 'Observed share of pre-crash weeks', tipName: 'Pre-crash', color: 'var(--s1)', data: rel.map((r) => [r.mean_score, r.bubble_rate]), format: (v) => pc(v, 1) },
          { name: 'If the score were a probability', color: 'var(--ink-3)', data: [[0, 0], [1, 1]], dash: '4 4', width: 1.4, tip: false }],
        points: rel.map((r) => ({ x: r.mean_score, y: r.bubble_rate, color: 'var(--s1)', r: 4 })),
        tipTitle: (x) => `Mean score ${(+x).toFixed(2)}`,
      });
      B.tableToggle(swCard, swEl, () => B.table([
        { label: 'Alarm line', cls: 'n', cell: (d) => d.threshold.toFixed(2) }, { label: 'Sensitivity', cls: 'n', cell: (d) => pc(d.sensitivity, 1) },
        { label: 'Specificity', cls: 'n', cell: (d) => pc(d.specificity, 1) }, { label: 'Balanced accuracy', cls: 'n', cell: (d) => pc(d.balanced_accuracy, 1) },
        { label: 'Precision', cls: 'n', cell: (d) => pc(d.precision, 1) }], sweep, { scroll: true }));
      B.tableToggle(relCard, relEl, () => B.table([
        { label: 'Score', cls: 'n', cell: (r) => `${r.lo.toFixed(1)} to ${r.hi.toFixed(1)}` }, { label: 'Weeks', cls: 'r n', cell: (r) => int(r.n) },
        { label: 'Pre-crash share', cls: 'r n', cell: (r) => pc(r.bubble_rate, 1) }], rel));

      // ---- comparison
      root.appendChild(B.card('Against simpler and fancier models', 'Every row was scored on the same cross-validation folds.',
        B.table([
          { label: 'Model', cell: (c) => h('span', {}, c.key === 'committee' ? h('strong', { text: c.name }) : c.name) },
          { label: 'AUC', cell: (c) => B.barCell(c.roc_auc, sc(c.roc_auc), { min: 0.5, max: 0.9, cls: c.key === 'committee' ? 'accent' : 'neutral' }) },
          { label: 'Mean AUC by era', cls: 'r n', cell: (c) => sc(c.era_auc) },
          { label: 'Worst era', cls: 'r n', cell: (c) => sc(c.era_auc_min) },
          { label: 'Balanced accuracy', cls: 'r n', cell: (c) => pc(c.balanced_accuracy, 1) },
          { label: 'Bubbles flagged', cls: 'r n', cell: (c) => `${c.episodes_detected} of ${c.episodes}` },
          { label: 'Half-year balanced accuracy', cls: 'r n', cell: (c) => pc(c.case.balanced_accuracy, 1) },
        ], M.comparison, { selected: (c) => c.key === 'committee' }),
        h('p', { class: 'note', text: `The plain finding: a single feature, the one-year run-up, scores an AUC of ${sc(bench.roc_auc)} against the committee\u2019s ${sc(me.roc_auc)}, and flags ${bench.episodes_detected} bubbles to its ${me.episodes_detected}. The committee has the best pooled AUC of the multi-feature models and is the easiest to read, but it does not clearly beat the benchmark. Its worst era scores ${sc(me.era_auc_min)}; the tree models\u2019 worst are ${trees.map((c) => sc(c.era_auc_min)).join(' and ')}. ${bestAlone.name} alone, one of its seven members, scores ${sc(M.ablations.alone[bestAlone.key].roc_auc)}.` }),
        h('p', { class: 'note', text: 'How the model was chosen: these seven forms were compared on this same cross-validation before the committee was picked, so its figures are slightly flattered by that choice. The walk-forward and holdout results further down played no part in choosing it.' })));

      // ---- weights
      const folds = cv.fold_weights, wEl = h('div');
      const range = (k) => { const v = folds.map((f) => f.weights[k] || 0); return [Math.min(...v), Math.max(...v)]; };
      const wmax = Math.max(0.6, ...S.indicators.map((i) => range(i.key)[1]));
      const live = S.indicators.filter((i) => (S.weights[i.key] || 0) > 0), dead = S.indicators.filter((i) => !((S.weights[i.key] || 0) > 0));
      const colors = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)'];
      const hist = wf.weight_history;
      const has = (w) => (w || 0) >= 0.005;                    // a weight that shows as 0.00 counts as none
      const and = (xs) => B.list(xs).replace(' or ', ' and ');
      // every fit of the second layer we have: the cross-validation folds and the stacked walk-forward refits
      const stackedFits = wf.weight_history.filter((d) => d.stacked), allFits = [...folds, ...stackedFits];
      const fitCount = (k) => allFits.filter((f) => has(f.weights[k])).length;
      const always = S.indicators.filter((i) => fitCount(i.key) === allFits.length);
      const never = S.indicators.filter((i) => fitCount(i.key) === 0);
      const sometimes = S.indicators.filter((i) => fitCount(i.key) > 0 && fitCount(i.key) < allFits.length).sort((a, b) => fitCount(b.key) - fitCount(a.key));
      const wCard = B.card('How the committee weighs its members', 'A weight of zero means the second layer found the indicator added nothing once the others were known. Weights cannot go negative.',
        h('div', { class: 'grid g-2' },
          B.table([
            { label: 'Indicator', cell: (i) => i.name },
            { label: `In use now (${M.live.refit_year} refit)`, cell: (i) => B.barCell(S.weights[i.key] || 0, (S.weights[i.key] || 0).toFixed(2), { min: 0, max: wmax, cls: 'accent', lo: range(i.key)[0], hi: range(i.key)[1] }) },
            { label: `Frozen ${M.knowable_on.slice(0, 4)} model`, cls: 'r n', cell: (i) => (frozenW[i.key] || 0).toFixed(2) },
            { label: `Range over ${folds.length} folds`, cls: 'r n', cell: (i) => `${range(i.key)[0].toFixed(2)} to ${range(i.key)[1].toFixed(2)}` },
          ], S.indicators),
          h('div', {}, h('div', { class: 'eyebrow', style: { marginBottom: '6px' }, text: 'Weights at each walk-forward refit' }), wEl)),
        h('p', { class: 'note', text: `The whisker on each bar is the range across cross-validation folds. Counting those ${folds.length} folds and the ${stackedFits.length} walk-forward refits that had a fitted second layer, ${always.length ? `${and(always.map((i) => B.lc(i.name)))} ${always.length === 1 ? 'is the only member with' : 'have'} weight in all ${allFits.length} fits` : `no member has weight in all ${allFits.length} fits`}. ${sometimes.length ? `The rest come and go with the training window: ${and(sometimes.map((i) => `${B.lc(i.name)} in ${fitCount(i.key)}`))}. A weight that comes and goes should be read as unproven, not as zero and not as established.` : ''}${never.length ? ` ${and(never.map((i) => i.name))} never earned any.` : ''} Before there were enough finished bubbles to fit the second layer, every member had an equal vote of ${fmt.num(1 / S.indicators.length, 2)}.` }));
      root.appendChild(wCard);
      B.lineChart(wEl, {
        height: 250, label: 'Committee weights at each walk-forward refit', margin: { l: 40 },
        x: { type: 'linear', domain: [hist[0].year, hist[hist.length - 1].year], format: (v) => String(Math.round(v)) }, y: { domain: [0, wmax], format: (v) => v.toFixed(1) },
        series: [
          ...live.slice(0, 4).map((i, k) => ({ name: i.name, color: colors[k], data: hist.map((d) => [d.year, d.weights[i.key] || 0]), format: (v) => v.toFixed(2) })),
          ...dead.map((i, k) => ({ name: k === 0 ? `No weight in the model in use now: ${dead.map((d) => B.lc(d.name)).join(', ')}` : null, legend: k === 0, tipName: i.name, color: 'var(--ink-3)', width: 1.2, data: hist.map((d) => [d.year, d.weights[i.key] || 0]), format: (v) => v.toFixed(2) })),
        ],
        tipTitle: (x) => `Refit of ${Math.round(x)}`,
      });

      // ---- eras and regions
      const regions = Object.entries(cv.by_region);
      root.appendChild(h('div', { class: 'grid g-side' },
        B.card('Era by era', `Each era was scored by a model trained on the other ${cv.per_era.length - 1}, with a ${S.label_rule.embargo_weeks}-week gap on either side so no bubble straddles the split.`,
          B.table([
            { label: 'Era held out', cls: 'n', cell: (e) => e.era.replace('-', ' to ') },
            { label: 'Weeks', cls: 'r n', cell: (e) => int(e.n) },
            { label: 'AUC', cell: (e) => B.barCell(e.roc_auc, sc(e.roc_auc), { min: 0.5, max: 1 }) },
            { label: 'Balanced accuracy', cls: 'r n', cell: (e) => pc(e.balanced_accuracy) },
            { label: 'Bubbles flagged', cls: 'r n', cell: (e) => `${e.episodes_detected} of ${e.episodes}` },
            { label: 'Normal half-years left alone', cls: 'r n', cell: (e) => pc(e.case_specificity) },
          ], cv.per_era)),
        B.card('India and the rest', 'The same out-of-sample scores, split by market.',
          B.table([
            { label: 'Markets', cell: ([k]) => h('strong', { text: k }) },
            { label: 'AUC', cls: 'r n', cell: ([, v]) => sc(v.roc_auc) },
            { label: 'Balanced accuracy', cls: 'r n', cell: ([, v]) => pc(v.balanced_accuracy) },
            { label: 'Bubbles flagged', cls: 'r n', cell: ([, v]) => `${v.case.tp} of ${v.case.bubble_cases}` },
          ], regions),
          h('p', { class: 'note', text: 'India here means the twelve NSE indices. Their bubbles overlap heavily in time (eight sector indices peaked in January 2008), so they are fewer independent events than the count suggests.' }))));

      // ---- weak spots
      const hm = cv.hard_mode, lift = cv.lppls_lift;
      root.appendChild(h('div', { class: 'grid g-2' },
        B.card('The hard part: which rallies end badly', 'Most normal weeks are easy to rule out because nothing has rallied. This looks only at weeks where the market was already up strongly.',
          h('div', { class: 'grid g-2' },
            B.tile(sc(hm.roc_auc), 'Committee AUC', `On the ${pc(hm.share_of_weeks)} of weeks with a two-year run-up above ${hm.threshold_sigma}\u03c3.`),
            B.tile(sc(hm.benchmark_auc), 'Benchmark AUC', 'The one-year run-up alone, on the same weeks.')),
          h('p', { class: 'note', text: `Among strong rallies ${pc(hm.base_rate)} of weeks are pre-crash, and the model is only modestly better than chance at telling which. Most of its headline AUC comes from the easier job of separating rallies from non-rallies.` })),
        B.card('What LPPLS adds to an alarm', 'How often a week was pre-crash, by which signal was on.',
          B.table([
            { label: 'Weeks where', cell: (r) => r.name },
            { label: 'Share of all weeks', cls: 'r n', cell: (r) => pc(r.share, 1) },
            { label: 'Turned out pre-crash', cell: (r) => B.barCell(r.precision, pc(r.precision, 1), { min: 0, max: 0.3, ref: lift.base_rate }) },
          ], [
            { name: 'any week (the base rate)', share: 1, precision: lift.base_rate },
            { name: 'the alarm is on', share: lift.alarm.share, precision: lift.alarm.precision },
            { name: 'the alarm is on, no LPPLS signature', share: lift.alarm_only.share, precision: lift.alarm_only.precision },
            { name: 'the alarm is on and LPPLS qualifies', share: lift.both.share, precision: lift.both.precision },
            { name: 'LPPLS qualifies, alarm or not', share: lift.lppls.share, precision: lift.lppls.precision },
          ]),
          h('p', { class: 'note', text: `A qualified LPPLS fit on top of an alarm lifts the hit rate from ${pc(lift.alarm_only.precision, 1)} to ${pc(lift.both.precision, 1)}. That gain is small, it applies to ${pc(lift.both.share, 1)} of weeks, and with this few bubbles it has not been shown to be more than chance. The tick marks the base rate.` }))));

      // ---- walk-forward and holdout
      const wo = wf.overall, wi = wf.india, hmx = ho.metrics, hc = ho.case;
      root.appendChild(B.card('Walk-forward: scored the way it would have been used',
        `From ${fmt.monthYear(wf.start)} the model was refitted ${wf.refits} times. Each refit used only bubbles whose 18-month crash window had already closed, then scored the weeks that followed. These are the scores the Monitor and the Risk lab show.`,
        h('div', { class: 'grid g-4' },
          B.tile(sc(wo.roc_auc), 'ROC AUC', `India only: ${sc(wi.roc_auc)}.`),
          B.tile(pc(wo.balanced_accuracy), 'Balanced accuracy', `India only: ${pc(wi.balanced_accuracy)}.`),
          B.tile(`${wo.case.tp} of ${wo.case.bubble_cases}`, 'Bubbles flagged', `India only: ${wi.case.tp} of ${wi.case.bubble_cases}.`),
          B.tile(pc(wo.case.fp / wo.case.normal_cases), 'Normal half-years with a false alarm', `${int(wo.case.fp)} of ${int(wo.case.normal_cases)}.`))));

      root.appendChild(B.card(`Holdout: ${fmt.monthYear(ho.first)} to ${fmt.monthYear(ho.end)}`,
        `A copy of the model was frozen with only what could be known on ${fmt.date(M.knowable_on)}: prices to that date, and outcomes only for weeks up to ${fmt.monthYear(M.train_end)}, the last whose labels were settled by then. Nothing later went into building, choosing or tuning it. It is tested on every later week whose outcome is settled today.`,
        h('div', { class: 'grid g-4' },
          B.tile(sc(hmx.roc_auc), 'ROC AUC', `${int(hmx.n)} weekly snapshots, ${int(hmx.positives)} of them pre-crash.`),
          B.tile(pc(hmx.balanced_accuracy), 'Balanced accuracy', `Sensitivity ${pc(hmx.sensitivity)}, specificity ${pc(hmx.specificity)}.`),
          B.tile(`${hc.tp} of ${hc.bubble_cases}`, 'Bubbles flagged', ho.episodes.map((e) => `${names[e.series] || e.series}, ${fmt.monthYear(e.peak_date)}`).join('; ') + '.'),
          B.tile(pc(hc.fp / hc.normal_cases), 'Normal half-years with a false alarm', `${int(hc.fp)} of ${int(hc.normal_cases)}. The alarm was on far more often than in the past.`)),
        h('p', { class: 'note', text: `${hc.bubble_cases} bubbles are too few to conclude much. The honest reading is that ranking held up (AUC ${sc(hmx.roc_auc)}) while the 0.5 line raised alarms in ${int(hc.fp)} of ${int(hc.normal_cases)} normal half-years of the post-2021 bull market. The frozen model put its weight on ${B.list(M.frozen.weights.filter((w) => w.weight >= 0.005).map((w) => B.lc(indName[w.key]))).replace(' or ', ' and ')}.` })));

      // ---- episodes
      const eps = [...M.episodes.table].sort((a, b) => a.peak_date.localeCompare(b.peak_date));
      const missed = eps.filter((e) => !e.detected);
      root.appendChild(B.card(`All ${eps.length} bubbles in cross-validation`,
        missed.length ? `Missed: ${missed.map((e) => `${names[e.series] || e.series} (${fmt.monthYear(e.peak_date)})`).join(', ')}.` : 'None was missed.',
        B.table([
          { label: 'Peak', cls: 'n', cell: (e) => fmt.monthYear(e.peak_date) },
          { label: 'Market', cell: (e) => names[e.series] || e.series },
          { label: 'Alarm weeks in the final 26', cls: 'r n', cell: (e) => `${e.alarms} of ${e.snapshots}` },
          { label: 'Highest score', cell: (e) => B.barCell(e.max_score, sc(e.max_score), { min: 0, max: 1, ref: 0.5, color: B.stateOf(e.max_score).color }) },
          { label: 'Score at the peak', cls: 'r n', cell: (e) => sc(e.score_at_peak) },
          { label: 'Flagged', cell: (e) => B.yesno(e.detected) },
          { label: 'First alarm', cls: 'r n', cell: (e) => (e.lead_weeks == null ? '' : `${Math.round(e.lead_weeks)} wk before`) },
        ], eps, { scroll: true }),
        h('p', { class: 'note', text: 'Snapshots are taken every second week, so 26 weeks hold 13 or 14 of them. Scores here come from the model that had the bubble\u2019s whole era held out.' })));

      root.appendChild(h('p', { class: 'foot' }, 'What counts as a bubble is fixed by a rule, not by eye: a rise of at least ',
        `${S.label_rule.runup_sigmas} volatility units within ${S.label_rule.runup_weeks / 52} years, followed by a fall of at least ${S.label_rule.crash_sigmas} within ${S.label_rule.crash_weeks} weeks. Pre-crash weeks are the peak week and the ${S.label_rule.positive_weeks} before it. Weeks just outside that zone are left out of scoring as ambiguous. Confidence intervals resample whole blocks of one market in one era, because neighbouring weeks are not independent.`));
    },
  });
})();
