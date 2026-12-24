/* Risk lab: turn the score into a position size and see what that would have done. */
(function () {
  'use strict';
  const B = window.B, { h, fmt } = B;
  const STRATS = [
    { key: 'overlay', name: 'Bubble-score overlay', color: 'var(--s1)' },
    { key: 'hold', name: 'Buy and hold', color: 'var(--s2)' },
    { key: 'trend', name: '40-week trend rule', color: 'var(--s3)' },
    { key: 'static', name: 'Fixed mix at the overlay\u2019s average exposure', color: 'var(--s4)' },
  ];

  // exposure decided at each week's close from the highest score of the last `memory` weeks
  function exposurePath(score, p) {
    const n = score.length, s = new Array(n), e = new Array(n);
    let last = 0;
    for (let i = 0; i < n; i++) { if (score[i] != null) last = score[i]; s[i] = last; }
    for (let i = 0; i < n; i++) {
      let mx = 0;
      for (let k = Math.max(0, i - p.memory + 1); k <= i; k++) if (s[k] > mx) mx = s[k];
      e[i] = mx >= p.red ? p.eRed : mx >= p.amber ? p.eAmber : 1;
    }
    return e;
  }
  // exposure set at close t earns the return of week t + 1; the rest sits in cash
  function run(ret, e, costBps, rf) {
    const n = ret.length, r = new Array(n), held = new Array(n);
    for (let t = 0; t < n; t++) {
      held[t] = t === 0 ? 1 : e[t - 1];
      const before = t <= 1 ? 1 : e[t - 2];
      r[t] = held[t] * (ret[t] || 0) + (1 - held[t]) * rf - (Math.abs(held[t] - before) * costBps) / 1e4;
    }
    return { r, held };
  }
  function stats(r, held, rf) {
    const n = r.length, years = n / 52, wealth = new Array(n), dd = new Array(n);
    let w = 1, peak = 1, mean = 0, mdd = 0;
    for (let t = 0; t < n; t++) { w *= 1 + r[t]; wealth[t] = w; if (w > peak) peak = w; dd[t] = w / peak - 1; if (dd[t] < mdd) mdd = dd[t]; mean += r[t]; }
    mean /= n;
    let v = 0;
    for (let t = 0; t < n; t++) v += (r[t] - mean) ** 2;
    const vol = Math.sqrt(v / (n - 1)) * Math.sqrt(52);
    let roll = 0, worst = Infinity;
    for (let t = 0; t < n; t++) { roll += Math.log1p(r[t]); if (t >= 52) roll -= Math.log1p(r[t - 52]); if (t >= 51 && roll < worst) worst = roll; }
    let switches = 0, avg = 0;
    for (let t = 0; t < n; t++) { avg += held[t]; if (t > 0 && Math.abs(held[t] - held[t - 1]) > 1e-9) switches++; }
    return { cagr: Math.pow(w, 1 / years) - 1, vol, sharpe: vol > 0 ? ((mean - rf) * 52) / vol : 0, max_drawdown: mdd,
      worst_year: Math.expm1(worst), final_wealth: w, avg_exposure: avg / n, switches, years, wealth, dd };
  }
  B.riskEngine = { exposurePath, run, stats };

  B.view('risk', {
    title: 'Risk lab',
    data: ['risk', 'summary'],
    render(root, R, S) {
      const st = B.state.risk, rf = Math.pow(1 + R.risk_free, 1 / 52) - 1, ids = Object.keys(R.series);
      if (!R.series[st.series]) st.series = R.default;
      if (!(st.scenario >= 0 && st.scenario < R.scenarios.length)) st.scenario = 0;
      const policy = () => ({ amber: st.amber, red: Math.max(st.red, st.amber), eAmber: st.eAmber, eRed: Math.min(st.eRed, st.eAmber), memory: st.memory });
      let calc = null;
      // run the four strategies for the chosen index and policy
      function compute() {
        const d = R.series[st.series], e = exposurePath(d.score, policy());
        const mean = e.reduce((a, b) => a + b, 0) / e.length;
        const runs = { overlay: run(d.ret, e, st.cost, rf), hold: run(d.ret, e.map(() => 1), st.cost, rf),
          trend: run(d.ret, d.above_sma40.map((x) => (x ? 1 : 0)), st.cost, rf), static: run(d.ret, e.map(() => mean), st.cost, rf) };
        calc = { dates: d.dates.map(B.utc), held: runs.overlay.held };
        for (const s of STRATS) calc[s.key] = stats(runs[s.key].r, runs[s.key].held, rf);
        return d;
      }
      compute();

      root.appendChild(B.head('Risk lab', 'From a score to a position size',
        'A warning is only useful if it changes what you hold. This overlay cuts equity exposure when the score crosses an amber or a red line, and restores it once the score has stayed below for a set time. Every result uses walk-forward scores, so each decision uses only what was known that week.'));

      // ---- controls
      const outs = {};
      const slider = (label, key, min, max, step, show) => {
        const out = h('output', { text: show(st[key]) }), input = h('input', { type: 'range', min, max, step, value: st[key], 'aria-label': label });
        outs[key] = { out, input, show };
        input.addEventListener('input', () => { st[key] = +input.value; out.textContent = show(st[key]); recompute(); });
        return h('label', { class: 'field' }, h('span', { class: 'field-row' }, label, out), input);
      };
      const sel = h('select', { 'aria-label': 'Index' }, ids.map((id) => h('option', { value: id, selected: id === st.series, text: R.series[id].name })));
      sel.addEventListener('change', () => { st.series = sel.value; recompute(); });
      const reset = h('button', { class: 'btn small', type: 'button', text: 'Reset to defaults' });
      reset.addEventListener('click', () => {
        Object.assign(st, { amber: R.policy.amber, red: R.policy.red, eAmber: R.policy.exposure_amber, eRed: R.policy.exposure_red, memory: R.policy.memory_weeks, cost: R.policy.cost_bps });
        for (const [k, o] of Object.entries(outs)) { o.input.value = st[k]; o.out.textContent = o.show(st[k]); }
        recompute();
      });
      const pct = (v) => fmt.pct(v), two = (v) => (+v).toFixed(2);
      const ctrl = B.card('The policy', 'Move a slider and every figure below is recomputed in your browser.',
        h('div', { class: 'controls' },
          h('label', { class: 'field' }, h('span', { text: 'Index' }), sel),
          slider('Amber line (score)', 'amber', 0.3, 0.7, 0.05, two),
          slider('Red line (score)', 'red', 0.5, 0.9, 0.05, two),
          slider('Equity held on amber', 'eAmber', 0, 1, 0.05, pct),
          slider('Equity held on red', 'eRed', 0, 1, 0.05, pct),
          slider('Alarm memory', 'memory', 4, 52, 1, (v) => `${v} weeks`),
          slider('Cost, of amount traded', 'cost', 0, 50, 5, (v) => `${v} bp`)));
      ctrl.tools.appendChild(reset);
      root.appendChild(ctrl);

      const verdict = h('div', { class: 'callout' });
      root.appendChild(verdict);

      // ---- charts
      const wEl = h('div'), dEl = h('div'), eEl = h('div'), statBox = h('div');
      const wCard = B.card('Growth of \u20b91', 'Log scale. Cash earns an assumed ' + fmt.pct(R.risk_free, 1) + ' a year. ' + R.note, wEl);
      const dCard = B.card('Drawdown from the previous high', 'How far below its own peak each strategy stood.', dEl);
      const eCard = B.card('Equity exposure chosen by the overlay', 'The share of the portfolio in equities each week.', eEl);
      root.append(wCard, h('div', { class: 'grid g-2' }, dCard, eCard), B.card('Side by side', 'Same period, same costs, same cash rate.', statBox));
      const dts = () => calc.dates;
      B.lineChart(wEl, () => ({
        height: 340, label: 'Growth of one rupee under each strategy',
        x: { type: 'time', domain: [dts()[0], dts()[dts().length - 1]] },
        y: { log: true, domain: [Math.min(0.8, ...STRATS.map((s) => Math.min(...calc[s.key].wealth))), Math.max(...STRATS.map((s) => calc[s.key].final_wealth)) * 1.25], format: (v) => '\u20b9' + fmt.price(v) },
        series: STRATS.map((s) => ({ name: s.name, color: s.color, data: calc[s.key].wealth.map((v, i) => [dts()[i], v]), width: s.key === 'overlay' ? 2.2 : 1.6, format: (v) => '\u20b9' + fmt.num(v, 2) })),
        tipTitle: (x) => 'Week ending ' + fmt.date(B.iso(x)),
      }));
      B.lineChart(dEl, () => ({
        height: 240, label: 'Drawdown of the overlay and of buy and hold',
        x: { type: 'time', domain: [dts()[0], dts()[dts().length - 1]] }, y: { domain: [Math.min(calc.hold.max_drawdown, calc.overlay.max_drawdown) * 1.05, 0], nice: false, format: (v) => fmt.pct(v) },
        series: ['overlay', 'hold'].map((k) => { const s = STRATS.find((x) => x.key === k); return { name: s.name, color: s.color, data: calc[k].dd.map((v, i) => [dts()[i], v]), width: 1.6, format: (v) => fmt.pct(v, 1) }; }),
        tipTitle: (x) => 'Week ending ' + fmt.date(B.iso(x)),
      }));
      B.lineChart(eEl, () => ({
        height: 240, label: 'Equity exposure chosen by the overlay',
        x: { type: 'time', domain: [dts()[0], dts()[dts().length - 1]] }, y: { domain: [0, 1], nice: false, tickValues: [0, 0.25, 0.5, 0.75, 1], format: (v) => fmt.pct(v) },
        series: [{ name: 'Equity exposure', color: 'var(--s1)', data: calc.held.map((v, i) => [dts()[i], v]), area: true, width: 1.4, format: (v) => fmt.pct(v) }],
        tipTitle: (x) => 'Week ending ' + fmt.date(B.iso(x)),
      }));
      B.tableToggle(wCard, wEl, () => B.table([{ label: 'Week ending', cell: (i) => fmt.date(B.iso(dts()[i])) },
        ...STRATS.map((s) => ({ label: s.name, cls: 'r n', cell: (i) => '\u20b9' + fmt.num(calc[s.key].wealth[i], 2) }))], B.thin(dts().length, 60), { scroll: true }));

      // ---- how robust is that
      const across = ids.map((id) => ({ id, name: R.series[id].name, o: R.series[id].stats.overlay, hd: R.series[id].stats.hold }));
      const winS = across.filter((a) => a.o.sharpe > a.hd.sharpe).length, winD = across.filter((a) => a.o.max_drawdown > a.hd.max_drawdown).length, winC = across.filter((a) => a.o.cagr > a.hd.cagr).length;
      const sens = R.sensitivity, sS = sens.filter((x) => x.beats_hold_sharpe).length, sD = sens.filter((x) => x.beats_hold_drawdown).length;
      root.appendChild(B.card('Does it hold up beyond one index and one setting?', 'The default policy on every Indian index in the project, against buy and hold.',
        B.table([
          { label: 'Index', cell: (a) => a.name },
          { label: 'Return a year: overlay', cls: 'r n', cell: (a) => fmt.pct(a.o.cagr, 1) },
          { label: 'Return: hold', cls: 'r n', cell: (a) => fmt.pct(a.hd.cagr, 1) },
          { label: 'Sharpe: overlay', cls: 'r n', cell: (a) => fmt.num(a.o.sharpe) },
          { label: 'Sharpe: hold', cls: 'r n', cell: (a) => fmt.num(a.hd.sharpe) },
          { label: 'Worst drawdown: overlay', cls: 'r n', cell: (a) => fmt.pct(a.o.max_drawdown) },
          { label: 'Drawdown: hold', cls: 'r n', cell: (a) => fmt.pct(a.hd.max_drawdown) },
          { label: 'Better risk-adjusted?', cell: (a) => B.yesno(a.o.sharpe > a.hd.sharpe) },
        ], across, { scroll: true }),
        h('p', { class: 'note', text: `At the default settings the overlay had a smaller worst drawdown on ${winD} of ${across.length} indices, a higher Sharpe ratio on ${winS} and a higher return on ${winC}. Across ${sens.length} combinations of amber line, red line and memory on the Nifty 50, ${sD} had a smaller drawdown than buy and hold and ${sS} a higher Sharpe ratio. The overlay is protection that usually costs some return. It is not a way to earn more.` })));

      // ---- what followed each band
      const bandBox = h('div'), bandChips = h('div', { class: 'chips' });
      let bandKey = 'india';
      const drawBands = () => {
        B.clear(bandChips).append(...[['india', 'Indian indices'], ['all', 'All markets']].map(([k, label]) => {
          const b = h('button', { class: 'chip', type: 'button', 'aria-pressed': String(bandKey === k), text: label });
          b.addEventListener('click', () => { bandKey = k; drawBands(); });
          return b;
        }));
        const rows = R.bands[bandKey].filter((b) => b.median_fwd52 != null);
        B.clear(bandBox).appendChild(B.table([
          { label: 'Score that week', cell: (b) => h('span', { class: 'chips' }, B.pill((b.lo + b.hi) / 2), h('span', { class: 'muted num', text: `${b.lo.toFixed(2)} to ${b.hi.toFixed(2)}` })) },
          { label: 'Weeks', cls: 'r n', cell: (b) => fmt.int(b.n) },
          { label: 'Median return, next 26 weeks', cls: 'r n', cell: (b) => fmt.spct(b.median_fwd26, 1) },
          { label: 'Median return, next year', cls: 'r n', cell: (b) => fmt.spct(b.median_fwd52, 1) },
          { label: 'One-in-ten bad year', cls: 'r n', cell: (b) => fmt.spct(b.p10_fwd52) },
          { label: 'Chance of a 20% fall within a year', cell: (b) => B.barCell(b.prob_dd20, fmt.pct(b.prob_dd20), { min: 0, max: 1, cls: 'neutral' }) },
          { label: 'Chance the year ends lower', cls: 'r n', cell: (b) => fmt.pct(b.prob_loss52) },
        ], rows));
      };
      const bi = R.bands.india, calm = bi[0], crit = bi[bi.length - 1];
      root.appendChild(B.card('What followed each score', 'Every scored week, grouped by its score, and what the index did next.', bandChips, bandBox,
        h('p', { class: 'note', text: `On Indian indices the median return over the next year was ${fmt.spct(calm.median_fwd52)} after a Calm week and ${fmt.spct(crit.median_fwd52)} after a Critical one. That is the clearest effect. The chance of a 20% fall does not rise steadily with the score: it was ${fmt.pct(calm.prob_dd20)} after Calm weeks and ${fmt.pct(crit.prob_dd20)} after Critical weeks, because many Calm weeks sit in the middle of a crash that has already begun. A low score does not mean safe.` })));
      drawBands();

      // ---- VaR
      const v = R.var, rv = R.regime_var, varBox = h('div');
      const rvRows = [['An alarm was live', rv.alarm_live], ['No alarm', rv.no_alarm]].filter((x) => x[1]);
      const sameVar = rv.alarm_live && rv.no_alarm && Math.abs(rv.alarm_live.var95 - rv.no_alarm.var95) < 0.004;
      root.appendChild(h('div', { class: 'grid g-2' },
        B.card('Value at risk on the Nifty 50', `Daily closes, ${fmt.monthYear(v.start)} to ${fmt.monthYear(v.end)}. Historical simulation: the loss exceeded on the worst 5% or 1% of days.`,
          B.table([
            { label: 'One-day loss', cell: (r) => r[0] },
            { label: 'Whole history', cls: 'r n', cell: (r) => fmt.pct(v.full[r[1]], 2) },
            { label: 'Last three years', cls: 'r n', cell: (r) => fmt.pct(v.last3y[r[1]], 2) },
          ], [['95% value at risk', 'var95'], ['99% value at risk', 'var99'], ['Average loss beyond the 95% line', 'es95'], ['Average loss beyond the 99% line', 'es99'], ['Volatility a year', 'vol_annual']]),
          varBox),
        B.card('Is risk higher while an alarm is live?', 'Weekly Nifty 50 returns, split by whether the score had crossed 0.5 in the previous 26 weeks.',
          B.table([
            { label: 'Weeks when', cell: (r) => r[0] },
            { label: 'Weeks', cls: 'r n', cell: (r) => fmt.int(r[1].weeks) },
            { label: '95% weekly VaR', cls: 'r n', cell: (r) => fmt.pct(r[1].var95, 1) },
            { label: 'Average loss beyond it', cls: 'r n', cell: (r) => fmt.pct(r[1].es95, 1) },
            { label: 'Average weekly return', cls: 'r n', cell: (r) => fmt.spct(r[1].mean_week, 2) },
          ], rvRows),
          h('p', { class: 'note', text: sameVar
            ? 'Week-to-week tail risk was about the same in both states. What differed was the average return, which was lower while an alarm was live. The score says more about the drift ahead than about next week\u2019s worst case.'
            : 'Tail risk differed between the two states; compare the rows above.' }))));

      // ---- stress test
      const money = h('input', { type: 'number', min: 10000, step: 10000, value: st.portfolio, 'aria-label': 'Portfolio value in rupees', style: { width: '160px' } });
      const scen = h('select', { 'aria-label': 'Crash to replay' }, R.scenarios.map((x, i) => h('option', { value: i, selected: i === st.scenario, text: x.name })));
      const sEl = h('div'), sBox = h('div'), sNote = h('p', { class: 'note' });
      const eqOut = h('output', { text: st.equity + '%' }), eq = h('input', { type: 'range', min: 0, max: 100, step: 5, value: st.equity, 'aria-label': 'Share in equities' });
      const sCard = B.card('Stress test: replay a crash on your portfolio', 'Each scenario is the real weekly path of the index for 18 months from its peak.',
        h('div', { class: 'controls' },
          h('label', { class: 'field' }, h('span', { text: 'Portfolio value (\u20b9)' }), money),
          h('label', { class: 'field' }, h('span', { class: 'field-row' }, 'Share in equities', eqOut), eq),
          h('label', { class: 'field' }, h('span', { text: 'Crash to replay' }), scen)),
        sEl, sNote, sBox);
      root.appendChild(sCard);
      money.addEventListener('input', () => { const x = +money.value; if (x > 0) { st.portfolio = x; drawStress(); } });
      eq.addEventListener('input', () => { st.equity = +eq.value; eqOut.textContent = st.equity + '%'; drawStress(); });
      scen.addEventListener('change', () => { st.scenario = +scen.value; drawStress(); });

      const stressPaths = (x) => {
        const E = st.portfolio * (st.equity / 100), p = policy(), cut = E * p.eRed;
        return { held: x.path.map((f, t) => E * f + (st.portfolio - E) * Math.pow(1 + rf, t)), cut: x.path.map((f, t) => cut * f + (st.portfolio - cut) * Math.pow(1 + rf, t)) };
      };
      // what the overlay actually held in the peak week, when the backtest covers it
      const actual = (x) => {
        const d = R.series[x.series];
        if (!d) return null;
        const i = d.dates.indexOf(x.peak);
        if (i < 0 || d.score[i] == null) return null;
        return exposurePath(d.score, policy())[i];
      };
      B.lineChart(sEl, () => {
        const x = R.scenarios[st.scenario], sp = stressPaths(x), wk = x.path.map((_, t) => t);
        const lo = Math.min(...sp.held, ...sp.cut), hi = Math.max(...sp.held, ...sp.cut);
        return {
          height: 280, label: `Portfolio value through ${x.name}`, margin: { l: 64 },
          x: { type: 'linear', domain: [0, x.path.length - 1], format: (t) => `${Math.round(t)}`, title: 'weeks after the peak' },
          y: { domain: [lo - (hi - lo) * 0.05, hi + (hi - lo) * 0.05], format: fmt.rupeesShort },
          series: [{ name: 'Held throughout', color: 'var(--s2)', data: wk.map((t) => [t, sp.held[t]]), format: fmt.rupees },
            { name: `Equities cut to ${fmt.pct(policy().eRed)} of that at the peak (a red alarm)`, tipName: 'Cut at the peak', color: 'var(--s1)', data: wk.map((t) => [t, sp.cut[t]]), format: fmt.rupees }],
          tipTitle: (t) => `${Math.round(t)} weeks after the peak`,
        };
      });
      function drawStress() {
        const x = R.scenarios[st.scenario], sp = stressPaths(x), a = actual(x), p = policy();
        const low = Math.min(...sp.held), lowCut = Math.min(...sp.cut);
        sNote.textContent = `${x.name}: the index fell ${fmt.pct(-x.trough)} in ${x.weeks_to_trough} weeks. Held throughout, the portfolio bottoms at ${fmt.rupees(low)}, a loss of ${fmt.rupees(st.portfolio - low)}. Cut at the peak, it bottoms at ${fmt.rupees(lowCut)}. `
          + (a == null ? 'The model had no score for this index that week, so this shows what a red alarm would have saved, not what the model did.'
            : a >= 0.999 ? 'In the backtest no alarm was live that week: the overlay was fully invested and would have taken the whole fall.'
              : `In the backtest the overlay was holding ${fmt.pct(a)} in equities that week${a > p.eRed + 1e-9 ? ', an amber alarm, so it saved less than the line shown' : ', a red alarm'}.`);
        B.clear(sBox).appendChild(B.table([
          { label: 'Crash', cell: (r) => r.name },
          { label: 'Peak', cls: 'n', cell: (r) => fmt.monthYear(r.peak) },
          { label: 'Fall to the low', cls: 'r n', cell: (r) => fmt.pct(r.trough) },
          { label: 'Weeks to the low', cls: 'r n', cell: (r) => String(r.weeks_to_trough) },
          { label: 'Your loss at the low', cls: 'r n', cell: (r) => fmt.rupees(st.portfolio - Math.min(...stressPaths(r).held)) },
          { label: 'What the overlay held at the peak', cell: (r) => { const e = actual(r); return e == null ? h('span', { class: 'faint', text: 'no score that week' }) : e >= 0.999 ? B.yesno(false, '', 'fully invested, no alarm') : B.yesno(true, `${fmt.pct(e)} in equities`); } },
        ], R.scenarios, { onRow: (r) => { st.scenario = R.scenarios.indexOf(r); scen.value = st.scenario; drawStress(); }, selected: (r) => r === x }));
        B.fireResize();
      }

      // ---- recompute everything that depends on the policy
      function recompute() {
        const d = compute();
        const o = calc.overlay, hd = calc.hold, tr = calc.trend;
        B.clear(verdict).append(h('strong', { text: `${d.name}, ${fmt.monthYear(d.dates[0])} to ${fmt.monthYear(d.dates[d.dates.length - 1])}. ` }),
          `The overlay returned ${fmt.pct(o.cagr, 1)} a year against ${fmt.pct(hd.cagr, 1)} for buy and hold, with a worst drawdown of ${fmt.pct(o.max_drawdown)} against ${fmt.pct(hd.max_drawdown)}. `,
          `It held ${fmt.pct(o.avg_exposure)} in equities on average and changed position ${o.switches} times. `,
          tr.sharpe >= o.sharpe ? `A plain 40-week trend rule did at least as well on risk-adjusted return (Sharpe ${fmt.num(tr.sharpe)} against ${fmt.num(o.sharpe)}).`
            : `It beat a plain 40-week trend rule on risk-adjusted return (Sharpe ${fmt.num(o.sharpe)} against ${fmt.num(tr.sharpe)}).`);
        B.clear(statBox).appendChild(B.table([
          { label: 'Strategy', cell: (s) => h('span', { class: 'yes' }, h('i', { style: { display: 'inline-block', width: '14px', borderTop: `3px solid ${s.color}` } }), s.key === 'overlay' ? h('strong', { text: s.name }) : s.name) },
          { label: 'Return a year', cls: 'r n', cell: (s) => fmt.pct(calc[s.key].cagr, 1) },
          { label: 'Volatility', cls: 'r n', cell: (s) => fmt.pct(calc[s.key].vol, 1) },
          { label: 'Sharpe ratio', cls: 'r n', cell: (s) => fmt.num(calc[s.key].sharpe) },
          { label: 'Worst drawdown', cls: 'r n', cell: (s) => fmt.pct(calc[s.key].max_drawdown) },
          { label: 'Worst 12 months', cls: 'r n', cell: (s) => fmt.pct(calc[s.key].worst_year) },
          { label: '\u20b91 became', cls: 'r n', cell: (s) => '\u20b9' + fmt.num(calc[s.key].final_wealth, 1) },
          { label: 'Average in equities', cls: 'r n', cell: (s) => fmt.pct(calc[s.key].avg_exposure) },
          { label: 'Position changes', cls: 'r n', cell: (s) => String(calc[s.key].switches) },
        ], STRATS, { selected: (s) => s.key === 'overlay' }));
        drawStress();
      }
      recompute();

      root.appendChild(h('p', { class: 'foot', text: `Assumptions: weekly rebalancing at the close, a cost of ${R.cost_bps} basis points of the amount traded on every change of exposure by default, cash at ${fmt.pct(R.risk_free, 1)} a year throughout, no taxes, and price indices without dividends. Dividends would raise every strategy\u2019s return, and buy and hold\u2019s the most. Past results on twelve overlapping Indian indices are weak evidence about the future.` }));
    },
  });
})();
