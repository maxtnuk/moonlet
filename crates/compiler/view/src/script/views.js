DATA.forEach((D, n) => {
  const [times, plan] = document.querySelectorAll(`[data-plan="${n}"]`), at = { plan };
  for (const [part, names] of [[times, ['plots', 'waits', 'notes']], [plan, ['when', 'each', 'cards', 'details']]]) for (const k of names) at[k] = part.querySelector(`.${k}`);
  views.push(view(D, at, n));
});

// plans can have different clocks, and one page has one time
const CLOCKS = views[0].clocks.filter((c, k) => views.every(v => v.clocks[k]?.id === c.id));
CLOCKS.forEach((_, k) => { const whole = Math.max(...views.map(v => v.clocks[k].total)); views.forEach(v => { v.clocks[k].whole = whole; }); });
T.clock = Math.max(0, CLOCKS.findIndex(c => c.id === 'estimate'));
const whole = () => CLOCKS[T.clock].whole;
