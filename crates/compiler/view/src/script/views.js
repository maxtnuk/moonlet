/** What is on the page for each plan before the script draws. */
const PARTS = DATA.map((_, n) => {
  const [times, plan] = document.querySelectorAll(`[data-plan="${n}"]`), at = { plan };
  for (const [part, names] of [[times, ['plots', 'modules', 'waits', 'notes']], [plan, ['when', 'each', 'cards', 'details']]]) for (const k of names) at[k] = part.querySelector(`.${k}`);
  return at;
});
DATA.forEach((D, n) => views.push(view(D, PARTS[n], n)));

let CLOCKS;
/** Plans can have different clocks, and one page has one time. */
function clocked() {
  CLOCKS = views[0].clocks.filter((c, k) => views.every(v => v.clocks[k]?.id === c.id));
  CLOCKS.forEach((_, k) => { const whole = Math.max(...views.map(v => v.clocks[k].total)); views.forEach(v => { v.clocks[k].whole = whole; }); });
}
clocked();
/** The clock of what could run together if nothing could: it is the same as the order then. Else -1. */
const ALIKE = (k => k >= 0 && views.every(v => JSON.stringify(v.clocks[k].spans) === JSON.stringify(v.clocks[0].spans)) ? k : -1)(CLOCKS.findIndex(c => c.id === 'together'));
T.clock = [c => c.id === 'estimate' || c.id === 'trace', (c, k) => c.id === 'together' && k !== ALIKE, () => true].map(f => CLOCKS.findIndex(f)).find(k => k >= 0);
const FIRST = T.clock;
const whole = () => CLOCKS[T.clock].whole;
