const theme = dark => { document.documentElement.dataset.theme = dark ? 'dark' : 'light'; the('theme').textContent = dark ? 'Light' : 'Dark'; };
theme(matchMedia('(prefers-color-scheme: dark)').matches);
the('theme').onclick = () => theme(document.documentElement.dataset.theme !== 'dark');

/** `3.20 µs` or `step 3` → a time, or null. In the middle of a step, its lines are half done. */
function named(text) {
  const c = CLOCKS[T.clock], [, step, number, unit] = /^(?:step (\d+)|(\d+(?:\.\d+)?) ?(s|ms|[uµμ]s))$/.exec(text) ?? [];
  if (!step && !number || Boolean(step) !== counted(c)) return null;
  const t = step ? step - 0.5 : number * ({ s: 1, ms: 1e-3 }[unit] ?? 1e-6);
  // the text is rounded: what begins or ends at a time that is written like this is meant
  const near = step ? undefined : events().findLast(e => time(c, e) === time(c, t));
  return near ?? (t >= 0 && t <= whole() ? t : null);
}

/** `#at=3.20 µs&theme=dark`, or `#at=step 6&times=order` for a step of “order only”. It is taken out of the address then, so that the same link works again. */
function asked() {
  const all = new URLSearchParams(location.hash.slice(1));
  if (!all.size) return;
  history.replaceState(null, '', '#');
  if (all.has('theme')) theme(all.get('theme') === 'dark');
  const at = all.get('at') ?? '';
  // a step is one of the clock that the page opens with, also after another one was chosen
  const clock = all.get('times') === 'order' ? 0 : at.startsWith('step ') && counted(CLOCKS[FIRST]) ? FIRST : T.clock;
  if (clock !== T.clock) { the('clock').value = clock; the('clock').dispatchEvent(new Event('change')); }
  const t = named(at);
  if (t === null) return;
  stop();
  T.now = t;
  views.forEach(v => v.unmark());
  look(0, 1);
  redraw();
}
addEventListener('hashchange', asked);

// not the width of the window: a scroll bar that comes or goes changes it too
let width = document.body.clientWidth;
new ResizeObserver(() => { const now = document.body.clientWidth; if (now !== width) { width = now; views.forEach(v => v.reset()); redraw(); } }).observe(document.body);

T.now = lively();
compared();
redraw();
// a run opens at the first thing that stands out
const standsAt = document.querySelectorAll('#run [data-line]');
standsAt.forEach(b => { b.onclick = () => { stop(); views[0].choose(folded ? folded.to[b.dataset.line] : +b.dataset.line); }; });
standsAt[0]?.click();
asked();
