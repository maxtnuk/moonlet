// The colours, what the address asks for, and the first moment.

const theme = dark => { document.documentElement.dataset.theme = dark ? 'dark' : 'light'; the('theme').textContent = dark ? 'Light' : 'Dark'; };
theme(matchMedia('(prefers-color-scheme: dark)').matches);
the('theme').onclick = () => theme(document.documentElement.dataset.theme !== 'dark');

/** The moment that a text such as `3.20 µs` or `step 3` names, or null if there is none. In the middle of a step, its lines are half done. */
function named(text) {
  const c = CLOCKS[T.clock], [, step, number, unit] = /^(?:step (\d+)|(\d+(?:\.\d+)?) ?(s|ms|[uµμ]s))$/.exec(text) ?? [];
  if (!step && !number || Boolean(step) !== (c.id === 'order')) return null;
  const t = step ? step - 0.5 : number * ({ s: 1, ms: 1e-3 }[unit] ?? 1e-6);
  // the text has only a few digits: what begins or ends at a time that is written like this is meant
  const near = step ? undefined : events().findLast(e => time(c, e) === time(c, t));
  return near ?? (t >= 0 && t <= whole() ? t : null);
}

/** What the end of the address asks for: `#at=3.20 µs`, `#theme=dark`, or both with `&`. Then it is taken out, so that the same link works again. */
function asked() {
  const all = new URLSearchParams(location.hash.slice(1));
  if (!all.size) return;
  history.replaceState(null, '', '#');
  if (all.has('theme')) theme(all.get('theme') === 'dark');
  const t = named(all.get('at') ?? '');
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
asked();
