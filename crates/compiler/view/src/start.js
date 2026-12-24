// All plans together: what is said about all of them, the controls, and the first moment.

DATA.forEach((D, n) => {
  const at = Object.fromEntries(['title', 'plots', 'waits', 'notes', 'when', 'cards', 'state', 'details'].map(k => [k, el({ title: 'h2', notes: 'p', when: 'h2', state: 'section', details: 'section' }[k] ?? 'div', { className: k })]));
  at.each = el('input', { type: 'checkbox' });
  at.title.textContent = NAMES[n];
  at.title.hidden = !MANY;
  at.state.setAttribute('aria-label', `What every device has${MANY ? ` in ${NAMES[n]}` : ''}`);
  at.details.setAttribute('aria-label', 'Details of a value');
  at.details.hidden = true;
  at.state.append(el('div', { className: 'top' }, at.when, el('label', {}, at.each, ' every device by itself')), at.cards);
  at.plan = el('div', { className: 'plan wide' }, at.state, at.details);
  the('time').append(el('div', { className: 'times' }, at.title, at.plots, at.waits, at.notes));
  the('below').append(at.plan);
  views.push(view(D, at, n));
});
the('below').classList.toggle('many', MANY);

// the clocks that all plans have, each with the time of the longest plan
const CLOCKS = views[0].clocks.filter((c, k) => views.every(v => v.clocks[k]?.id === c.id));
CLOCKS.forEach((_, k) => { const whole = Math.max(...views.map(v => v.clocks[k].total)); views.forEach(v => { v.clocks[k].whole = whole; }); });
T.clock = Math.max(0, CLOCKS.findIndex(c => c.id === 'estimate'));
const whole = () => CLOCKS[T.clock].whole;

// ---- several plans next to each other

/** The lines of each placement that not all of them have. */
function own() {
  if (DATA.some(D => D.placement === null)) return null;
  const lines = DATA.map(D => D.placement.split('\n').map(l => l.trim()).filter(l => l && !l.startsWith('#')));
  return lines.map(mine => mine.filter(l => !lines.every(o => o.includes(l))));
}

function compared() {
  const box = the('compared');
  box.hidden = !MANY;
  if (!MANY) return;
  const lines = own(), t = el('table'), head = el('tr'), k = T.clock, waits = views[0].waits() !== null, order = CLOCKS[k].id === 'order', hidden = views.some(v => v.clocks[k].hidden !== null);
  const all = ['plan', ...(lines ? ['only in its placement'] : []), 'devices', ...(order ? ['steps'] : ['takes', '', 'computing']), ...(waits ? ['waiting'] : []), ...(hidden ? ['communication hidden'] : []), 'sent by a device', 'most in the memory of one'];
  head.append(...all.map(h => el('th', {}, h)));
  t.append(head);
  views.forEach((v, n) => {
    const c = v.clocks[k], row = el('tr'), number = x => el('td', { className: 'number' }, x), f = v.figures();
    row.append(el('th', {}, NAMES[n]));
    if (lines) row.append(el('td', {}, ...(lines[n].length ? lines[n].map(l => el('code', {}, l)) : ['nothing'])));
    row.append(number(`${v.count}`), ...(order ? [number(`${c.total}`)] : [number(time(c, c.total)), el('td', {}, sooner(c)), number(percent(f.busy))]), ...(waits ? [number(percent(v.waits()))] : []));
    if (hidden) row.append(number(c.hidden === null ? '' : percent(c.hidden)));
    row.append(number(size(f.sent)), number(size(f.most)));
    t.append(row);
  });
  box.replaceChildren(t);
}

function legend() {
  const box = the('legend'), item = (fill, name) => { const i = el('i'); fill === 'waits' ? i.className = 'waits' : i.style.background = fill; return el('span', {}, i, name); };
  const lines = DATA.flatMap(D => D.lines), c = CLOCKS[T.clock];
  box.replaceChildren();
  const [what, keys] = COLOURS[T.colour], all = [...keys].sort((a, b) => a - b);
  if (T.colour === 'kind') box.append(item('var(--c0)', 'computes'), item('var(--c1)', 'communicates'));
  else if (Math.max(...all) > 7) box.append(item('var(--even)', `even ${what}`), item('var(--odd)', `odd ${what}: neighbours take turns, the number says which`));
  else all.forEach(k => box.append(item(`var(--c${k})`, `${what} ${k}`)));
  if (T.colour !== 'kind' && lines.some(l => l[T.colour] === null && l.does !== 'load') || c.id === 'measured') box.append(item('var(--none)', T.colour === 'kind' ? 'reads files' : `no ${what}`));
  for (const op of new Set(lines.filter(l => l.does === 'comm').map(l => l.op))) {
    const svg = document.createElementNS(SVG, 'svg');
    svg.setAttribute('width', 13); svg.setAttribute('height', 13);
    signed(svg, op, 0.5, 0.5, 'var(--ink)');
    box.append(el('span', { className: 'sign' }, svg, `${op}${SAYS[op] ? `: ${SAYS[op]}` : ''}`));
  }
  if (c.overlap) box.append(item('waits', 'computes nothing: waits'));
  if (c.overlap && c.id === 'estimate') { const i = el('i', { className: 'keeps' }); box.append(el('span', {}, i, 'communication that somebody waits for')); }
  box.append(el('span', {}, 'right: how much of the whole time the lane is busy'));
}

function table() {
  if (the('table').open) the('table').querySelector('div').replaceChildren(...views.flatMap((v, n) => [...(MANY ? [el('h2', {}, NAMES[n])] : []), v.table()]));
}

// ---- from moment to moment

/** All times at which something begins or ends, in any plan. */
const known = new Map();
function events() {
  if (known.has(T.clock)) return known.get(T.clock);
  const all = [0, ...views.map(v => v.clocks[T.clock]).flatMap(c => [c.total, ...c.spans.flat().flatMap(s => [s[0], s[1]])])].sort((a, b) => a - b), out = [];
  // those that are nearly the same are one, the last of them, so that all have happened
  for (const t of all) if (out.length && t - out.at(-1) < 1e-9 * whole()) out[out.length - 1] = t; else out.push(t);
  known.set(T.clock, out);
  return out;
}

/** To where the next line begins or ends, or the one before. */
function jump(by) {
  const all = events(), near = 1e-9 * whole();
  const t = by > 0 ? all.find(t => t > T.now + near) : all.findLast(t => t < T.now - near);
  if (t === undefined) return;
  T.now = t;
  views.forEach(v => v.unmark());
  const w = T.to - T.from, at = t / whole();
  if (at < T.from || at > T.to) look(at - w / 2, at + w / 2);
  redraw();
}

/** How many seconds of playing belong to each time between two events: in proportion, but none so short that nobody sees it. */
function pace(from, to) {
  const all = [from, ...events().filter(t => t > from && t < to), to], least = Math.min(0.35, 60 / all.length);
  let at = 0;
  return all.slice(1).map((t, k) => { const s = Math.max(least, 12 * (t - all[k]) / (to - from)); return { a: all[k], b: t, at, for: s, end: (at += s) }; });
}

/** The first moment to show: near the middle, where as many devices as possible compute and communicate at once. */
function lively() {
  const all = events();
  let best = null;
  for (let k = 1; k < all.length; k++) {
    const t = (all[k - 1] + all[k]) / 2;
    const score = views.reduce((n, v) => n + v.busy(t), 0) + (all[k] - all[k - 1] > whole() / 2000 ? 0.5 : 0) - Math.abs(t / whole() - 0.5);
    if (!best || score > best.score) best = { t, score };
    if (all.length > 4000) k += 3;
  }
  return best?.t ?? 0;
}

// ---- the controls

function options(select, all, chosen, then) {
  for (const [value, name] of all) select.append(el('option', { value, selected: String(value) === String(chosen) }, name));
  select.addEventListener('change', () => { then(select.value); compared(); redraw(); });
}

the('name').textContent = MANY ? NAMES.join(' and ') : DATA[0].file;
the('devices').textContent = MANY ? 'the same model, and one time for all plans' : views[0].about;
options(the('clock'), CLOCKS.map((c, k) => [k, c.name]), T.clock, k => {
  const part = T.now / whole();
  T.clock = +k;
  T.now = part * whole();
  views.forEach(v => v.again());
});
if (!MANY && CLOCKS.at(-1).id === 'measured' && T.clock !== CLOCKS.length - 1) T.other = CLOCKS.length - 1;
options(the('other'), [[-1, 'nothing'], ...CLOCKS.map((c, k) => [k, c.name])], T.other, k => { T.other = +k; });
the('comparing').hidden = MANY || CLOCKS.length < 2;
options(the('colour'), Object.entries(COLOURS).filter(([, [, keys]]) => keys.size > 1).map(([k, [name]]) => [k, name]), T.colour, k => { T.colour = k; views.forEach(v => v.details()); });
the('in').onclick = () => zoom(0.5, Math.min(T.to, Math.max(T.from, T.now / whole())));
the('out').onclick = () => zoom(2);
the('fit').onclick = () => { look(0, 1); redraw(); };
the('table').addEventListener('toggle', table);

the('before').onclick = () => { stop(); jump(-1); };
the('after').onclick = () => { stop(); jump(1); };
for (const x of [0.25, 0.5, 1, 2, 4]) the('speed').append(el('option', { value: x, selected: x === T.speed }, `${x}×`));
the('speed').onchange = () => { T.speed = +the('speed').value; };

let playing = null;
function stop() { cancelAnimationFrame(playing); playing = null; the('play').textContent = 'Play'; }
the('play').onclick = () => {
  if (playing !== null) return stop();
  the('play').textContent = 'Stop';
  const [a, b] = [T.from * whole(), T.to * whole()], clock = T.clock;
  if (T.now < a || T.now >= b * (1 - 1e-6)) T.now = a;
  const all = pace(a, b), k = Math.max(0, all.findLastIndex(s => s.a <= T.now));
  let last = null, at = all[k].at + all[k].for * (T.now - all[k].a) / (all[k].b - all[k].a || 1), n = k;
  const tick = t => {
    if (clock !== T.clock) return stop();
    if (last !== null) at += (t - last) / 1000 * T.speed;
    last = t;
    while (n < all.length - 1 && at >= all[n].end) n++;
    const s = all[n];
    T.now = Math.min(b, s.a + (s.b - s.a) * Math.min(1, (at - s.at) / s.for));
    move();
    if (T.now >= b) stop(); else playing = requestAnimationFrame(tick);
  };
  playing = requestAnimationFrame(tick);
};
// whoever moves the time takes over
the('time').addEventListener('pointerdown', stop);

// ---- keys. By their place on the keyboard, so that they work in every script that the keyboard is set to.

const HELD = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], KeyA: [-1, 0], KeyD: [1, 0], KeyW: [0, -1], KeyS: [0, 1] };
const held = new Map();
let running = null;
/** As long as something is held, the time moves by 0.6 of what is drawn in a second, or the zoom changes four times. */
function hold(name, what) {
  stop();
  held.set(name, what);
  if (running !== null) return;
  let last = null;
  const tick = t => {
    // also a short press moves it a little, and a slow computer does not jump
    const s = last === null ? 0.04 : Math.min(0.1, (t - last) / 1000), sum = k => Math.sign([...held.values()].reduce((n, x) => n + x[k], 0));
    last = t;
    if (sum(1)) { zoom(4 ** (sum(1) * s), Math.min(T.to, Math.max(T.from, T.now / whole()))); }
    if (sum(0)) glide(sum(0) * 0.6 * s);
    for (const [k, x] of held) if (x.released) held.delete(k);
    running = held.size ? requestAnimationFrame(tick) : null;
  };
  running = requestAnimationFrame(tick);
}
/** It counts until the next frame, so that the shortest press does something. */
const release = name => { const x = held.get(name); if (x) x.released = true; };

addEventListener('keydown', ev => {
  if (ev.key === 'Escape' && !the('keys').matches(':popover-open') && T.open) return views[T.open.plan].shut();
  if (ev.altKey || ev.ctrlKey || ev.metaKey) return;
  // those who choose from a list or scroll a text need their keys
  if (ev.target.closest?.('select, pre')) return;
  if (ev.key === '?') { ev.preventDefault(); return the('keys').togglePopover(); }
  const by = { Comma: -1, Period: 1 }[ev.code];
  if (!by && !HELD[ev.code] || ev.shiftKey) return;
  ev.preventDefault();
  if (by) { stop(); jump(by); } else if (!ev.repeat) hold(ev.code, [...HELD[ev.code]]);
});
addEventListener('keyup', ev => release(ev.code));
addEventListener('blur', () => held.clear());
for (const [id, by] of [['left', -1], ['right', 1]]) {
  the(id).addEventListener('pointerdown', ev => { if (ev.button === 0) hold(id, [by, 0]); });
  the(id).addEventListener('click', ev => { if (!ev.detail) { hold(id, [by, 0]); release(id); } });
}
for (const end of ['pointerup', 'pointercancel']) addEventListener(end, () => { release('left'); release('right'); });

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
