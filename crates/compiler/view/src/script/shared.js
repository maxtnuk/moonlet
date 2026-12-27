// What all plans of the page have in common.
// All text of a plan goes into the page through textContent. Nothing here makes HTML from it.

const DATA = JSON.parse(document.getElementById('data').textContent);
const MANY = DATA.length > 1;
/** They are the programs of one file, and not plans to compare. */
const PROGRAMS = DATA.some(D => D.program !== undefined);
const the = id => document.getElementById(id);

function el(name, given = {}, ...inside) {
  const e = document.createElement(name);
  for (const [k, v] of Object.entries(given)) k in e && k !== 'style' ? e[k] = v : e.setAttribute(k, v);
  e.append(...inside);
  return e;
}

/** Which piece device `d` has by the level or loop `name` in these rounds, and how many there are: `[1, 4]`. */
function digit(D, name, rounds, d = 0) {
  if (D.digits[name]) { const [step, count] = D.digits[name]; return [Math.floor(d / step) % count, count]; }
  const [at, n] = rounds.find(([at]) => D.lines[at].loop.name === name);
  return [n, D.lines[at].loop.count];
}

/** `[[0, 8, 16], 5]` → 0, 8, 16, …, 120, 5: a list inside is the first, the step and the count. Equal lists are one, which nobody may change. */
const listed = (() => {
  const known = new Map();
  return all => {
    const key = JSON.stringify(all);
    if (!known.has(key)) known.set(key, Object.freeze(all.flatMap(x => typeof x === 'number' ? [x] : Array.from({ length: x[2] }, (_, n) => x[0] + n * x[1]))));
    return known.get(key);
  };
})();

for (const D of DATA) {
  for (const h of D.shares.flat()) h.devices = listed(h.devices);
  for (const l of D.lines) l.devices = listed(l.devices);
  for (const s of D.clocks.flatMap(c => c.spans.flat())) s[2] = listed(s[2]);
  for (const v of D.values) v.has = D.shares[v.has];
  // `m1₃` is m1 in round 3, as in SPEC-PROVISIONAL 4, and `e2₃,₀` is of a loop inside of that round
  const low = rounds => rounds.map(([at, n]) => [...`${n + D.lines[at].loop.first}`].map(x => '₀₁₂₃₄₅₆₇₈₉'[x]).join('')).join(',');
  for (const v of D.values) {
    // if nobody knows where the cells are in the whole, what is drawn is what one device has
    v.unknown = v.has.some(h => h.cells === null);
    for (const h of v.has) h.cells ??= v.axes.map(a => [0, a.size]);
    v.base = v.name;
    v.name += low(v.rounds);
    for (const a of v.axes) a.pieces = a.over.reduce((n, name) => n * digit(D, name, v.rounds)[1], 1);
  }
  // an axis that is divided in one state of a value is drawn in all of them, so that they can be compared
  const divided = new Map(), key = v => v.state ? v.state[0] + low(v.rounds) : v;
  for (const v of D.values) v.axes.forEach((a, n) => {
    if (a.over.length || a.window || v.has.some(h => h.cells[n][1] - h.cells[n][0] < a.size)) divided.set(key(v), [...divided.get(key(v)) ?? [], a.name]);
  });
  for (const v of D.values) for (const a of v.axes) a.divided = divided.get(key(v))?.includes(a.name) ?? false;
  for (const l of D.lines) l.at += low(l.rounds);
}

// ---- the state of the page. Every plan has its own besides.

const some = key => new Set(DATA.flatMap(D => D.lines.map(l => l[key])).filter(x => x !== null));
const COLOURS = { piece: [DATA.some(D => D.along) ? `piece of ${DATA.find(D => D.along).along}` : 'round', some('piece')], layer: ['layer', some('layer')], kind: ['kind of work', new Set(['a', 'b'])] };
const T = {
  // places in `CLOCKS`: the one that is drawn, and one below it or -1
  clock: 0, other: -1,
  colour: Object.keys(COLOURS).find(k => COLOURS[k][1].size > 1),
  // `from` and `to` are parts of the whole time, from 0 to 1. `now` is a time
  from: 0, to: 1, now: 0,
  speed: 1,
  // a plan and a value, by its name without the number of its piece, so that others can show the same
  open: null,
  playing: false,
};
const MOVES = matchMedia('(prefers-reduced-motion: no-preference)');
/** Filled by views.js. */
const views = [];

function redraw() {
  the('tip').hidden = true;
  times(); legend(); table();
}
/** For another part of the time. The page must not scroll while the plots are made anew. */
function times() {
  const at = scrollY;
  views.forEach(v => v.draw());
  the('out').disabled = the('fit').disabled = T.to - T.from >= 1;
  scrollTo(scrollX, at);
}
/** For another moment only, which is much faster. */
const move = () => views.forEach(v => v.move());

function look(a, b) {
  const w = Math.min(1, Math.max(b - a, 1e-6));
  T.from = Math.min(Math.max(0, a), 1 - w);
  T.to = T.from + w;
}
/** Moves the moment by a part of the time that is drawn. The drawn part moves along, so that the moment stays where it is on the screen as long as
 * there is more of the time on that side. */
function glide(by) {
  const w = T.to - T.from, d = by * w, now = Math.min(T.to, Math.max(T.from, T.now / whole()));
  T.now = Math.min(1, Math.max(0, now + d)) * whole();
  if (w >= 1) return move();
  look(T.from + d, T.to + d);
  times();
}
function zoom(by, at = (T.from + T.to) / 2) { look(at - (at - T.from) * by, at + (T.to - at) * by); redraw(); }

function colour(l) {
  if (l.does === 'load') return ['var(--none)', '#fff'];
  const key = T.colour === 'kind' ? (l.does === 'comm' ? 1 : 0) : l[T.colour];
  if (key === null) return ['var(--none)', '#fff'];
  if (T.colour !== 'kind' && Math.max(...COLOURS[T.colour][1]) > 7) return key % 2 ? ['var(--odd)', '#0b0b0b'] : ['var(--even)', '#fff'];
  return [`var(--c${key})`, [1, 2, 3].includes(key) ? '#0b0b0b' : '#fff'];
}

// ---- words

function ranges(all) {
  const out = [];
  for (const n of [...all].sort((a, b) => a - b)) {
    const last = out.at(-1);
    if (last && last[1] === n - 1) last[1] = n; else out.push([n, n]);
  }
  return out.map(([a, b]) => a === b ? `${a}` : `${a}–${b}`).join(', ');
}

/** Clocks that have steps and no times. */
const counted = c => c.id === 'order' || c.id === 'together';
/** One unit for all plans, so that their times can be compared. */
const unit = c => c.whole >= 1 ? [1, 's'] : c.whole >= 1e-3 ? [1e3, 'ms'] : [1e6, 'µs'];
function time(c, t) {
  if (counted(c)) return `step ${Math.min(c.whole, Math.floor(t + 1e-9) + 1)}`;
  const [by, name] = unit(c), x = t * by;
  return `${x.toFixed(x >= 100 ? 1 : x >= 1 ? 2 : 3)} ${name}`;
}
const took = (c, s) => counted(c) ? (s ? `${s} step${s > 1 ? 's' : ''}` : 'no step') : time(c, s);
/** `0.35 ms sooner, 30 %`, than the longest plan. The number of steps says nothing about that. */
const sooner = c => !counted(c) && c.total < c.whole * (1 - 1e-9) ? `${took(c, c.whole - c.total)} sooner, ${percent(1 - c.total / c.whole)}` : '';
const percent = x => x < 1e-6 ? '0 %' : x < 0.0005 ? '<0.1 %' : x < 0.0995 ? `${(x * 100).toFixed(1)} %` : x > 0.9995 && x < 1 - 1e-6 ? '>99.9 %' : x > 0.99 && x < 1 - 1e-6 ? `${(x * 100).toFixed(1)} %` : `${Math.round(x * 100)} %`;
function size(n) {
  for (const [unit, name] of [[2 ** 30, 'GiB'], [2 ** 20, 'MiB'], [2 ** 10, 'KiB']]) if (n >= unit) return `${+(n / unit).toFixed(1)} ${name}`;
  return `${n} B`;
}

function tip(ev, [first, ...rest]) {
  const box = the('tip');
  box.replaceChildren(el('b', {}, first), ...rest.map(r => el('div', {}, r)));
  box.hidden = false;
  const w = box.offsetWidth, h = box.offsetHeight;
  box.style.left = `${Math.max(4, Math.min(innerWidth - w - 8, ev.clientX + 14))}px`;
  box.style.top = `${ev.clientY + 18 + h > innerHeight ? ev.clientY - h - 10 : ev.clientY + 18}px`;
}
function hover(e, words) {
  e.addEventListener('pointermove', ev => tip(ev, words()));
  e.addEventListener('pointerleave', () => { the('tip').hidden = true; });
}
