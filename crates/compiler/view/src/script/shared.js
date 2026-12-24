// What all plans of the page have in common: the time that is shown, the colours and the words.
// All text of a plan goes into the page through textContent. Nothing here makes HTML from it.

const DATA = JSON.parse(document.getElementById('data').textContent);
const MANY = DATA.length > 1;
/** An element that the page has once. */
const the = id => document.getElementById(id);

function el(name, given = {}, ...inside) {
  const e = document.createElement(name);
  for (const [k, v] of Object.entries(given)) k in e && k !== 'style' ? e[k] = v : e.setAttribute(k, v);
  e.append(...inside);
  return e;
}

/** What device `d` has of a digit in these rounds, and how many there are of it. */
function digit(D, name, rounds, d = 0) {
  if (D.digits[name]) { const [step, count] = D.digits[name]; return [Math.floor(d / step) % count, count]; }
  const [at, n] = rounds.find(([at]) => D.lines[at].loop.name === name);
  return [n, D.lines[at].loop.count];
}

for (const D of DATA) {
  // `m1₃` is m1 in round 3, as in the text about loops, and `e2₃,₀` of a loop inside of that round
  const low = rounds => rounds.map(([at, n]) => [...`${n + D.lines[at].loop.first}`].map(x => '₀₁₂₃₄₅₆₇₈₉'[x]).join('')).join(',');
  for (const v of D.values) {
    v.base = v.name;
    v.name += low(v.rounds);
    for (const a of v.axes) a.pieces = a.over.reduce((n, name) => n * digit(D, name, v.rounds)[1], 1);
  }
  for (const l of D.lines) l.at += low(l.rounds);
}

// ---- the state of the page. Every plan has its own besides.

const some = key => new Set(DATA.flatMap(D => D.lines.map(l => l[key])).filter(x => x !== null));
const COLOURS = { piece: [DATA.some(D => D.along) ? `piece of ${DATA.find(D => D.along).along}` : 'round', some('piece')], layer: ['layer', some('layer')], kind: ['kind of work', new Set(['a', 'b'])] };
const T = {
  // a place in `CLOCKS`: the one that is drawn, and one below it or -1
  clock: 0, other: -1,
  colour: Object.keys(COLOURS).find(k => COLOURS[k][1].size > 1),
  // the part of the time that is drawn, from 0 to 1, and the moment
  from: 0, to: 1, now: 0,
  speed: 1,
  // the value whose details are open: of which plan, and its name without the number of its piece
  open: null,
};
/** Every plan, after views.js has made them. */
const views = [];

/** Draws all plans. */
function redraw() {
  the('tip').hidden = true;
  times(); legend(); table();
}
/** Another part of the time is drawn. */
function times() {
  const at = scrollY;
  views.forEach(v => v.draw());
  the('out').disabled = the('fit').disabled = T.to - T.from >= 1;
  scrollTo(scrollX, at);
}
/** Only the moment is another one. */
const move = () => views.forEach(v => v.move());

function look(a, b) {
  const w = Math.min(1, Math.max(b - a, 1e-6));
  T.from = Math.min(Math.max(0, a), 1 - w);
  T.to = T.from + w;
}
/** Moves the time by `by` of what is drawn. What is drawn moves with it, so that the moment stays where it is on the screen, as long as there is
 * more of the time on that side. */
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

/** Every plan has the same unit: that of `whole`, the time of the longest one. */
const unit = c => c.whole >= 1 ? [1, 's'] : c.whole >= 1e-3 ? [1e3, 'ms'] : [1e6, 'µs'];
function time(c, t) {
  if (c.id === 'order') return `step ${Math.min(c.whole, Math.floor(t + 1e-9) + 1)}`;
  const [by, name] = unit(c), x = t * by;
  return `${x.toFixed(x >= 100 ? 1 : x >= 1 ? 2 : 3)} ${name}`;
}
const took = (c, s) => c.id === 'order' ? (s ? `${s} step${s > 1 ? 's' : ''}` : 'no step') : time(c, s);
/** How much shorter than the longest plan: `0.35 ms sooner, 30 %`. The number of steps says nothing about that. */
const sooner = c => c.id !== 'order' && c.total < c.whole * (1 - 1e-9) ? `${took(c, c.whole - c.total)} sooner, ${percent(1 - c.total / c.whole)}` : '';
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
