'use strict';
// Pictures of values: an outline for the whole value, and in it the cells that somebody has. `D` is the plan of the page.
const SVG = 'http://www.w3.org/2000/svg';

function shape(parent, name, given = {}, text) {
  const e = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(given)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  parent.append(e);
  return e;
}

/** The size of an axis, with everything that a `cut` left out. */
const wholeOf = a => a.window ? a.window[2] : a.size ?? 1;
const nameOf = a => a.window ? a.window[0] : a.name;

/** Which axis goes down, across and into the page. Of more than three axes, those that are divided or cut go first, and then the largest. */
function drawn(axes) {
  let all = axes.map((a, k) => k);
  const rank = k => (axes[k].over.length || axes[k].window ? 1e15 : 0) + (axes[k].size ?? 0);
  let rest = [];
  if (all.length > 3) {
    const by = [...all].sort((p, q) => rank(q) - rank(p));
    const keep = Math.max(2, Math.min(3, by.filter(k => rank(k) >= 1e15).length));
    rest = by.slice(keep).sort((p, q) => p - q);
    all = by.slice(0, keep).sort((p, q) => p - q);
  }
  if (all.length < 3) return { down: all.length === 2 ? all[0] : null, across: all.at(-1) ?? null, deep: null, rest };
  // a depth shows least, so it is for the smallest of those that are whole
  const deep = [...all].sort((p, q) => rank(p) - rank(q))[0], [down, across] = all.filter(k => k !== deep);
  return { down, across, deep, rest };
}

let patterns = 0;
/** `crossed`: in both directions. */
function stripes(svg, ink, wide, crossed = false) {
  const id = `stripes${++patterns}`;
  const p = shape(shape(svg, 'defs'), 'pattern', { id, width: 6, height: 6, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' });
  shape(p, 'rect', { width: wide, height: 6, fill: ink });
  if (crossed) shape(p, 'rect', { width: 6, height: wide, fill: ink });
  return `url(#${id})`;
}

/** The least length at which the pieces of an axis can be told apart. */
const room = (a, least) => {
  const pieces = a.pieces * (a.window ? Math.min(8, wholeOf(a) / a.size) : 1);
  return pieces > 1 ? Math.max(least, Math.min(44, 11 * pieces)) : least;
};

/**
 * `regions` are the cells that are filled: `{ cells: [[from, to] for every axis], label }`.
 * `sheets` is `{ of, own }` for a part of a sum: `of` copies that have to be added, of which `own` are filled.
 */
function picture(v, regions, { most = 96, high = 60, least = 7, fill, made = true, sheets = null, labels = false, never = false, named = '', rooms = {}, scale: given = null, cap = Infinity, grown = 1, side = null } = {}) {
  const at = drawn(v.axes), axis = k => k === null ? null : v.axes[k];
  const [down, across, deep] = [axis(at.down), axis(at.across), axis(at.deep)];
  const size = a => a ? wholeOf(a) : 0;
  const scale = given ?? Math.min(most / Math.max(1, size(across)), down ? high / size(down) : Infinity);
  const short = a => Math.max(room(a, least), rooms[nameOf(a)] ?? 0), long = a => Math.min(cap, Math.max(short(a), size(a) * scale));
  const w = across ? long(across) : least + 4, h = down ? long(down) : 11;
  const z = deep ? Math.min(22, Math.max(7, size(deep) * scale * 0.6)) : 0;
  const exact = [across, down].every(a => !a || size(a) * scale >= short(a) - 0.01) && (!deep || size(deep) * scale * 0.6 >= 7 && size(deep) * scale * 0.6 <= 22);
  const copies = sheets ? Math.min(4, sheets.of) : 1, off = 4, slip = (copies - 1) * off;
  const below = labels ? 15 : 1, right = labels && down ? 8 + 6.2 * `${nameOf(down)} ${size(down)}`.length : 1;
  const words = labels && across ? `${nameOf(across)} ${size(across)}` : '';
  const W = Math.max(w + z + slip + right + 2, words.length * 6.2 + 2), H = h + z * 0.6 + slip + below + 2;
  const svg = document.createElementNS(SVG, 'svg');
  svg.setAttribute('width', Math.ceil(W)); svg.setAttribute('height', Math.ceil(H)); svg.setAttribute('viewBox', `0 0 ${Math.ceil(W)} ${Math.ceil(H)}`);
  svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', named || v.name);
  const x0 = 1, y0 = 1 + slip + z * 0.6;
  // each direction from 0 to 1 → a place on the screen
  const spot = (a, b, c, s) => `${(x0 + a * w + c * z + s * off).toFixed(1)} ${(y0 + b * h - c * z * 0.6 - s * off).toFixed(1)}`;
  const face = (points, s, given) => shape(svg, 'path', { d: `M${points.map(p => spot(...p, s)).join('L')}Z`, ...given });
  const solid = ([a0, a1], [b0, b1], [c0, c1], s, given) => {
    if (deep) {
      face([[a0, b0, c0], [a0, b0, c1], [a1, b0, c1], [a1, b0, c0]], s, given);
      face([[a1, b0, c0], [a1, b0, c1], [a1, b1, c1], [a1, b1, c0]], s, given);
    }
    face([[a0, b0, c0], [a1, b0, c0], [a1, b1, c0], [a0, b1, c0]], s, given);
  };
  // cells 2..4 of an axis of 8 → [0.25, 0.5]
  const part = (k, cells) => {
    if (k === null) return [0, 1];
    const a = v.axes[k], first = a.window?.[1] ?? 0;
    // an axis can have no cells: then there is only the outline
    return cells.map(n => (first + n) / Math.max(1, wholeOf(a)));
  };
  const all = k => part(k, k === null ? null : [0, v.axes[k].size ?? 1]), full = [0, 1];
  const cut = v.axes.some(a => a.window), ink = sheets ? stripes(svg, fill, 3.6) : fill;
  for (let s = copies - 1; s >= 0; s--) {
    const own = !sheets || sheets.own.some(k => (sheets.of > 4 ? Math.min(3, k) : k) === s);
    solid(full, full, full, s, { fill: 'var(--surface)', stroke: never ? 'var(--edge)' : 'var(--soft)', 'stroke-width': 1, ...(never ? { 'stroke-dasharray': '3 3' } : {}) });
    if (never || !own) continue;
    const marks = [];
    if (cut) solid(all(at.across), all(at.down), all(at.deep), s, { fill, 'fill-opacity': 0.18, stroke: 'none' });
    for (const r of regions) {
      // fills along this side while it is made
      const along = side ?? at.down ?? at.across, cells = k => part(k, k === null ? null : k === along && grown < 1 ? [r.cells[k][0], r.cells[k][0] + (r.cells[k][1] - r.cells[k][0]) * grown] : r.cells[k]);
      if (grown < 1) { const own = k => part(k, k === null ? null : r.cells[k]); solid(own(at.across), own(at.down), own(at.deep), s, { fill: 'none', stroke: fill, 'stroke-width': 1.2, 'stroke-dasharray': '3 2' }); }
      solid(cells(at.across), cells(at.down), cells(at.deep), s, made ? { fill: ink, 'fill-opacity': v.unknown || r.pale ? 0.3 : 0.85, stroke: sheets ? fill : 'var(--surface)', 'stroke-width': 0.8 } : { fill: 'none', stroke: fill, 'stroke-width': 1.5 });
      if (r.label) {
        const [a, b] = [cells(at.across), cells(at.down)];
        if ((a[1] - a[0]) * w >= 8 && (b[1] - b[0]) * h >= 9) marks.push([r.label, { x: x0 + (a[0] + a[1]) / 2 * w, y: y0 + (b[0] + b[1]) / 2 * h + 4, 'text-anchor': 'middle', class: 'mark' }]);
      }
    }
    // padding
    for (const [k, across] of [[at.across, true], [at.down, false]]) {
      const a = axis(k);
      if (!a || a.size === null || a.actual === null || a.actual >= a.size || a.window) continue;
      const end = [a.actual / a.size, 1];
      face(across ? [[end[0], 0, 0], [1, 0, 0], [1, 1, 0], [end[0], 1, 0]] : [[0, end[0], 0], [1, end[0], 0], [1, 1, 0], [0, 1, 0]], s, { fill: stripes(svg, 'var(--ink)', 1.2, true), stroke: 'none' });
    }
    // the labels come last, because the pattern of the padding would hide them
    for (const [label, given] of marks) shape(svg, 'text', given, label);
  }
  if (v.unknown && !never) {
    solid(full, full, full, 0, { fill: 'none', stroke: 'var(--ink)', 'stroke-width': 1, 'stroke-dasharray': '3 3' });
    shape(svg, 'text', { x: x0 + w / 2, y: y0 + h / 2 + 4, 'text-anchor': 'middle', class: 'unknown' }, '?');
  }
  for (const [a, line] of [[across, [[0.68, -0.06], [0.62, 1.06]]], [down, [[-0.06, 0.68], [1.06, 0.62]]]]) {
    if (a && size(a) * scale > cap) shape(svg, 'path', { d: `M${spot(...line[0], 0, 0)}L${spot(...line[1], 0, 0)}`, stroke: 'var(--surface)', 'stroke-width': 5 });
  }
  // no firm end, since only an upper bound of the size is known
  if (across?.bound) shape(svg, 'path', { d: `M${spot(1, 0, 0, 0)}L${spot(1, 1, 0, 0)}`, stroke: 'var(--surface)', 'stroke-width': 3, 'stroke-dasharray': '3 3' });
  if (down?.bound) shape(svg, 'path', { d: `M${spot(0, 1, 0, 0)}L${spot(1, 1, 0, 0)}`, stroke: 'var(--surface)', 'stroke-width': 3, 'stroke-dasharray': '3 3' });
  if (labels && across) shape(svg, 'text', { x: x0, y: y0 + h + 12 }, words);
  if (labels && down) shape(svg, 'text', { x: x0 + w + z + slip + 6, y: y0 + h / 2 + 4 }, `${nameOf(down)} ${size(down)}`);
  return { svg, exact, rest: at.rest.map(k => v.axes[k]), deep, copies };
}

// ---- communication

/** In a square of 12. A kind that is not here has the last sign, and its own name. */
const SIGNS = {
  all_reduce: 'M6 1.5V10.5M1.5 6H10.5',
  switch_reduce: 'M1 1H11V11H1ZM6 3.2V8.8M3.2 6H8.8',
  all_gather: 'M.5 6H4.5M2.7 3.6L5 6L2.7 8.4M11.5 6H7.5M9.3 3.6L7 6L9.3 8.4',
  all_to_all: 'M1 2.5H3.5L8.5 9.5H11M9 7.3L11.2 9.5L9 11.6M1 9.5H3.5L8.5 2.5H11M9 .4L11.2 2.5L9 4.7',
  scatter: 'M5 6H1M3.2 3.6L.8 6L3.2 8.4M7 6H11M8.8 3.6L11.2 6L8.8 8.4',
  broadcast: 'M1 6H11M1 6L10.5 1.5M1 6L10.5 10.5M8 6L8 6',
  send: 'M1 6H10.5M6.8 2.3L10.7 6L6.8 9.7', move: 'M1 6H10.5M6.8 2.3L10.7 6L6.8 9.7',
  other: 'M6 1L11 6L6 11L1 6Z',
};
const SAYS = {
  all_reduce: 'adds, and every device gets the sum', switch_reduce: 'the switch adds, and every device gets the sum', all_gather: 'joins the pieces on every device',
  all_to_all: 'every device gives each other one a different piece',
  scatter: 'one device gives each a piece', broadcast: 'one device gives all the same', send: 'copies to other devices', move: 'brings a value from another program',
};
const sign = op => SIGNS[op] ?? SIGNS.other;

function signed(parent, op, x, y, ink, scale = 1) {
  return shape(parent, 'path', { d: sign(op), transform: `translate(${x} ${y}) scale(${scale})`, fill: 'none', stroke: ink, 'stroke-width': 1.7, 'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'pointer-events': 'none' });
}
