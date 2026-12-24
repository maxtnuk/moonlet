// All text of the plan goes into the page through textContent. Nothing here makes HTML from it.
const D = JSON.parse(document.getElementById('data').textContent);
const $ = id => document.getElementById(id);

function el(name, given = {}, ...inside) {
  const e = document.createElement(name);
  for (const [k, v] of Object.entries(given)) k in e && k !== 'style' ? e[k] = v : e.setAttribute(k, v);
  e.append(...inside);
  return e;
}

// ---- devices

const COUNT = D.levels.reduce((n, l) => n * l.count, 1);
const DEVICE = D.levels.at(-1).name;
const step = k => D.levels.slice(k + 1).reduce((n, l) => n * l.count, 1);
const place = (d, k) => Math.floor(d / step(k)) % D.levels[k].count;

function ranges(all) {
  const out = [];
  for (const n of [...all].sort((a, b) => a - b)) {
    const last = out.at(-1);
    if (last && last[1] === n - 1) last[1] = n; else out.push([n, n]);
  }
  return out.map(([a, b]) => a === b ? `${a}` : `${a}–${b}`).join(', ');
}

/** `node 0 · all 4 chips` */
function called(devices) {
  if (devices.length === COUNT && COUNT > 1) return `all ${COUNT} ${DEVICE}s, the same`;
  const sets = D.levels.map((_, k) => new Set(devices.map(d => place(d, k))));
  if (sets.reduce((n, s) => n * s.size, 1) !== devices.length) return `${DEVICE}s ${ranges(devices)}`;
  return sets.map((s, k) => {
    const l = D.levels[k];
    return s.size === l.count && l.count > 1 ? `all ${l.count} ${l.name}s` : `${l.name} ${ranges(s)}`;
  }).join(' · ');
}

// ---- clocks

const clocks = D.clocks.map(c => ({ ...c }));
if (D.measured) {
  const m = JSON.parse(D.measured.json), at = new Map(D.lines.map((l, i) => [l.at, i])), spans = D.lines.map(() => []);
  for (const r of m.instructions) {
    if (at.has(r.instruction) && r.middle_run_us) spans[at.get(r.instruction)].push([r.middle_run_us[0] / 1e6, r.middle_run_us[1] / 1e6, [r.device]]);
  }
  clocks.push({ id: 'measured', overlap: true, hidden: null, spans, runs: m.runs, warning: m.warning });
}
for (const c of clocks) {
  c.total = Math.max(1e-12, ...c.spans.flat().map(s => s[1]));
  const said = { order: 'order only', measured: 'measured' }[c.id] ?? (c.overlap ? 'estimate' : 'estimate, one line at a time');
  c.name = said;
  // devices that do the same at the same time are one row
  const like = Array.from({ length: COUNT }, () => []);
  c.spans.forEach((all, i) => all.forEach((s, g) => s[2].forEach(d => like[d].push(i, g))));
  const rows = new Map();
  like.forEach((l, d) => { const key = l.join(); rows.has(key) ? rows.get(key).push(d) : rows.set(key, [d]); });
  c.rows = [...rows.values()].map(devices => row(c, devices));
}

/** What some devices do: their lanes, each with its lines in the order of time. */
function row(c, devices) {
  const lanes = new Map(), when = new Map();
  c.spans.forEach((all, i) => {
    const s = all.find(s => s[2].includes(devices[0]));
    if (!s) return;
    when.set(i, [s[0], s[1]]);
    const lane = D.lines[i].lane;
    if (!lanes.has(lane)) lanes.set(lane, []);
    lanes.get(lane).push({ i, a: s[0], b: s[1] });
  });
  const order = [DEVICE, ...D.levels.map(l => l.link).reverse()];
  const rank = l => { const k = order.indexOf(l); return k < 0 ? order.length : k; };
  const all = [...lanes].sort((x, y) => rank(x[0]) - rank(y[0])).map(([name, spans]) => {
    spans.sort((x, y) => x.a - y.a || x.b - y.b);
    let busy = 0, end = 0;
    for (const s of spans) { busy += Math.max(0, s.b - Math.max(s.a, end)); end = Math.max(end, s.b); }
    return { name, spans, busy, shown: spans.filter(s => s.b > s.a) };
  }).filter(l => l.shown.length || l.name === DEVICE);
  const r = { devices, lanes: all, when, layers: [], strip: [] };
  const layers = new Map();
  for (const [i, [a, b]] of when) {
    const l = D.lines[i];
    if (l.layer === null || l.does === 'comm' && l.op === 'send') continue;
    if (!layers.has(l.layer)) layers.set(l.layer, [Infinity, 0]);
    if (b > a) { const x = layers.get(l.layer); x[0] = Math.min(x[0], a); x[1] = Math.max(x[1], b); }
  }
  r.layers = [...layers.keys()].sort((a, b) => a - b);
  const strip = [...layers].filter(([, x]) => x[1] > x[0]).map(([n, [a, b]]) => ({ n, a, b })).sort((x, y) => x.a - y.a);
  if (strip.every((x, k) => !k || x.a >= strip[k - 1].b - 1e-9 * c.total)) r.strip = strip;
  return r;
}

/** Why a line does not begin earlier: the line that it waits for on this device, if that ends when it begins. */
function waitsFor(r, i) {
  let last = null;
  for (const a of D.lines[i].after) if (r.when.has(a) && (last === null || r.when.get(a)[1] > r.when.get(last)[1])) last = a;
  return last;
}

// ---- words

function time(c, t) {
  if (c.id === 'order') return `step ${Math.min(c.total, Math.floor(t + 1e-9) + 1)}`;
  const [unit, name] = c.total >= 1 ? [1, 's'] : c.total >= 1e-3 ? [1e3, 'ms'] : [1e6, 'µs'];
  const x = t * unit;
  return `${x.toFixed(x >= 100 ? 1 : x >= 1 ? 2 : 3)} ${name}`;
}
const took = (c, s) => c.id === 'order' ? (s ? `${s} step${s > 1 ? 's' : ''}` : 'no step') : time(c, s);
const percent = x => x < 1e-6 ? '0 %' : x < 0.0005 ? '<0.1 %' : x < 0.0995 ? `${(x * 100).toFixed(1)} %` : `${Math.round(x * 100)} %`;
function size(n) {
  for (const [unit, name] of [[2 ** 30, 'GiB'], [2 ** 20, 'MiB'], [2 ** 10, 'KiB']]) if (n >= unit) return `${+(n / unit).toFixed(1)} ${name}`;
  return `${n} B`;
}

// ---- state

const some = key => new Set(D.lines.map(l => l[key]).filter(x => x !== null));
const COLOURS = { piece: [`piece of ${D.along}`, some('piece')], layer: ['layer', some('layer')], kind: ['kind of work', new Set(['a', 'b'])] };
const S = {
  clock: clocks.findIndex(c => c.id === 'estimate') < 0 ? 0 : clocks.findIndex(c => c.id === 'estimate'),
  other: -1,
  colour: Object.keys(COLOURS).find(k => COLOURS[k][1].size > 1),
  from: 0, to: 1, now: 0,
  // the line that was clicked in the timeline, and its row
  line: null, row: 0,
  // the value whose details are open, and the line that they are about
  open: null, about: null,
  // whether every device has a card, and the cards of which what was loaded is shown
  each: COUNT <= 4, shelf: new Set(), speed: 1,
};
const clock = () => clocks[S.clock];

function colour(l) {
  if (l.does === 'load') return ['var(--none)', '#fff'];
  const key = S.colour === 'kind' ? (l.does === 'comm' ? 1 : 0) : l[S.colour];
  if (key === null) return ['var(--none)', '#fff'];
  if (S.colour !== 'kind' && Math.max(...COLOURS[S.colour][1]) > 7) return key % 2 ? ['var(--odd)', '#0b0b0b'] : ['var(--even)', '#fff'];
  return [`var(--c${key})`, [1, 2, 3].includes(key) ? '#0b0b0b' : '#fff'];
}

/** Goes to a line: to the middle of its time. */
function choose(i, r) {
  S.line = i;
  const c = clock();
  if (r === undefined && !c.rows[S.row]?.when.has(i) || r !== undefined) S.row = r ?? Math.max(0, c.rows.findIndex(x => x.when.has(i)));
  const [a, b] = c.rows[S.row]?.when.get(i) ?? [0, 0];
  S.now = a + (b - a) / 2;
  const [x, y] = [S.from * c.total, S.to * c.total];
  if (S.now < x || S.now > y) { const w = S.to - S.from; look(S.now / c.total - w / 2, S.now / c.total + w / 2); }
  draw();
}

/** Opens the details of a value, about the line that does something with it now, or else the one that made it. */
function open(k) {
  const c = clock(), now = c.rows.flatMap(r => current(r)).find(i => D.lines[i].reads.includes(k) || D.lines[i].makes.includes(k));
  const was = S.open === null;
  S.open = k;
  S.about = now ?? MADE.get(k);
  details();
  // the cards are narrower beside it
  if (was) layout(); else moment();
}
function shut() { S.open = null; details(); layout(); }

function look(a, b) {
  const w = Math.min(1, Math.max(b - a, 1e-6));
  S.from = Math.min(Math.max(0, a), 1 - w);
  S.to = S.from + w;
}
/** Moves the time by `by` of what is drawn. What is drawn moves with it, so that the moment stays where it is on the screen, as long as there is
 * more of the time on that side. */
function glide(by) {
  const c = clock(), w = S.to - S.from, d = by * w, now = Math.min(S.to, Math.max(S.from, S.now / c.total));
  S.now = Math.min(1, Math.max(0, now + d)) * c.total;
  if (w >= 1) return move();
  look(S.from + d, S.to + d);
  times();
}
function zoom(by, at = (S.from + S.to) / 2) { look(at - (at - S.from) * by, at + (S.to - at) * by); draw(); }

// ---- time

const LANE = 19, BAR = 15, TOP = 26;
const gutter = width => width < 640 ? 74 : 124;

function plot(c, main) {
  const box = el('div', { className: 'plot' });
  $('plots').append(box);
  box.append(said(c));
  const W = Math.max(300, box.clientWidth), narrow = W < 640, L = gutter(W), R = 46;
  const heights = c.rows.map(r => 20 + (r.strip.length > 1 ? 15 : 0) + r.lanes.length * LANE + 8);
  const H = TOP + heights.reduce((a, b) => a + b, 0);
  const svg = shape(box, 'svg', { viewBox: `0 0 ${W} ${H}`, height: H, tabindex: 0, role: 'group', 'aria-label': `Time, ${c.name}. The left and right arrow keys move the time.` });
  const id = main ? 'wait' : 'wait2';
  const pattern = shape(shape(svg, 'defs'), 'pattern', { id, width: 5, height: 5, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' });
  shape(pattern, 'line', { x1: 0, y1: 0, x2: 0, y2: 5, stroke: 'var(--wait)', 'stroke-width': 1.4 });
  const t0 = S.from * c.total, t1 = S.to * c.total, scale = (W - L - R) / (t1 - t0);
  const x = t => L + (t - t0) * scale, cut = v => Math.min(W - R, Math.max(L, v));
  ticks(svg, c, t0, t1, x, H);
  let y = TOP, thin = 0;
  const spots = new Map();
  c.rows.forEach((r, n) => {
    shape(svg, 'text', { x: 0, y: y + 13, class: 'row' }, called(r.devices));
    y += 20;
    if (r.strip.length > 1) {
      for (const s of r.strip) {
        const [a, b] = [cut(x(s.a)), cut(x(s.b))];
        if (b - a < 0.5) continue;
        const e = shape(svg, 'rect', { x: a, y, width: Math.max(1, b - a - 1.5), height: 12, rx: 2, class: 'strip' });
        e.addEventListener('click', () => { const w = (s.b - s.a) * 0.04; look((s.a - w) / c.total, (s.b + w) / c.total); draw(); });
        hover(e, () => [`layer ${s.n}`, `${time(c, s.a)} to ${time(c, s.b)}. Click to zoom in.`]);
        const word = b - a > 48 ? `layer ${s.n}` : b - a > 15 ? `${s.n}` : '';
        if (word) shape(svg, 'text', { x: (a + b) / 2, y: y + 9.5, 'text-anchor': 'middle', class: 'in', 'font-size': 10 }, word);
      }
      if (!narrow) shape(svg, 'text', { x: 12, y: y + 10 }, 'layers');
      y += 15;
    }
    for (const lane of r.lanes) {
      shape(svg, 'line', { x1: L, x2: W - R, y1: y + BAR + 1.5, y2: y + BAR + 1.5, class: 'grid' });
      shape(svg, 'text', { x: 12, y: y + 11.5 }, lane.name);
      shape(svg, 'text', { x: W, y: y + 11.5, 'text-anchor': 'end' }, percent(lane.busy / c.total));
      if (lane.name === DEVICE && c.overlap) waiting(svg, c, r, lane, { x, y, cut, id });
      thin += bars(svg, c, r, n, lane, { x, y, cut, spots });
      y += LANE;
    }
    y += 8;
  });
  if (spots.has(`${S.row} ${S.line}`) || !main) marks(svg, c, spots, main);
  if (main) cursor(svg, c, { x, H, L, R, W, t0, t1 });
  return thin;
}

function said(c) {
  const p = el('p', { className: 'said' });
  const from = {
    order: `Only the order is known. Every line takes one step, so the width of a bar is not a time. With the speeds of the devices (--constants) there are times.`,
    measured: `Measured: one run of ${c.runs}, on the CPU and the loopback network of one computer. Not the times of the hardware in the topology.`,
  }[c.id] ?? `Estimate, counted from the speeds in ${c.speeds}. Nobody measured it. Loading takes no time.` + (c.hidden === null ? '' : ` ${percent(c.hidden)} of the communication is hidden behind computing.`) + (c.overlap ? '' : ' Every device does one line after the other.');
  p.append(el('b', {}, c.id === 'order' ? `${c.total} steps` : time(c, c.total)), el('span', { className: 'from' }, from));
  return p;
}

function ticks(svg, c, t0, t1, x, H) {
  const rough = (t1 - t0) / 7, ten = 10 ** Math.floor(Math.log10(rough));
  let each = [1, 2, 5, 10].map(k => k * ten).find(k => k >= rough);
  if (c.id === 'order') each = Math.max(1, Math.round(each));
  for (let k = Math.ceil(t0 / each); k * each <= t1 * (1 + 1e-9); k++) {
    shape(svg, 'line', { x1: x(k * each), x2: x(k * each), y1: TOP - 6, y2: H, class: 'grid' });
    shape(svg, 'text', { x: x(k * each), y: 12, 'text-anchor': 'middle' }, short(c, k * each, each));
  }
}
function short(c, t, each) {
  if (c.id === 'order') return `${Math.round(t)}`;
  const [unit, name] = c.total >= 1 ? [1, 's'] : c.total >= 1e-3 ? [1e3, 'ms'] : [1e6, 'µs'];
  return `${(t * unit).toFixed(Math.max(0, Math.ceil(-Math.log10(each * unit) - 1e-9)))}${t === 0 ? ` ${name}` : ''}`;
}

/** The gaps in which a device computes nothing, each with the line that it waits for. */
function waiting(svg, c, r, lane, { x, y, cut, id }) {
  let end = 0;
  for (const s of lane.shown) {
    const [a, b] = [cut(x(end)), cut(x(s.a))];
    if (s.a > end && b - a > 3) {
      const on = waitsFor(r, s.i);
      const e = shape(svg, 'rect', { x: a + 1, y: y + 2, width: b - a - 2, height: BAR - 4, fill: `url(#${id})`, stroke: 'var(--wait)', 'stroke-width': 0.7 });
      const words = on === null ? 'waits' : `waits for ${D.lines[on].at}`;
      hover(e, () => [words, `${took(c, s.a - end)} until ${D.lines[s.i].at} can begin`]);
      if (on !== null) e.addEventListener('click', () => choose(on, c === clock() ? c.rows.indexOf(r) : undefined));
      if (on !== null && b - a > words.length * 6.3 + 14) {
        shape(svg, 'rect', { x: (a + b) / 2 - words.length * 3.1 - 3, y: y + 1, width: words.length * 6.2 + 6, height: BAR - 2, fill: 'var(--surface)', 'pointer-events': 'none' });
        shape(svg, 'text', { x: (a + b) / 2, y: y + 11.5, 'text-anchor': 'middle', class: 'in' }, words);
      }
    }
    end = Math.max(end, s.b);
  }
}

/** Lines that are too narrow are drawn together with their neighbours of the same colour. The result is how many that are. */
function bars(svg, c, r, n, lane, { x, y, cut, spots }) {
  let thin = 0, group = null;
  const flush = (free = Infinity) => {
    if (!group) return;
    const g = group; group = null;
    const w = Math.max(1.5, g.b - g.a);
    const e = shape(svg, 'rect', { x: g.a, y, width: w, height: BAR, rx: Math.min(3, w / 3), fill: g.fill, class: 'bar' });
    if (g.all.length === 1) {
      const { i, a, b } = g.all[0], l = D.lines[i];
      hover(e, () => [`${l.op}  ${took(c, b - a)}`, `${l.at}, ${c.id === 'order' ? time(c, a) : `${time(c, a)} to ${time(c, b)}`}`, ...about(l)]);
      e.addEventListener('click', ev => { if (c === clock()) choose(i, n); else choose(i); ev.stopPropagation(); });
      const number = S.colour === 'kind' || l[S.colour] === null ? '' : `${l[S.colour]}`;
      const talks = l.does === 'comm', full = [number, l.op].filter(Boolean).join(' '), first = talks ? 15 : 0;
      const word = w > full.length * 6.4 + 8 + first ? full : w > number.length * 6.5 + 6 + first ? number : '';
      if (word) shape(svg, 'text', { x: g.a + 5 + first, y: y + 11.5, class: 'in', style: `fill:${g.ink}` }, word);
      // the sign stands in the bar, or behind it if the bar is short and there is room
      if (talks && w >= 14) signed(svg, l.op, g.a + (word ? 4 : (w - 11) / 2), y + 2.2, g.ink, 0.9);
      else if (talks && free > g.b + 14) signed(svg, l.op, g.a + w + 2, y + 3, 'var(--soft)', 0.75);
    } else {
      const last = g.all.at(-1);
      hover(e, () => [`${g.all.length} lines  ${took(c, last.b - g.all[0].a)}`, `${D.lines[g.all[0].i].at} to ${D.lines[last.i].at}, too short to be drawn one by one. Click to zoom in.`]);
      e.addEventListener('click', () => { const m = (last.b - g.all[0].a) * 0.1; look((g.all[0].a - m) / c.total, (last.b + m) / c.total); draw(); });
    }
  };
  for (const s of lane.shown) {
    const [p, q] = [x(s.a), x(s.b)];
    spots.set(`${n} ${s.i}`, { a: p, b: q, y });
    if (cut(q) - cut(p) <= 0 && (q < cut(q) || p > cut(p) || cut(p) !== p)) continue;
    const [a, b] = [cut(p), cut(q)], [fill, ink] = colour(D.lines[s.i]);
    const small = q - p < 3;
    if (q - p < 1) thin++;
    if (group && small && group.small && group.fill === fill && a - group.b < 1.5) { group.b = Math.max(group.b, b); group.all.push(s); continue; }
    flush(a);
    group = { a, b: small ? b : b - 1.2, fill, ink, small, all: [s] };
  }
  flush();
  return thin;
}

function about(l) {
  const out = [];
  if (l.layer !== null || l.piece !== null) out.push([l.layer !== null && `layer ${l.layer}`, l.piece !== null && `piece ${l.piece}`].filter(Boolean).join(', '));
  out.push(l.does === 'comm' ? moved(l) : `makes ${size(l.bytes)} on each ${DEVICE}`);
  return out;
}

/** The chosen line, and what it waits for. */
function marks(plot, c, spots, main) {
  if (S.line === null) return;
  const svg = shape(plot, 'g', main ? { id: 'marks' } : {});
  const rows = main ? [S.row] : c.rows.map((_, k) => k);
  c.rows.forEach((_, n) => {
    const s = spots.get(`${n} ${S.line}`);
    if (!s || s.b < 0) return;
    const width = plot.viewBox.baseVal.width, [L, R] = [gutter(width), width - 46];
    if (s.b < L || s.a > R) return;
    const [a, b] = [Math.max(L, s.a), Math.min(R, s.b)];
    shape(svg, 'rect', { x: a - 1.5, y: s.y - 1.5, width: Math.max(3, b - a + 1.8), height: BAR + 3, rx: 4, class: 'chosen' });
    if (!rows.includes(n) || s.a < L) return;
    for (const p of D.lines[S.line].after) {
      const from = spots.get(`${n} ${p}`);
      if (!from || from.b < L) continue;
      const [y1, y2] = [from.y + BAR / 2, s.y + BAR / 2], bend = Math.max(10, Math.min(60, (s.a - from.b) / 2));
      if (y1 === y2 && s.a - from.b < 6) continue;
      shape(svg, 'path', { d: y1 === y2 ? `M${from.b} ${y1 - BAR / 2} q${(s.a - from.b) / 2} -14 ${s.a - from.b} 0` : `M${from.b} ${y1} C${from.b + bend} ${y1} ${s.a - bend} ${y2} ${s.a} ${y2}`, class: 'after' });
      shape(svg, 'circle', { cx: from.b, cy: y1 === y2 ? y1 - BAR / 2 : y1, r: 2.5, fill: 'var(--mark)' });
    }
  });
}

function cursor(svg, c, { x, H, L, R, W, t0, t1 }) {
  const g = shape(svg, 'g', { id: 'cursor' });
  const line = shape(g, 'line', { y1: 18, y2: H, class: 'now' });
  const back = shape(g, 'rect', { y: 1, height: 17, rx: 3, class: 'head' }), word = shape(g, 'text', { y: 13, 'text-anchor': 'middle', class: 'headtext' });
  const area = shape(svg, 'rect', { x: L, y: 0, width: W - L - R, height: TOP - 4, class: 'axis' });
  const put = () => {
    const at = x(S.now), inside = at >= L - 0.5 && at <= W - R + 0.5, says = time(c, S.now), w = says.length * 6.2 + 12;
    g.setAttribute('visibility', inside ? 'visible' : 'hidden');
    line.setAttribute('x1', at); line.setAttribute('x2', at);
    const mid = Math.min(W - w / 2, Math.max(w / 2, at));
    back.setAttribute('x', mid - w / 2); back.setAttribute('width', w);
    word.setAttribute('x', mid); word.textContent = says;
  };
  put();
  move = () => { put(); chosen(); moment(); };
  const to = ev => {
    const r = svg.getBoundingClientRect(), at = (ev.clientX - r.left) * W / r.width;
    S.now = Math.min(t1, Math.max(t0, t0 + (at - L) / (W - L - R) * (t1 - t0)));
    move();
  };
  area.addEventListener('pointerdown', ev => { area.setPointerCapture(ev.pointerId); to(ev); area.onpointermove = to; });
  area.addEventListener('pointerup', () => { area.onpointermove = null; });
  svg.addEventListener('click', ev => { if (ev.target === svg) to(ev); });
  svg.addEventListener('wheel', ev => {
    const side = ev.shiftKey && !ev.deltaX ? ev.deltaY : ev.deltaX;
    if (!ev.ctrlKey) {
      if (Math.abs(side) <= Math.abs(ev.deltaY) && !ev.shiftKey) return;
      ev.preventDefault();
      return glide(side * [1, 16, W][ev.deltaMode] / (W - L - R));
    }
    ev.preventDefault();
    const r = svg.getBoundingClientRect(), at = ((ev.clientX - r.left) * W / r.width - L) / (W - L - R);
    zoom(ev.deltaY > 0 ? 1.25 : 0.8, S.from + Math.min(1, Math.max(0, at)) * (S.to - S.from));
  }, { passive: false });
}
let move = () => {};
/** The frame around a line that was clicked goes away when the time is another one. */
function chosen() {
  if (S.line === null) return;
  const at = clock().rows[S.row]?.when.get(S.line);
  if (at && S.now >= at[0] && S.now <= at[1]) return;
  S.line = null;
  $('marks')?.remove();
}

function tip(ev, [first, ...rest]) {
  const box = $('tip');
  box.replaceChildren(el('b', {}, first), ...rest.map(r => el('div', {}, r)));
  box.hidden = false;
  const w = box.offsetWidth, h = box.offsetHeight;
  box.style.left = `${Math.max(4, Math.min(innerWidth - w - 8, ev.clientX + 14))}px`;
  box.style.top = `${ev.clientY + 18 + h > innerHeight ? ev.clientY - h - 10 : ev.clientY + 18}px`;
}
function hover(e, words) {
  e.addEventListener('pointermove', ev => tip(ev, words()));
  e.addEventListener('pointerleave', () => { $('tip').hidden = true; });
}

// ---- the details of a value

/** Which devices have which piece of a value. */
function holders(k) {
  const c = clock(), v = D.values[k], maker = MADE.get(k), l = D.lines[S.about], teams = teamsOf(l);
  const own = d => shareOf(d, k);
  /** What some devices have together, drawn in the whole value. */
  const share = (devices, most, high, labels) => {
    const all = [...new Set(devices.map(own).filter(Boolean))], parts = all.filter(h => h.part);
    return picture(v, all.filter((h, k) => all.findIndex(x => String(x.cells) === String(h.cells)) === k), {
      most, high, labels, never: !all.length, fill: colour(D.lines[maker])[0], sheets: parts.length ? { of: parts[0].part[1], own: parts.flatMap(added) } : null,
    });
  };
  const level = (k, first) => {
    const l = D.levels[k], last = k === D.levels.length - 1;
    const inside = el('div', { className: `inside ${last ? 'chips' : 'boxes'}` });
    if (!last) for (let n = 0; n < l.count; n++) inside.append(group(k + 1, first + n * step(k), `${l.name} ${n}`));
    else for (const same of alike(c, first, l.count, v, teams)) inside.append(holder(same, v, own(same[0]), share(same, 90, 44, false).svg, teams));
    return inside;
  };
  const group = (k, first, name) => {
    const l = D.levels[k], many = l.count * step(k), devices = Array.from({ length: many }, (_, n) => first + n);
    const one = teams.length && teams.some(t => t.length === many && t.every(d => devices.includes(d)));
    const box = el('div', { className: `box${one ? ' team' : ''}` }, el('div', { className: 'title' }, name, one ? el('span', { className: 'tag' }, 'one group') : ''));
    {
      const p = share(devices, k ? 120 : 170, k ? 52 : 72, true);
      box.append(el('div', { className: 'share' }, p.svg, el('div', { className: 'has' }, ...together(v, devices.map(own).filter(Boolean), k === 0, p))));
    }
    box.append(level(k, first));
    return box;
  };
  return group(0, 0, D.top ?? 'all');
}

/** Which parts of a sum are in what a device has. */
const added = h => h.sum ?? [h.part[0]];
// a sum that is made in several stages: after the first one, a device has the parts of its whole group
for (const l of D.lines) {
  const own = (k, d) => D.values[k].has.find(h => h.devices.includes(d));
  for (const h of l.makes.flatMap(k => D.values[k].has)) {
    const d = h.devices[0], from = l.reads.map(k => own(k, d)).find(x => x?.part && x.part[1] === h.part?.[1]);
    if (!from) continue;
    const team = l.does === 'comm' && /\bop=/.test(l.text) ? teamsOf(l).find(t => t.includes(d)) ?? [d] : [d];
    h.sum = [...new Set(team.map(x => own(l.reads[0], x) ?? from).filter(x => x.part).flatMap(added))].sort((p, q) => p - q);
  }
}

/** The number of a device, by the levels at which the devices of a group differ: `chip 2`. */
const within = (team, d) => D.levels.map((x, k) => [x, k]).filter(([, k]) => new Set(team.map(d => place(d, k))).size > 1).map(([x, k]) => `${x.name} ${place(d, k)}`).join(' ') || `${DEVICE} ${place(d, D.levels.length - 1)}`;

/** Who gives how much to whom. */
function moved(l) {
  const teams = teamsOf(l), team = teams[0], own = (k, d) => D.values[k].has.find(h => h.devices.includes(d));
  const give = team.filter(d => own(l.reads[0], d)), get = team.filter(d => own(l.makes[0], d));
  if (give.length === team.length) return `${size(l.bytes)} from each ${DEVICE}, ${l.group} ${DEVICE}s together`;
  const to = get.length === 1 ? within(team, get[0]) : `each of ${get.length} ${DEVICE}s`, one = size(own(l.makes[0], get[0])?.bytes ?? 0);
  const from = `${size(l.bytes)} from ${give.map(d => within(team, d)).join(', ')}`;
  return `${from}${one === size(l.bytes) ? '' : `, ${one}`} to ${to}${teams.length > 1 ? `, in each of ${teams.length} groups` : ''}`;
}

/** The groups of devices that do a line together. */
function teamsOf(l) {
  return l.does === 'comm' ? Array.from({ length: l.devices.length / l.group }, (_, k) => l.devices.slice(k * l.group, (k + 1) * l.group)) : [];
}

/** `ffn 4096 of 8192`, for every axis; of a cut axis the whole one is named. */
function sizes(v, cells) {
  return v.axes.map((a, k) => {
    const n = cells[k][1] - cells[k][0], whole = wholeOf(a);
    const most = `${a.bound ? '≤ ' : ''}${whole}`;
    return `${nameOf(a)} ${n === whole ? most : `${n} of ${most}`}`;
  }).join(' × ') || 'one number';
}

/** What a level has of a value, in words. `whole` is for the outermost one. */
function together(v, has, whole, p) {
  if (whole) {
    const what = v.axes.map(a => `${nameOf(a)} ${a.bound ? '≤ ' : ''}${a.window ? `${a.size} of ${a.window[2]}` : a.size ?? '?'}${a.actual !== null && a.actual < a.size ? ` (${a.actual} and padding)` : ''}`).join(' × ') || 'one number';
    const notes = [];
    if (p.rest.length) notes.push(`not drawn: ${p.rest.map(a => `× ${a.name} ${a.size}`).join(' ')}`);
    if (p.deep) notes.push(`into the page: ${nameOf(p.deep)} ${wholeOf(p.deep)}`);
    if (!p.exact) notes.push('some sides are drawn longer than in proportion');
    return [el('b', {}, 'the value'), el('div', {}, `${what}${v.bytes === null ? '' : `, ${size(v.bytes)}`}`), ...notes.map(n => el('div', { className: 'quiet' }, n))];
  }
  if (!has.length) return ['never has it'];
  const cells = v.axes.map((_, k) => [Math.min(...has.map(h => h.cells[k][0])), Math.max(...has.map(h => h.cells[k][1]))]);
  const parts = new Set(has.filter(h => h.part).flatMap(added)), of = has[0].part?.[1], pieces = new Set(has.map(h => String(h.cells))).size;
  const all = cells.every(([a, b], k) => b - a === v.axes[k].size);
  return [el('div', {}, all ? (v.axes.some(a => a.window) ? 'has all of this piece' : 'has all of it') : `has ${sizes(v, cells)}`), el('div', {}, [pieces > 1 && `in ${pieces} pieces`, parts.size && `as ${parts.size} of ${of} parts of a sum`, `${size(has[0].bytes)} on each ${DEVICE}`].filter(Boolean).join(', '))];
}

/** Devices next to each other that have the same and always do the same are one card. */
function alike(c, first, count, v, teams) {
  // groups that are not next to each other have a number on their devices
  const team = d => teams.length > 1 ? teams.findIndex(t => t.includes(d)) : 0;
  const key = d => `${c.rows.findIndex(r => r.devices.includes(d))} ${v ? v.has.findIndex(h => h.devices.includes(d)) : ''} ${team(d)}`, out = new Map();
  for (let d = first; d < first + count; d++) out.has(key(d)) ? out.get(key(d)).push(d) : out.set(key(d), [d]);
  return [...out.values()];
}

function holder(devices, v, has, drawing, teams) {
  const d = devices[0], many = devices.length > 1, team = teams.findIndex(t => t.includes(d));
  // a group that is all of a node has its border already
  const boxed = team >= 0 && teams[team].every((x, k, all) => !k || x === all[k - 1] + 1) && D.levels.some((l, k) => l.count * step(k) === teams[team].length);
  const card = el('div', { className: 'chip' }, el('b', {}, `${DEVICE}${many ? 's' : ''} ${ranges(devices.map(d => place(d, D.levels.length - 1)))}${many ? ', the same' : ''}`));
  if (team >= 0 && !boxed && teams.length > 1) card.append(el('span', { className: 'tag' }, `group ${team + 1} of ${teams.length}`));
  card.append(el('div', { className: 'drawing' }, drawing), el('div', { className: 'has' }, ...words(v, has).map(w => el('div', {}, w))));
  return card;
}

/** What one device has. */
function words(v, has) {
  if (!has) return ['never has it'];
  const pieces = v.axes.map((a, k) => a.over.length ? `${a.name} ${has.cells[k][0]}–${has.cells[k][1] - 1}` : '').filter(Boolean);
  const out = [sizes(v, has.cells)];
  if (pieces.length) out.push(`the cells ${pieces.join(', ')}`);
  if (has.part) out.push(added(has).length > 1 ? `parts ${ranges(added(has).map(k => k + 1))} of ${has.part[1]} of a sum, added` : `part ${has.part[0] + 1} of ${has.part[1]} of a sum`);
  out.push(size(has.bytes));
  return out;
}

// ---- what a line does with the shapes

/** Which piece of an axis that is divided over these digits a device has. */
function piece(d, over) {
  return over.reduce(([k, of], name) => { const [step, count] = D.digits[name]; return [k * count + Math.floor(d / step) % count, of * count]; }, [0, 1]);
}
function readBy(d, [value, axes]) {
  const v = D.values[value];
  if (!axes.length) return v.has.find(h => h.devices.includes(d))?.cells ?? v.axes.map(a => [0, a.size ?? 1]);
  return v.axes.map(a => {
    const [k, of] = piece(d, axes.find(x => x[0] === a.name)?.[1] ?? []), each = (a.size ?? 1) / of;
    return [k * each, (k + 1) * each];
  });
}

/** The shapes that a line reads and makes on one device. */
function calculation(l, d) {
  const fill = colour(l)[0], box = el('div', { className: 'figure' });
  const reads = (l.operands.length ? l.operands : l.reads.map(k => [k, []])).map(o => ({ v: D.values[o[0]], cells: readBy(d, o) }));
  const makes = l.makes.map(k => ({ v: D.values[k], cells: D.values[k].has.find(h => h.devices.includes(d))?.cells })).filter(m => m.cells);
  if (!makes.length) return null;
  const made = new Set(makes.flatMap(m => m.v.axes.map(a => a.name)));
  const gone = [...new Set(reads.flatMap(r => r.v.axes.map(a => a.name)))].filter(n => !made.has(n));
  const product = reads.length === 2 && makes.length === 1 && gone.length && gone.every(n => reads.every(r => r.v.axes.some(a => a.name === n)));
  if (product) box.append(corner(reads, makes[0], gone, fill));
  else {
    const row = el('div', { className: 'row' }), shown = reads.slice(0, 5);
    const all = [...shown, ...makes].flatMap(r => r.v.axes.map(wholeOf)), big = Math.max(1, ...all);
    const one = r => el('div', { className: 'one' }, picture(r.v, [{ cells: r.cells }], { fill, most: Math.max(26, 104 * Math.max(...r.v.axes.map(wholeOf), 1) / big), high: 58, labels: true }).svg, el('code', {}, r.v.name));
    shown.forEach((r, k) => row.append(k ? el('span', { className: 'between' }, ',') : '', one(r)));
    if (reads.length > 5) row.append(el('span', { className: 'between' }, `and ${reads.length - 5} more`));
    row.append(el('span', { className: 'between' }, reads.length ? `${l.op} →` : `${l.op}:`), ...makes.map(one));
    box.append(row);
    if (gone.length && l.op !== 'cut' && l.op !== 'join' && l.op !== 'rename') box.append(el('p', { className: 'quiet' }, `${gone.join(', ')}: not in the result`));
  }
  const list = el('table', { className: 'shapes' });
  const line = (what, r) => list.append(el('tr', {}, el('td', { className: 'quiet' }, what), el('td', {}, el('code', {}, r.v.name)), el('td', {}, sizes(r.v, r.cells))));
  reads.slice(0, 8).forEach(r => line('reads', r));
  makes.forEach(r => line('makes', r));
  box.append(list);
  return box;
}

/** A product: the first value at the left of the result, the second above it, so that equal axes stand along each other and the axis that disappears meets at the corner. */
function corner([a, b], c, gone, fill) {
  const find = (r, n) => r.v.axes.findIndex(x => x.name === n), has = (r, n) => find(r, n) >= 0;
  const sized = (r, n) => wholeOf(r.v.axes[find(r, n)]);
  const largest = (r, names) => [...names].sort((x, y) => sized(r, y) - sized(r, x))[0] ?? null;
  const names = r => r.v.axes.map(x => x.name);
  const down = largest(a, names(a).filter(n => has(c, n) && !has(b, n))), across = largest(b, names(b).filter(n => has(c, n) && !has(a, n))), inner = largest(a, gone);
  const each = names(c).filter(n => n !== down && n !== across), more = gone.filter(n => n !== inner);
  const s = [down && sized(a, down), sized(a, inner), across && sized(b, across)].map(n => n || 1);
  const scale = Math.min(270 / (s[1] + s[2]), 190 / (s[0] + s[1])), least = [down, inner, across].map((n, k) => { const r = k === 2 ? b : a; return n ? room(r.v.axes[find(r, n)], 14) : 14; }), [D0, I, A] = s.map((n, k) => Math.max(least[k], n * scale));
  const exact = s.every((n, k) => n * scale >= least[k]), gap = 9, left = down ? 8 + 6.4 * `${label(a, down)}`.length : 4, back = each.length ? 5 : 0, top = 18 + back;
  const x1 = left + I + gap, y1 = top + I + gap, W = Math.max(x1 + A + 14 + 6.4 * label(a, inner).length, 200), H = y1 + D0 + 20;
  const svg = document.createElementNS(SVG, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('width', W); svg.setAttribute('height', H); svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', `${a.v.name} times ${b.v.name} is ${c.v.name}; ${gone.join(', ')} is summed`);
  const block = (x, y, w, h, r, rows, columns, letter) => {
    for (let k = back ? 2 : 0; k > 0; k--) shape(svg, 'rect', { x: x + k * 2.5, y: y - k * 2.5, width: w, height: h, fill: 'var(--surface)', stroke: 'var(--edge)' });
    shape(svg, 'rect', { x, y, width: w, height: h, fill: 'var(--surface)', stroke: 'var(--soft)' });
    const part = (n, ownCells) => { if (!n) return [0, 1]; const k = find(r, n), ax = r.v.axes[k], first = ax.window?.[1] ?? 0; return (ownCells ? r.cells[k] : [0, ax.size ?? 1]).map(m => (first + m) / wholeOf(ax)); };
    const put = (own, given) => { const [p, q] = [part(columns, own), part(rows, own)]; shape(svg, 'rect', { x: x + p[0] * w, y: y + q[0] * h, width: (p[1] - p[0]) * w, height: (q[1] - q[0]) * h, fill, ...given }); };
    put(false, { 'fill-opacity': 0.15 });
    put(true, { 'fill-opacity': 0.8 });
    const text = shape(svg, 'text', { x: x + w / 2, y: y + h / 2 + 5, 'text-anchor': 'middle', class: 'letter' }, letter);
    text.append();
  };
  block(left, y1, I, D0, a, down, inner, 'A');
  block(x1, top, A, I, b, inner, across, 'B');
  block(x1, y1, A, D0, c, down, across, 'C');
  // the same line for the same axis: solid down, dots across, and dashes for the one that disappears
  const edge = (x, y, X, Y, dash) => shape(svg, 'line', { x1: x, y1: y, x2: X, y2: Y, stroke: 'var(--ink)', 'stroke-width': 2.5, 'stroke-dasharray': dash });
  if (down) { edge(left - 3, y1, left - 3, y1 + D0, 'none'); edge(x1 - 4, y1, x1 - 4, y1 + D0, 'none'); shape(svg, 'text', { x: left - 7, y: y1 + D0 / 2 + 4, 'text-anchor': 'end' }, label(a, down)); }
  if (across) { edge(x1, top - 4 - back, x1 + A, top - 4 - back, '1.5 3'); edge(x1, y1 - 4, x1 + A, y1 - 4, '1.5 3'); shape(svg, 'text', { x: x1 + A / 2, y: 9, 'text-anchor': 'middle' }, label(b, across)); }
  edge(left, y1 + D0 + 4, left + I, y1 + D0 + 4, '6 3'); edge(x1 + A + 4 + back, top, x1 + A + 4 + back, top + I, '6 3');
  shape(svg, 'text', { x: left, y: y1 + D0 + 17 }, label(a, inner));
  shape(svg, 'text', { x: x1 + A + 10 + back, y: top + I / 2 + 4 }, label(b, inner));
  const says = el('p', { className: 'quiet' }, `A · B = C. ${gone.join(', ')} (dashes) meets ${gone.join(', ')}, is summed, and is not in C.`);
  const size = n => { const r = has(a, n) ? a : b, k = find(r, n); return `${n} ${r.cells[k][1] - r.cells[k][0]}`; };
  if (each.length) says.append(` The same for each ${each.map(size).join(' × ')}.`);
  if (more.length) says.append(` Drawn is only ${inner} of them.`);
  if (!exact) says.append(' Some sides are drawn longer than in proportion.');
  return el('div', {}, svg, says);
}
const label = (r, n) => { const k = r.v.axes.findIndex(x => x.name === n), a = r.v.axes[k]; return `${nameOf(a)} ${wholeOf(a)}`; };

/** What every device of one group has before a communication and after it, and who gives what to whom. */
function exchange(l, d) {
  const teams = teamsOf(l), at = Math.max(0, teams.findIndex(t => t.includes(d))), team = teams[at], fill = colour(l)[0];
  const [before, after] = [D.values[l.reads[0]], D.values[l.makes[0]]], own = (v, d) => v.has.find(h => h.devices.includes(d));
  const shown = team.length > 8 ? [...team.slice(0, 7), team.at(-1)] : team, n = shown.length;
  const wide = Math.max(78, Math.min(130, 440 / n)), W = wide * n, most = wide - 20;
  // an axis that is in pieces before or after has room for them in both
  const rooms = {};
  for (const a of [...before.axes, ...after.axes]) rooms[nameOf(a)] = Math.max(rooms[nameOf(a)] ?? 0, room(a, 11));
  let exact = true;
  const draw = (v, d, mark) => {
    const h = own(v, d);
    const p = picture(v, h ? mark(h) : [], { most: Math.min(90, most), high: 46, rooms, fill, never: !h, sheets: h?.part ? { of: h.part[1], own: added(h) } : null });
    exact &&= p.exact;
    return p.svg;
  };
  // where the cells of a device come from: those who had some of them
  const meets = (p, q) => p.map(([a, b], k) => [Math.max(a, q[k][0]), Math.min(b, q[k][1])]);
  const comes = h => team.map((d, k) => ({ k, has: own(before, d) })).filter(x => x.has).map(x => ({ k: x.k, cells: before.axes.length === after.axes.length ? meets(h.cells, x.has.cells) : h.cells })).filter(x => x.cells.every(([a, b]) => b > a));
  const sum = /\bop=/.test(l.text);
  const top = shown.map(d => draw(before, d, h => [{ cells: h.cells, label: h.part ? '' : `${team.indexOf(d)}` }]));
  const low = shown.map(d => draw(after, d, h => {
    const from = comes(h);
    // pieces that lie next to each other have the number of the device that had them
    const apart = new Set(from.map(f => String(f.cells))).size === from.length;
    return !sum && apart && from.length ? from.map(f => ({ cells: f.cells, label: `${f.k}` })) : [{ cells: h.cells, label: sum ? '' : `${from[0]?.k ?? ''}` }];
  }));
  const high = list => Math.max(...list.map(s => +s.getAttribute('height')));
  const [h1, h2] = [high(top), high(low)], hub = 18 + h1 + 34, H = hub + 26 + 34 + h2 + 34;
  const svg = document.createElementNS(SVG, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('width', W); svg.setAttribute('height', H); svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', `${l.op}: ${n} devices before and after`);
  const middle = k => (k + 0.5) * wide, tall = 26, word = `${l.op}`, pill = word.length * 7.3 + 40;
  const flow = (x0, y0, x1, y1, head) => { shape(svg, 'path', { d: `M${x0} ${y0}C${x0} ${(y0 + y1) / 2} ${x1} ${(y0 + y1) / 2} ${x1} ${y1}`, class: 'flow' }); if (head) shape(svg, 'path', { d: `M${x1 - 4} ${y1 - 6}L${x1} ${y1}L${x1 + 4} ${y1 - 6}`, class: 'flow' }); };
  const into = k => W / 2 + (k - (n - 1) / 2) * Math.min(16, (pill - 24) / n);
  const put = (list, v, y, gives) => list.forEach((s, k) => {
    const d = shown[k], h = own(v, d), w = +s.getAttribute('width'), tallest = +s.getAttribute('height');
    s.setAttribute('x', middle(k) - w / 2); s.setAttribute('y', y + (gives ? h1 : 0) - (gives ? tallest : 0));
    svg.append(s);
    if (h && gives) flow(middle(k), y + h1 + 3, into(k), hub, false);
    if (h && !gives) flow(into(k), hub + tall, middle(k), y - 3, true);
  });
  shown.forEach((d, k) => shape(svg, 'text', { x: middle(k), y: 11, 'text-anchor': 'middle', class: 'row' }, within(team, d)));
  put(top, before, 17, true);
  put(low, after, hub + tall + 34, false);
  shape(svg, 'rect', { x: (W - pill) / 2, y: hub, width: pill, height: tall, rx: 13, fill: 'var(--ink)' });
  signed(svg, l.op, (W - pill) / 2 + 12, hub + 7, 'var(--surface)');
  shape(svg, 'text', { x: (W - pill) / 2 + 30, y: hub + 17.5, class: 'pill' }, word);
  shown.forEach((d, k) => { const h = own(after, d); shape(svg, 'text', { x: middle(k), y: hub + tall + 34 + h2 + 14, 'text-anchor': 'middle' }, h ? size(h.bytes) : 'nothing'); });
  if (n < team.length) shape(svg, 'text', { x: wide * 7, y: 11, 'text-anchor': 'middle' }, '…');
  const says = [], one = own(before, team.find(d => own(before, d)) ?? team[0]), last = own(after, team.find(d => own(after, d)) ?? team[0]);
  if (one) says.push(`Before, above: ${one.part ? 'every device has a part of the sum, as large as the whole' : `${sizes(before, one.cells)} on ${team.filter(d => own(before, d)).length === 1 ? 'one device' : 'each'}`}, ${size(one.bytes)}.`);
  if (last) says.push(`After, below: ${sizes(after, last.cells)}${last.part ? ', still not the whole sum' : ''}. ${low.some(s => s.querySelector('.mark')) ? 'The numbers say which device of the group had the cells.' : ''}`);
  if (l.order) says.push(sum ? (l.order === 'any' ? 'Every device can add in an order of its own.' : `They are added in the order ${l.order}.`) : `order=${l.order}: which device of the group has each piece.`);
  if (!exact) says.push('Some sides are drawn longer than in proportion.');
  const where = called(team).replace(', the same', '');
  says.push(teams.length > 1 ? `This is group ${at + 1} of ${teams.length} that do it at the same time: ${where}.` : `One group: ${where}.`);
  return el('div', { className: 'figure' }, svg, el('p', { className: 'quiet' }, says.join(' ')));
}

// ---- one line of the plan

function details() {
  const box = $('details'), k = S.open;
  box.hidden = k === null;
  $('below').classList.toggle('wide', k === null);
  if (k === null) return;
  const v = D.values[k], l = D.lines[S.about], dl = el('dl');
  const add = (name, ...what) => { if (what.length) dl.append(el('dt', {}, name), el('dd', {}, ...what)); };
  const go = i => { const b = el('button', { type: 'button', onclick: () => { S.about = i; details(); choose(i); } }, D.lines[i].at); b.setAttribute('aria-pressed', S.about === i); return b; };
  const few = (all, make) => all.length > 9 ? [...all.slice(0, 8).map(make), `and ${all.length - 8} more`] : all.map(make);
  const value = n => { const b = el('button', { type: 'button', onclick: () => { S.open = n; details(); moment(); } }, D.values[n].name); b.setAttribute('aria-pressed', S.open === n); return b; };
  const of = el('dl');
  of.append(el('dt', {}, 'made by'), el('dd', {}, go(MADE.get(k))), el('dt', {}, 'read by'), el('dd', {}, ...(READ[k].length ? few(READ[k], go) : [RETURNED.has(k) ? 'nobody: it is the result' : 'nobody'])));
  add('on', called([...new Set(l.devices)]).replace(', the same', ''));
  for (const c of clocks) {
    const spans = c.spans[S.about], mine = spans.find(s => s[2].some(d => clock().rows[S.row]?.devices.includes(d))) ?? spans[0];
    if (mine) add(c.name, mine[1] > mine[0] ? `${c.id === 'order' ? time(c, mine[0]) : `${time(c, mine[0])} to ${time(c, mine[1])}, ${took(c, mine[1] - mine[0])}`}${c.id === 'measured' ? ` on device ${mine[2][0]}` : ''}` : 'takes no time here');
  }
  add('work', about(l).at(-1) + (l.muls ? `, ${l.muls.toLocaleString('en')} multiplications` : ''));
  add('reads', ...few(l.reads, value));
  add('makes', ...few(l.makes, value));
  add('waits for', ...few(l.after, go));
  add('needed by', ...few(D.lines.map((x, i) => x.after.includes(S.about) ? i : -1).filter(i => i >= 0), go));
  const device = clock().rows[S.row]?.devices.find(d => l.devices.includes(d)) ?? l.devices[0];
  const figure = l.does === 'comm' ? exchange(l, device) : calculation(l, device);
  box.replaceChildren(
    el('div', { className: 'top' }, el('h2', {}, v.name), el('button', { type: 'button', onclick: shut }, 'Close')), el('p', { className: 'type' }, `${v.name} : ${v.type}`),
    of, holders(k),
    el('h2', { className: 'next' }, `${l.at}${[l.layer !== null && `, layer ${l.layer}`, l.piece !== null && `, piece ${l.piece}`].filter(Boolean).join('')}`), figure ?? '', el('pre', {}, l.text), dl);
  if (l.why) box.append(el('h2', { className: 'next' }, 'Why it communicates'), el('pre', { className: 'why' }, l.why));
}

// ---- the rest

function legend() {
  const box = $('legend'), item = (fill, name) => { const i = el('i'); fill === 'waits' ? i.className = 'waits' : i.style.background = fill; return el('span', {}, i, name); };
  box.replaceChildren();
  const [what, keys] = COLOURS[S.colour], all = [...keys].sort((a, b) => a - b);
  if (S.colour === 'kind') box.append(item('var(--c0)', 'computes'), item('var(--c1)', 'communicates'));
  else if (Math.max(...all) > 7) box.append(item('var(--even)', `even ${what}`), item('var(--odd)', `odd ${what}: neighbours take turns, the number says which`));
  else all.forEach(k => box.append(item(`var(--c${k})`, `${what} ${k}`)));
  if (S.colour !== 'kind' && D.lines.some(l => l[S.colour] === null && l.does !== 'load') || clock().id === 'measured') box.append(item('var(--none)', S.colour === 'kind' ? 'reads files' : `no ${what}`));
  for (const op of new Set(D.lines.filter(l => l.does === 'comm').map(l => l.op))) {
    const svg = document.createElementNS(SVG, 'svg');
    svg.setAttribute('width', 13); svg.setAttribute('height', 13);
    signed(svg, op, 0.5, 0.5, 'var(--ink)');
    box.append(el('span', { className: 'sign' }, svg, `${op}${SAYS[op] ? `: ${SAYS[op]}` : ''}`));
  }
  if (clock().overlap) box.append(item('waits', 'computes nothing: waits'));
  box.append(el('span', {}, 'right: how much of the whole time the lane is busy'));
}

function table() {
  const box = $('table').querySelector('div');
  if (!$('table').open) return;
  const c = clock(), t = el('table'), head = el('tr');
  for (const h of ['line', 'instruction', 'layer', 'piece', 'devices', 'begins', 'takes', 'waits for']) head.append(el('th', {}, h));
  t.append(head);
  D.lines.forEach((l, i) => c.spans[i].forEach(s => {
    const tr = el('tr'), number = x => el('td', { className: 'number' }, x);
    tr.append(el('td', {}, l.at), el('td', {}, l.op), number(l.layer ?? ''), number(l.piece ?? ''), el('td', {}, called(s[2]).replace(', the same', '')), number(time(c, s[0])), number(took(c, s[1] - s[0])), el('td', {}, l.after.map(a => D.lines[a].at).slice(0, 4).join(', ') + (l.after.length > 4 ? ', …' : '')));
    t.append(tr);
  }));
  box.replaceChildren(t);
}

function draw() {
  $('tip').hidden = true;
  times(); legend(); table();
}

/** The part that changes when another part of the time is drawn. */
function times() {
  const at = scrollY, c = clock();
  chosen();
  $('plots').replaceChildren();
  const thin = plot(c, true);
  if (S.other >= 0 && S.other !== S.clock) plot(clocks[S.other], false);
  const loads = c.id === 'measured' ? 0 : D.lines.filter(l => l.does === 'load').length;
  $('notes').textContent = [
    thin && `${thin === 1 ? '1 bar is' : `${thin} bars are`} shorter than one dot of the screen at this zoom, and drawn wider.`,
    loads && `${loads === 1 ? '1 load is' : `${loads} loads are`} not drawn in “${c.name}”: loading takes no time there.`,
  ].filter(Boolean).join(' ');
  $('out').disabled = $('fit').disabled = S.to - S.from >= 1;
  if (scene?.c === c) moment(); else layout();
  scrollTo(scrollX, at);
}
