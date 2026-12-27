const LANE = 19, BAR = 15, TOP = 26, FILLS = 34;
const gutter = width => width < 640 ? 74 : 124;

const highOf = (c, r, lane) => { const { rows, more } = piled(c, r, lane); return (rows.length + (more.length ? 1 : 0)) * LANE; };

function plot(c, main) {
  const box = el('div', { className: 'plot' });
  $('plots').append(box);
  box.append(said(c));
  const W = Math.max(300, box.clientWidth), narrow = W < 640, L = gutter(W), R = 46;
  const heights = c.rows.map(r => 20 + (r.strip.length > 1 ? 15 : 0) + r.lanes.reduce((n, l) => n + highOf(c, r, l), 0) + (c.filled ? MEMORIES.length * FILLS : 0) + 8);
  const H = TOP + heights.reduce((a, b) => a + b, 0);
  const svg = shape(box, 'svg', { viewBox: `0 0 ${W} ${H}`, height: H, tabindex: 0, role: 'group', 'aria-label': `Time, ${c.name}. The left and right arrow keys move the time.` });
  const id = main ? 'wait' : 'wait2';
  const pattern = shape(shape(svg, 'defs'), 'pattern', { id, width: 5, height: 5, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' });
  shape(pattern, 'line', { x1: 0, y1: 0, x2: 0, y2: 5, stroke: 'var(--wait)', 'stroke-width': 1.4 });
  const strong = shape(svg.querySelector('defs'), 'pattern', { id: `${id}-strong`, width: 5, height: 5, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' });
  shape(strong, 'rect', { width: 5, height: 5, fill: 'var(--surface)' });
  shape(strong, 'line', { x1: 0, y1: 0, x2: 0, y2: 5, stroke: 'var(--ink)', 'stroke-width': 3.4 });
  const t0 = T.from * c.whole, t1 = T.to * c.whole, scale = (W - L - R) / (t1 - t0);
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
        e.addEventListener('click', () => { const w = (s.b - s.a) * 0.04; look((s.a - w) / c.whole, (s.b + w) / c.whole); redraw(); });
        hover(e, () => [`layer ${s.n}`, `${time(c, s.a)} to ${time(c, s.b)}. Click to zoom in.`]);
        const word = b - a > 48 ? `layer ${s.n}` : b - a > 15 ? `${s.n}` : '';
        if (word) shape(svg, 'text', { x: (a + b) / 2, y: y + 9.5, 'text-anchor': 'middle', class: 'in', 'font-size': 10 }, word);
      }
      if (!narrow) shape(svg, 'text', { x: 12, y: y + 10 }, 'layers');
      y += 15;
    }
    for (const lane of r.lanes) {
      const pile = piled(c, r, lane), high = highOf(c, r, lane), low = y + high - LANE + BAR + 1.5;
      shape(svg, 'line', { x1: L, x2: W - R, y1: low, y2: low, class: 'grid' });
      shape(svg, 'text', { x: 12, y: y + 11.5 }, lane.name);
      if (pile.all && pile.many > HIGH) shape(svg, 'text', { x: 12, y: y + LANE + 11.5, class: 'fewer' }, 'show fewer').addEventListener('click', ev => { unpile(pile.key); ev.stopPropagation(); });
      // of a run, and of lines that only could run together, a part of the steps would look like a part of the time
      if (!D.run && c.id !== 'together') shape(svg, 'text', { x: W, y: y + 11.5, 'text-anchor': 'end' }, percent(lane.busy / c.total));
      if (lane.name === DEVICE && c.id === 'trace') between(svg, c, r, { x, y, cut, id });
      else if (lane.name === DEVICE && c.overlap) waiting(svg, c, r, lane, { x, y, cut, id, high: high - LANE });
      pile.rows.forEach((shown, k) => { thin += bars(svg, c, r, n, { ...lane, shown }, { x, y: y + k * LANE, cut, spots }); });
      if (pile.more.length) rest(svg, c, n, pile, { x, y: y + pile.rows.length * LANE, cut, spots });
      if (lane.name !== DEVICE) keeping(svg, c, n, lane, { x, y, cut, id });
      y += high;
    }
    if (c.filled) for (const m of MEMORIES.keys()) { fills(svg, c, r, m, { x, y, cut, L, R, W }); y += FILLS; }
    y += 8;
  });
  if (spots.has(`${S.row} ${S.line}`) || !main) marks(svg, c, spots, main);
  if (main && sooner(c) && c.total / c.whole <= T.to && c.total / c.whole >= T.from) {
    // the table above has the rest
    const e = x(c.total), all = `done, ${sooner(c)}`, words = e + all.length * 6.6 > W ? 'done' : all, left = e + words.length * 6.6 > W;
    shape(svg, 'line', { x1: e, x2: e, y1: TOP, y2: H, class: 'end' });
    shape(svg, 'text', { x: e + (left ? -6 : 6), y: TOP + 13, class: 'end', 'text-anchor': left ? 'end' : 'start' }, words);
  }
  if (main) cursor(svg, c, { x, H, L, R, W, t0, t1 });
  return thin;
}

function said(c) {
  const p = el('p', { className: 'said' });
  const from = {
    order: `Only the order is known. ${folded ? 'A bar that stands for many operations is as wide as one operation, so its width is not a time.' : 'Every line takes one step, so the width of a bar is not a time.'}${D.speeds_by ? ` With the speeds of the devices (${D.speeds_by}) there are times.` : ''}`,
    together: `Only the order is known. Lines in one step do not wait for each other, so they could run together. When the plan runs, a ${DEVICE} and a link still do one after the other, as in “order only”.${D.speeds_by ? ` With the speeds of the devices (${D.speeds_by}) there are times.` : ''}`,
    trace: D.run?.trace,
    measured: `Measured: one run of ${c.runs}, on the CPU and the loopback network of one computer. Not the times of the hardware in the topology.`,
  }[c.id] ?? `Estimate, counted from the speeds ${c.speeds}. The plan itself was not measured. Loading takes no time.` + (c.hidden === null ? '' : ` ${percent(c.hidden)} of the communication is hidden behind computing.`) + (c.overlap ? '' : ' Every device does one line after the other.') + (MEMORIES.some(m => m.devices > 1) ? ` It is not counted that ${DEVICE}s slow each other down in a memory that they share.` : '');
  if (MANY && plan) return p.append(el('b', {}, counted(c) ? `${c.total} steps` : time(c, c.total)), el('span', { className: 'from' }, c.hidden === null ? '' : `${percent(c.hidden)} of the communication is hidden behind computing.`)), p;
  p.append(el('b', {}, counted(c) ? `${c.total} steps` : time(c, c.total)), el('span', { className: 'from' }, from));
  return p;
}

function ticks(svg, c, t0, t1, x, H) {
  const rough = (t1 - t0) / 7, ten = 10 ** Math.floor(Math.log10(rough));
  let each = [1, 2, 5, 10].map(k => k * ten).find(k => k >= rough);
  if (counted(c)) each = Math.max(1, Math.round(each));
  for (let k = Math.ceil(t0 / each); k * each <= t1 * (1 + 1e-9); k++) {
    shape(svg, 'line', { x1: x(k * each), x2: x(k * each), y1: TOP - 6, y2: H, class: 'grid' });
    shape(svg, 'text', { x: x(k * each), y: 12, 'text-anchor': 'middle' }, short(c, k * each, each));
  }
}
function short(c, t, each) {
  if (counted(c)) return `${Math.round(t)}`;
  const [by, name] = unit(c);
  return `${(t * by).toFixed(Math.max(0, Math.ceil(-Math.log10(each * by) - 1e-9)))}${t === 0 ? ` ${name}` : ''}`;
}

function waiting(svg, c, r, lane, { x, y, cut, id, high }) {
  let end = 0;
  for (const s of lane.shown) {
    const [a, b] = [cut(x(end)), cut(x(s.a))];
    if (s.a > end && b - a > 3) {
      const on = waitsFor(r, s.i), w = waits(c).find(w => w.n === c.rows.indexOf(r) && w.next === s.i);
      const e = shape(svg, 'rect', { x: a + 1, y: y + 2, width: b - a - 2, height: high + BAR - 4, fill: `url(#${id})`, class: `gap${w && S.wait === w ? ' of' : ''}` });
      const words = on === null ? 'waits' : `waits for ${D.lines[on].at}`;
      hover(e, () => [words, `${took(c, s.a - end)} until ${D.lines[s.i].at} can begin`, ...(w ? reasons(c, w).map(r => r.words) : [])]);
      if (w && c === clock()) e.addEventListener('click', () => waitAt(w));
      else if (on !== null) e.addEventListener('click', () => choose(on, c === clock() ? c.rows.indexOf(r) : undefined));
      if (on !== null && b - a > words.length * 6.3 + 14) {
        shape(svg, 'rect', { x: (a + b) / 2 - words.length * 3.1 - 3, y: y + 1 + high / 2, width: words.length * 6.2 + 6, height: BAR - 2, fill: 'var(--surface)', 'pointer-events': 'none' });
        shape(svg, 'text', { x: (a + b) / 2, y: y + 11.5 + high / 2, 'text-anchor': 'middle', class: 'in' }, words);
      }
    }
    end = Math.max(end, s.b);
  }
}

/** What was waited for has the stripes of the gap below it. */
function keeping(svg, c, n, lane, { x, y, cut, id }) {
  let last = -Infinity;
  for (const s of lane.shown) {
    const part = blocking(c).get(`${n} ${s.i}`);
    if (!part) continue;
    const [a, b] = [cut(x(part[0])), cut(x(part[1])) - 1.2], w = Math.max(2.4, b - a);
    if (x(part[1]) < cut(x(part[1])) || x(part[0]) > cut(x(part[0])) || a < last) continue;
    last = a + w;
    shape(svg, 'rect', { x: a, y: y + BAR - 1.5, width: w, height: 4, fill: `url(#${id}-strong)`, class: 'keeps' });
    if (w > 5) shape(svg, 'rect', { x: a + 0.8, y: y - 0.2, width: w - 1.6, height: BAR + 2.6, rx: 2.5, class: 'keeps frame' });
  }
}

/** How full a memory is, below what the devices do at that time. */
function fills(svg, c, r, m, { x, y, cut, L, R, W }) {
  const memory = MEMORIES[m], f = fillingOf(c, m, r.devices[0]), most = mostOf(f), top = topOf(memory, most), high = FILLS - 8, low = y + FILLS - 3, up = b => low - b / Math.max(1, top) * high;
  shape(svg, 'line', { x1: L, x2: W - R, y1: low + 0.5, y2: low + 0.5, class: 'grid' });
  shape(svg, 'text', { x: 12, y: low - 8 }, memory.name);
  shape(svg, 'text', { x: W, y: low - 8, 'text-anchor': 'end' }, percent(most / memory.size));
  stacked(svg, c, f, t => cut(x(t)), up);
  if (memory.size <= top) shape(svg, 'path', { d: `M${L} ${up(memory.size)}H${W - R}`, class: 'full' });
  const area = shape(svg, 'rect', { x: L, y: y + 2, width: W - L - R, height: FILLS - 5, class: 'fills' });
  const at = ev => { const box = svg.getBoundingClientRect(); return ((ev.clientX - box.left) * W / box.width - x(0)) / (x(c.total) - x(0)) * c.total; };
  area.addEventListener('pointermove', ev => {
    const t = at(ev), there = f.stays.filter(s => s.from <= t && t < s.to).sort((a, b) => b.bytes - a.bytes), some = there.slice(0, 6);
    if (t > c.total) return void (the('tip').hidden = true);
    tip(ev, [`${memory.name}  ${size(f.bytes[partAt(f, t)] ?? 0)} of ${size(memory.size)}`, `${time(c, t)}${memory.devices > 1 ? `, of ${memory.devices} ${DEVICE}s together` : ''}`, ...some.map(s => `${s.cut ? 'the part read of ' : ''}${D.values[s.value].name}  ${size(s.bytes)}`), ...(there.length > some.length ? [`and ${there.length - some.length} more`] : [])]);
  });
  area.addEventListener('pointerleave', () => { the('tip').hidden = true; });
  area.addEventListener('click', ev => { T.now = Math.min(c.total, Math.max(0, at(ev))); move(); ev.stopPropagation(); });
}

/** Bars that are too narrow are one with their neighbours of the same colour. Gives how many are narrower than a dot. */
function bars(svg, c, r, n, lane, { x, y, cut, spots }) {
  let thin = 0, group = null;
  const flush = (free = Infinity) => {
    if (!group) return;
    const g = group; group = null;
    const w = Math.max(1.5, g.b - g.a);
    const e = shape(svg, 'rect', { x: g.a, y, width: w, height: BAR, rx: Math.min(3, w / 3), fill: g.fill, class: `bar${g.copy ? ' copies' : ''}`, ...(g.copy ? { stroke: g.fill } : {}) });
    if (g.all.length === 1) {
      const { i, a, b } = g.all[0], l = D.lines[i];
      hover(e, () => [l.opens ? `${l.op}  ${l.count} operations` : `${l.op}  ${took(c, b - a)}`, `${l.at}, ${counted(c) ? time(c, a) : `${time(c, a)} to ${time(c, b)}`}`, ...(STANDS.get(l) ?? []), ...about(l), ...(c.id === 'estimate' && c.overlap && shown(l) ? [shown(l)] : []), ...(l.opens ? ['Click twice to open it.'] : [])]);
      // not `dblclick`: the first click draws the bars anew
      e.addEventListener('click', ev => { if (ev.detail === 2 && l.opens) openModule(l.opens); else if (c === clock()) choose(i, n); else choose(i); ev.stopPropagation(); });
      const number = T.colour === 'kind' || l[T.colour] === null || l.module ? '' : `${l[T.colour]}`;
      const talks = l.does === 'comm', full = [number, l.op, c.id === 'together' && l.makes.length && !l.module && `→ ${shortOf(l.makes[0])}`].filter(Boolean).join(' '), brief = [number, l.op].filter(Boolean).join(' '), first = talks ? 15 : 0, room = Math.floor((w - 5 - first) / 6.4);
      const word = l.opens ? shortened(l.parts, room) : talks && l.module ? shortened([l.module], room) : [full, brief].find(t => w > t.length * 6.4 + 8 + first) ?? (w > number.length * 6.5 + 6 + first ? number : '');
      if (word) shape(svg, 'text', { x: g.a + 5 + first, y: y + 11.5, class: 'in', style: `fill:${g.ink}` }, word);
      if (talks && w >= 14) signed(svg, l.op, g.a + (word ? 4 : (w - 11) / 2), y + 2.2, g.ink, 0.9);
      else if (talks && free > g.b + 14) signed(svg, l.op, g.a + w + 2, y + 3, 'var(--soft)', 0.75);
    } else {
      const last = g.all.at(-1);
      hover(e, () => [`${g.all.length} lines  ${took(c, last.b - g.all[0].a)}`, `${D.lines[g.all[0].i].at} to ${D.lines[last.i].at}, too short to be drawn one by one. Click to zoom in.`]);
      e.addEventListener('click', () => { const m = (last.b - g.all[0].a) * 0.1; look((g.all[0].a - m) / c.whole, (last.b + m) / c.whole); redraw(); });
    }
  };
  for (const s of lane.shown) {
    const [p, q] = [x(s.a), x(s.b)];
    spots.set(`${n} ${s.i}`, { a: p, b: q, y });
    if (cut(q) - cut(p) <= 0 && (q < cut(q) || p > cut(p) || cut(p) !== p)) continue;
    const [a, b] = [cut(p), cut(q)], [fill, ink] = colour(D.lines[s.i]), copy = copied(s.i);
    const small = q - p < 3;
    if (q - p < 1) thin++;
    if (group && small && group.small && group.fill === fill && group.copy === copy && a - group.b < 1.5) { group.b = Math.max(group.b, b); group.all.push(s); continue; }
    flush(a);
    group = { a, b: small ? b : b - 1.2, fill, ink: copy ? 'var(--ink)' : ink, small, copy, all: [s] };
  }
  flush();
  for (const s of lane.shown) if (STANDS.has(D.lines[s.i])) standing(svg, cut(x(s.a)), cut(x(s.b)) - 1.2, y);
  return thin;
}

/** Of a list its end: what is just before the next communication. */
function shortened(all, room) {
  for (let n = 0; n < all.length; n++) { const text = (n ? '… ' : '') + all.slice(n).join(', '); if (text.length <= room) return text; }
  return room >= 4 ? `…${all.at(-1).slice(1 - room)}` : '';
}

/** Which module is at the moment, to open or close it. */
let shownModule = null;
function modules() {
  if (!folded) return;
  const box = $('modules'), r = clock().rows[S.row], i = S.line ?? current(r).sort((a, b) => (D.lines[a].does === 'comm') - (D.lines[b].does === 'comm'))[0], l = D.lines[i];
  // while it plays, a button must stay for as long as it takes to press it
  if (shownModule === i) return;
  shownModule = i;
  box.hidden = false;
  const had = box.contains(document.activeElement), button = (word, name, then) => el('button', { type: 'button', onclick: () => then(name) }, word, ' ', el('code', {}, name));
  box.replaceChildren(...!l ? ['Nothing at this moment.'] : [
    el('b', {}, l.opens ? l.at : l.op), l.opens ? `: ${l.count} operations` : ` at ${l.at.replace(` ${l.op}`, '')}${l.inside ? ` in ${l.inside}` : ''}`,
    ...(l.opens ? [button('Open', l.opens, openModule)] : []), ...(l.closes ? [button('Close', l.closes, closeModule)] : []),
  ]);
  if (had) box.querySelector('button')?.focus({ preventScroll: true });
}

/** Marks a bar that stands out by a frame and a sign, and not by its colour. */
function standing(svg, a, b, y) {
  if (b < a) return;
  shape(svg, 'rect', { x: a + 1, y: y + 1, width: Math.max(1, b - a - 2), height: BAR - 2, rx: 2, class: 'stands' });
  const at = b - a > 24 ? b - 9 : (a + b) / 2;
  shape(svg, 'circle', { cx: at, cy: y + BAR / 2, r: 6.5, class: 'stands sign' });
  shape(svg, 'text', { x: at, y: y + BAR / 2 + 4, 'text-anchor': 'middle', class: 'stands' }, '!');
}

function shown(l) {
  const e = clocks.find(c => c.exposed)?.exposed.find(e => D.lines[e.line] === l);
  return e ? `not hidden for ${took(clocks.find(c => c.exposed), e.seconds)}: ${e.why}` : null;
}

function about(l) {
  const out = [];
  if (l.layer !== null || l.piece !== null) out.push([l.layer !== null && `layer ${l.layer}`, l.piece !== null && `piece ${l.piece}`].filter(Boolean).join(', '));
  if (l.loop) out.push(`${l.loop.count} rounds${l.loop.ahead ? `, and up to ${l.loop.ahead + 1} at once` : ''}`);
  out.push(l.does === 'comm' ? moved(l) : l.does === 'compute' && D.run && !l.bytes ? 'makes a view, or nothing' : `makes ${D.run && new Set(l.makes.flatMap(k => D.values[k].has.map(h => h.bytes))).size > 1 ? 'up to ' : ''}${size(l.bytes)} on each ${DEVICE}`);
  return out;
}

function marks(plot, c, spots, main) {
  if (S.line === null) return;
  const svg = shape(plot, 'g', main ? { class: 'marks' } : {});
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
  put = () => {
    const at = x(T.now), inside = at >= L - 0.5 && at <= W - R + 0.5, says = time(c, T.now), w = says.length * 6.2 + 12;
    g.setAttribute('visibility', inside ? 'visible' : 'hidden');
    line.setAttribute('x1', at); line.setAttribute('x2', at);
    const mid = Math.min(W - w / 2, Math.max(w / 2, at));
    back.setAttribute('x', mid - w / 2); back.setAttribute('width', w);
    word.setAttribute('x', mid); word.textContent = says;
  };
  put();
  const to = ev => {
    const r = svg.getBoundingClientRect(), at = (ev.clientX - r.left) * W / r.width;
    T.now = Math.min(t1, Math.max(t0, t0 + (at - L) / (W - L - R) * (t1 - t0)));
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
    zoom(ev.deltaY > 0 ? 1.25 : 0.8, T.from + Math.min(1, Math.max(0, at)) * (T.to - T.from));
  }, { passive: false });
}
let put = () => {};
/** Takes the frame of the chosen line away when the moment is no longer in the time of that line. */
function unmarked() {
  if (S.line === null) return;
  const at = clock().rows[S.row]?.when.get(S.line);
  if (at && T.now >= at[0] && T.now <= at[1]) return;
  S.line = null;
  $('plots').querySelector('.marks')?.remove();
}

function draw() {
  $('plots').replaceChildren();
  unmarked();
  const c = clock(), thin = plot(c, true);
  waited(c);
  if (T.other >= 0 && T.other !== T.clock) plot(clocks[T.other], false);
  const loads = c.id === 'measured' || D.memories && c.id === 'order' ? 0 : D.lines.filter(l => l.does === 'load').length;
  $('notes').textContent = [
    thin && `${thin === 1 ? '1 bar is' : `${thin} bars are`} shorter than one dot of the screen at this zoom, and drawn wider.`,
    c.id === 'measured' && D.lines.some(l => l.loop) && 'A loop is measured as one line, so nothing inside of it is drawn.',
    c.id === 'estimate' && D.lines.some(l => l.loop && l.makes.length) && 'What the rounds of a loop yield is put together in no time here. Written out, that is a line with a time of its own.',
    loads && (D.run ? `${loads === 1 ? '1 input is' : `${loads} inputs are`} not drawn: they are there from the beginning.` : `${loads === 1 ? '1 load is' : `${loads} loads are`} not drawn in “${c.name}”: loading takes no time there.`),
  ].filter(Boolean).join(' ');
  if (scene?.c === c) moment(); else layout();
}

function table() {
  const c = clock(), t = el('table'), head = el('tr');
  for (const h of ['line', 'instruction', 'layer', 'piece', 'devices', 'begins', 'takes', 'waits for']) head.append(el('th', {}, h));
  t.append(head);
  D.lines.forEach((l, i) => c.spans[i].forEach(s => {
    const tr = el('tr'), number = x => el('td', { className: 'number' }, x);
    tr.append(el('td', {}, l.at), el('td', {}, l.op), number(l.layer ?? ''), number(l.piece ?? ''), el('td', {}, called(s[2]).replace(', the same', '')), number(time(c, s[0])), number(took(c, s[1] - s[0])), el('td', {}, l.after.map(a => D.lines[a].at).slice(0, 4).join(', ') + (l.after.length > 4 ? ', …' : '')));
    t.append(tr);
  }));
  return t;
}
