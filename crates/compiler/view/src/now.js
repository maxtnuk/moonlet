// What every device has at one moment, and what it does with it. A value stays in one place for as long as it is there.

/** Which piece of every value a device has: a place in `has`, or -1. */
let shares = null;
function shareOf(d, k) {
  shares ??= D.values.map(v => { const all = new Int32Array(COUNT).fill(-1); v.has.forEach((h, n) => h.devices.forEach(d => { all[d] = n; })); return all; });
  return D.values[k].has[shares[k][d]];
}

/** The line that makes each value, those that read it, and what the program returns. */
const MADE = new Map(D.lines.flatMap((l, i) => l.makes.map(k => [k, i])));
const READ = D.values.map(() => []);
D.lines.forEach((l, i) => new Set(l.reads).forEach(k => READ[k].push(i)));
const RETURNED = new Set(D.returns);
const loaded = k => D.lines[MADE.get(k)]?.does === 'load';

/**
 * From when to when the values of a device are there. `made`: when it is ready. A value that was loaded stays, and comes out of the shelf
 * while a line reads it.
 */
function lives(c, r, d) {
  const out = [];
  D.values.forEach((_, k) => {
    if (!shareOf(d, k)) return;
    const reads = READ[k].filter(i => r.when.has(i)).map(i => r.when.get(i)).filter(([a, b]) => b > a);
    if (loaded(k)) {
      let last = null;
      for (const [a, b] of reads.sort((x, y) => x[0] - y[0])) {
        if (last && a <= last.end) last.end = Math.max(last.end, b);
        else out.push(last = { k, from: a, made: a, end: b });
      }
      return;
    }
    const [from, made] = r.when.get(MADE.get(k)) ?? [0, 0];
    const end = RETURNED.has(k) ? Infinity : Math.max(made, ...reads.map(x => x[1]));
    if (end > from) out.push({ k, from, made, end });
  });
  return out.sort((x, y) => x.from - y.from || x.k - y.k);
}

/** One scale for all values. A few that are much longer than the others do not make those small: they are cut off, with a sign. */
const LONG = 62, NAME = 6.7;
let scaled = null;
function scale() {
  if (scaled) return scaled;
  const all = D.values.map(v => Math.max(1, ...v.axes.map(wholeOf))).sort((a, b) => b - a);
  return scaled = LONG / all[Math.floor(all.length * 0.05)];
}

/** A value on some devices that do the same. The piece of the first one is strong, those of the others are pale. */
function drawing(k, devices, grown = 1) {
  const has = [...new Set(devices.map(d => shareOf(d, k)).filter(Boolean))], parts = has.filter(h => h.part);
  const seen = new Set(), regions = has.filter(h => !seen.has(String(h.cells)) && seen.add(String(h.cells))).map((h, n) => ({ cells: h.cells, pale: n > 0 }));
  return picture(D.values[k], regions, {
    scale: scale(), cap: LONG * 1.3, least: 6, fill: colour(D.lines[MADE.get(k)])[0], grown,
    sheets: parts.length ? { of: parts[0].part[1], own: parts.flatMap(added) } : null,
  }).svg;
}

const cutName = (name, n) => name.length <= n ? name : `${name.slice(0, Math.ceil(n * 0.6) - 1)}…${name.slice(name.length - Math.floor(n * 0.4))}`;

/** How large the drawing of a value is. Values of the same shape are drawn once for it. */
const extents = new Map();
function extent(k, devices) {
  const key = JSON.stringify([D.values[k].axes, devices.map(d => { const h = shareOf(d, k); return h && [h.cells, h.part]; })]);
  if (!extents.has(key)) { const s = drawing(k, devices); extents.set(key, [Math.max(84, +s.getAttribute('width')), +s.getAttribute('height')]); }
  return extents.get(key);
}

/** Gives every value of a card a place for as long as it lives. The card has the same size all the time. */
function arranged(c, card, width) {
  const slots = [], before = new Map();
  for (const x of card.lives) {
    const [w, h] = extent(x.k, card.devices), free = slots.filter(s => s.until <= x.from + 1e-12 * c.total);
    const grows = s => Math.max(s.w, w) * Math.max(s.h, h) - s.w * s.h + Math.max(0, s.w * s.h - w * h) * 0.3;
    let s = free.includes(before.get(x.k)) ? before.get(x.k) : free.sort((p, q) => grows(p) - grows(q))[0];
    if (!s) slots.push(s = { w: 0, h: 0 });
    Object.assign(s, { w: Math.max(s.w, w), h: Math.max(s.h, h), until: x.end });
    before.set(x.k, s);
    x.slot = s;
  }
  let x = 0, y = 0, high = 0;
  for (const s of slots) {
    if (x && x + s.w + 8 > width) { x = 0; y += high; high = 0; }
    Object.assign(s, { x, y });
    x += s.w + 20; high = Math.max(high, s.h + 36);
  }
  return y + high;
}

// ---- the cards, which stay until the width, the clock or the folding changes

let scene = null;

function build() {
  const c = clock(), box = $('cards');
  scene = { c, cards: [], boxes: [], box };
  $('each').parentElement.hidden = COUNT < 2;
  const cardsOf = (first, count) => {
    const out = new Map();
    for (let d = first; d < first + count; d++) {
      const row = c.rows.findIndex(r => r.devices.includes(d)), key = S.each ? `${row} ${D.values.map((_, k) => { shareOf(d, k); return shares[k][d]; })}` : row;
      out.has(key) ? out.get(key).devices.push(d) : out.set(key, { row, devices: [d] });
    }
    return [...out.values()];
  };
  const level = (k, first) => {
    const l = D.levels[k], last = k === D.levels.length - 1, inside = el('div', { className: `inside ${last ? 'chips' : 'boxes'}` });
    if (!last) for (let n = 0; n < l.count; n++) inside.append(group(k + 1, first + n * step(k), `${l.name} ${n}`));
    else for (const { row, devices } of cardsOf(first, l.count)) {
      const r = c.rows[row], card = { r, devices, lives: lives(c, r, devices[0]) }, many = devices.length > 1;
      const names = `${DEVICE}${many ? 's' : ''} ${ranges(devices.map(d => place(d, k)))}`;
      const differ = many && D.values.some((v, k) => { const h = shareOf(devices[0], k); return h && devices.some(d => shareOf(d, k) !== h); });
      card.does = el('div', { className: 'does' });
      card.holds = el('div', { className: 'holds quiet' });
      card.svg = document.createElementNS(SVG, 'svg');
      card.shelf = D.values.map((_, k) => k).filter(k => loaded(k) && shareOf(devices[0], k));
      card.stock = el('div', { className: 'stock' });
      card.button = el('button', { type: 'button', className: 'shelf', hidden: !card.shelf.length, onclick: () => { S.shelf.has(devices[0]) ? S.shelf.delete(devices[0]) : S.shelf.add(devices[0]); layout(); } });
      card.button.setAttribute('aria-expanded', S.shelf.has(devices[0]));
      inside.append(card.box = el('div', { className: 'chip' }, el('b', {}, names, many ? el('span', { className: 'link' }, differ ? ` do the same, each with its own piece: that of ${DEVICE} ${place(devices[0], k)} is strong` : ' do the same with the same') : ''), card.does, card.holds, card.svg, card.button, card.stock));
      scene.cards.push(card);
    }
    return inside;
  };
  const group = (k, first, name) => {
    const l = D.levels[k], links = `${l.link}${l.bw === null ? '' : ` ${l.bw} GB/s`}${l.shape === 'switch' ? '' : `, ${l.shape}`}`;
    const pills = el('div', { className: 'pills' }), many = l.count * step(k);
    scene.boxes.push({ level: l.name, first, many, pills });
    return el('div', { className: 'box' }, el('div', { className: 'title' }, name, el('span', { className: 'link' }, `${l.name}s joined by ${links}`)), pills, level(k, first));
  };
  [scene.over, scene.dots] = ['over', 'over dots'].map(name => shape(document.createDocumentFragment(), 'svg', { class: name, 'aria-hidden': 'true' }));
  box.replaceChildren(group(0, 0, D.top ?? 'all'), scene.over, scene.dots);
  for (const card of scene.cards) {
    const w = card.box.clientWidth - 18, h = arranged(c, card, w);
    card.svg.setAttribute('width', w); card.svg.setAttribute('height', h); card.svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
  }
}

/** Builds the cards again, and draws the moment. */
function layout() { build(); moment(); }

/** How far a line is, from 0 to 1. */
const far = ([a, b]) => b > a ? Math.min(1, Math.max(0, (T.now - a) / (b - a))) : 1;

/** The lines that a row of devices is doing now. */
function current(r) {
  const out = [];
  for (const l of r.lanes) for (const s of l.shown) if (s.a <= T.now && T.now < s.b) out.push(s.i);
  return out;
}

/** `A · B → C`, or `silu A → B`. */
function formula(l) {
  const names = all => all.length > 3 ? `${all.slice(0, 2).map(k => D.values[k].name).join(', ')} and ${all.length - 2} more` : all.map(k => D.values[k].name).join(l.op === 'matmul' ? ' · ' : ', ');
  return `${names(l.reads)} → ${names(l.makes)}`;
}

function moment() {
  if (!scene) return;
  const { c } = scene, focus = document.activeElement?.dataset?.value, moving = new Map();
  $('when').textContent = !MANY ? `At ${time(c, T.now)}` : T.now >= c.total * (1 - 1e-9) ? `${NAMES[plan]}: done${c.id === 'order' ? '' : ` at ${time(c, c.total)}`}` : `${NAMES[plan]} at ${time(c, T.now)}`;
  for (const card of scene.cards) {
    const active = current(card.r), r = card.r, d = card.devices[0];
    const mine = active.find(i => D.lines[i].does !== 'comm'), own = r.lanes.find(l => l.name === DEVICE)?.shown ?? [];
    const next = own.find(s => s.a > T.now), on = next && waitsFor(r, next.i);
    if (mine !== undefined) {
      const l = D.lines[mine], i = el('i');
      i.style.background = colour(l)[0];
      card.does.replaceChildren(i, el('b', {}, `${l.op} `), formula(l));
    } else if (next) card.does.replaceChildren(el('i', { className: 'waits' }), on === null || on === undefined ? 'waits' : `waits for ${D.lines[on].at}`);
    else card.does.replaceChildren(own.length ? 'nothing left to compute' : 'computes nothing');
    card.does.title = mine === undefined ? '' : `${D.lines[mine].at}: ${formula(D.lines[mine])}`;

    card.svg.replaceChildren();
    const there = card.lives.filter(x => x.from <= T.now && T.now < x.end), spots = new Map();
    const wires = shape(card.svg, 'g');
    let bytes = 0, read = new Set(), stock = 0;
    for (const x of there) {
      const by = active.filter(i => D.lines[i].reads.includes(x.k)), making = T.now < x.made && !loaded(x.k), maker = MADE.get(x.k);
      if (!loaded(x.k)) bytes += shareOf(d, x.k).bytes;
      if (loaded(x.k)) read.add(x.k);
      const p = making ? far([x.from, x.made]) : 1, talks = D.lines[maker].does === 'comm';
      const tags = [];
      if (making) tags.push(`${talks ? 'arrives' : 'is made'} ${Math.floor(p * 100)} %`);
      if (by.some(i => D.lines[i].does !== 'comm')) tags.push('is read');
      if (by.some(i => D.lines[i].does === 'comm')) tags.push('is sent');
      const chosen = S.line !== null && active.includes(S.line) && (by.includes(S.line) || making && maker === S.line);
      const { x: X, y: Y, w, h } = x.slot;
      const g = shape(card.svg, 'g', { class: `tile${tags.length ? ' busy' : ''}${chosen ? ' of' : ''}${S.open === x.k || T.open && T.open.plan !== plan && T.open.name === base(x.k) ? ' open' : ''}`, 'data-value': x.k, tabindex: 0, role: 'button', 'aria-label': `${D.values[x.k].name}: ${tags.join(', ') || 'waits to be read'}` });
      shape(g, 'rect', { x: X + 0.75, y: Y + 0.75, width: w + 6, height: h + 31, rx: 4, class: 'back' });
      const s = drawing(x.k, card.devices, p);
      s.setAttribute('x', X + 4); s.setAttribute('y', Y + 4 + h - +s.getAttribute('height'));
      g.append(s);
      shape(g, 'text', { x: X + 4, y: Y + h + 15, class: 'name' }, cutName(D.values[x.k].name, Math.floor(w / NAME)));
      shape(g, 'text', { x: X + 4, y: Y + h + 27, class: 'tag' }, tags.length > 1 ? tags.map(t => t.replace('is ', '')).join(', ') : tags[0] ?? '');
      spots.set(x.k, { x: X + 0.75, y: Y + 0.75, w: w + 6, h: h + 31 });
    }
    if (mine !== undefined) {
      const l = D.lines[mine];
      for (const a of new Set(l.reads)) for (const b of l.makes) if (spots.has(a) && spots.has(b)) wire(wires, spots.get(a), spots.get(b));
    }
    for (const i of active) if (D.lines[i].does === 'comm') {
      if (!moving.has(i)) moving.set(i, { when: r.when.get(i), ends: [] });
      moving.get(i).ends.push({ card, spots });
    }
    const ready = card.shelf.filter(k => (r.when.get(MADE.get(k)) ?? [0, 0])[1] <= T.now);
    stock = ready.reduce((n, k) => n + shareOf(d, k).bytes, 0);
    card.holds.textContent = `${size(bytes)} of values${card.devices.length > 1 ? ` on each ${DEVICE}` : ''}`;
    card.button.textContent = `${S.shelf.has(d) ? '▾' : '▸'} ${ready.length} loaded, ${size(stock)}${read.size ? `, ${read.size} read now` : ''}`;
    if (S.shelf.has(d)) card.stock.replaceChildren(...ready.slice(0, 200).map(k => {
      const g = el('div', { className: `piece${read.has(k) ? ' busy' : ''}`, tabIndex: 0, role: 'button' }, drawing(k, card.devices), el('code', {}, cutName(D.values[k].name, 14)));
      g.dataset.value = k;
      return g;
    }));
  }
  links(moving);
  if (focus !== undefined) scene.box.querySelector(`[data-value="${focus}"]`)?.focus({ preventScroll: true });
}

/** From the edge of one box to that of another. */
function wire(parent, a, b) {
  const [ax, ay, bx, by] = [a.x + a.w / 2, a.y + a.h / 2, b.x + b.w / 2, b.y + b.h / 2], [dx, dy] = [bx - ax, by - ay];
  const out = r => 1 / Math.max(Math.abs(dx) / (r.w / 2), Math.abs(dy) / (r.h / 2), 1e-9);
  const [p, q] = [out(a), 1 - out(b)];
  if (q <= p) return;
  const [x, y, X, Y] = [ax + dx * p, ay + dy * p, ax + dx * q, ay + dy * q], n = Math.hypot(dx, dy), [u, v] = [dx / n, dy / n];
  shape(parent, 'path', { d: `M${x} ${y}L${X} ${Y}M${X - 5 * u - 4 * v} ${Y - 5 * v + 4 * u}L${X} ${Y}L${X - 5 * u + 4 * v} ${Y - 5 * v - 4 * u}`, class: 'wire' });
}

/** The colour of a device that sends: one that no value on the page has. With too many colours in use, the numbers alone tell them apart. */
function sender(d) {
  const keys = [...COLOURS[T.colour][1]], used = T.colour === 'kind' ? [0, 1] : Math.max(...keys) > 7 ? [0] : keys;
  const free = [0, 1, 2, 3, 4, 5, 6, 7].filter(k => !used.includes(k));
  return free.length < 2 ? 'var(--ink)' : `var(--c${free[d % free.length]})`;
}

/** Communication: from the values that are sent to a sign at the level whose links it uses, and on to those that arrive. */
function links(moving) {
  const zero = scene.box.getBoundingClientRect(), W = scene.box.scrollWidth, H = scene.box.scrollHeight;
  for (const o of [scene.over, scene.dots]) { o.setAttribute('width', W); o.setAttribute('height', H); o.replaceChildren(); }
  scene.boxes.forEach(b => b.pills.replaceChildren());
  for (const [i, { when, ends }] of moving) {
    const l = D.lines[i], p = far(when);
    for (const b of scene.boxes.filter(b => b.level === l.level)) {
      const mine = ends.filter(e => e.card.devices.some(d => d >= b.first && d < b.first + b.many));
      if (!mine.length) continue;
      const sig = document.createElementNS(SVG, 'svg');
      sig.setAttribute('width', 13); sig.setAttribute('height', 13);
      signed(sig, l.op, 0.5, 0.5, 'var(--surface)');
      const pill = el('span', { className: `pill${S.line === i ? ' of' : ''}` }, sig, `${l.op} ${D.values[l.makes[0]]?.name ?? ''} ${Math.floor(p * 100)} %`);
      b.pills.append(pill);
      const at = pill.getBoundingClientRect(), hub = [at.left + at.width / 2 - zero.left, at.bottom - zero.top];
      // who sends to a device: one of its group, or several whose values become one on the way
      const teams = teamsOf(l), gives = d => l.reads.some(k => shareOf(d, k));
      const from = d => { const all = teams.find(t => t.includes(d))?.filter(gives) ?? []; return all.length === 1 ? all[0] : null; };
      const all = [...new Set(mine.map(e => e.card.devices[0]).filter(gives))].sort((x, y) => x - y), apart = Math.min(20, (at.width - 24) / Math.max(1, all.length - 1));
      const differ = D.levels.map((_, k) => k).filter(k => new Set(all.map(d => place(d, k))).size > 1);
      const number = d => (differ.length ? differ : [D.levels.length - 1]).map(k => place(d, k)).join('.');
      // each sender has its own way through the sign
      const way = d => d === null || !all.includes(d) ? { hub, fill: 'var(--ink)', number: '' } : { hub: [hub[0] + (all.indexOf(d) - (all.length - 1) / 2) * apart, hub[1]], fill: sender(d), number: number(d) };
      for (const { card, spots } of mine) {
        const s = card.svg.getBoundingClientRect(), end = k => {
          const q = spots.get(k);
          if (!q) return null;
          const [x, y] = [s.left - zero.left + q.x, s.top - zero.top + q.y];
          // at the top, or at the side if another value stands above it
          if (![...spots.values()].some(o => o !== q && o.y < q.y && o.x < q.x + q.w / 2 && q.x + q.w / 2 < o.x + o.w)) return { x: x + q.w / 2, y, side: 0 };
          const side = hub[0] > x + q.w / 2 ? 1 : -1;
          return { x: x + (side > 0 ? q.w : 0), y: y + q.h / 2, side };
        };
        for (const k of l.reads) if (end(k)) flow(end(k), way(card.devices[0]), p * 2, false);
        for (const k of l.makes) if (end(k)) flow(end(k), way(from(card.devices[0])), p * 2 - 1, true);
      }
    }
  }
}

/** The way between a value and the sign. `p`: how far it is gone, from the value if it is sent, and to it if it arrives. */
function flow({ x, y, side }, { hub: [X, Y], fill, number }, p, arrives) {
  const a = x + side * 8, m = (y + Y) / 2;
  const head = !arrives ? '' : side ? `M${x + side * 6} ${y - 4}L${x} ${y}L${x + side * 6} ${y + 4}` : `M${x - 4} ${y - 6}L${x} ${y}L${x + 4} ${y - 6}`;
  shape(scene.over, 'path', { d: `M${x} ${y}H${a}C${a} ${m} ${X} ${m} ${X} ${Y}`, class: 'link', style: `stroke:${fill}` });
  if (head) shape(scene.over, 'path', { d: head, class: 'link head', style: `stroke:${fill}` });
  if (p <= 0 || p >= 1) return;
  // the same curve, at p
  const t = arrives ? 1 - p : p, q = 1 - t, at = (a, b, c, d) => q ** 3 * a + 3 * q * q * t * b + 3 * q * t * t * c + t ** 3 * d;
  const [cx, cy] = [at(a, a, X, X), at(y, m, m, Y)];
  if (!number) return void shape(scene.dots, 'circle', { cx, cy, r: 4, class: 'dot' });
  const w = Math.max(17, number.length * 7 + 8);
  shape(scene.dots, 'rect', { x: cx - w / 2, y: cy - 8.5, width: w, height: 17, rx: 8.5, class: 'from', style: `stroke:${fill}` });
  shape(scene.dots, 'text', { x: cx, y: cy + 4, 'text-anchor': 'middle', class: 'from' }, number);
}

// ---- about the whole time

/** How well the devices are used: `busy`, the part of the time in which a device computes; `sent`, what the busiest one gives to others; and
 * `most`, what is in the memory of one at once, with what was loaded. */
function figures() {
  const c = clock(), out = { busy: 0, sent: 0, most: 0 };
  for (const r of c.rows) {
    const d = r.devices[0], own = r.lanes.find(l => l.name === DEVICE);
    out.busy += (own?.busy ?? 0) / c.total * r.devices.length / COUNT;
    out.sent = Math.max(out.sent, D.lines.filter((l, i) => l.does === 'comm' && r.when.has(i) && l.reads.some(k => shareOf(d, k))).reduce((n, l) => n + l.bytes, 0));
    let held = D.values.reduce((n, _, k) => n + (loaded(k) ? shareOf(d, k)?.bytes ?? 0 : 0), 0);
    out.most = Math.max(out.most, held);
    const steps = lives(c, r, d).filter(x => !loaded(x.k)).flatMap(x => { const b = shareOf(d, x.k).bytes; return [[x.from, b], [x.end, -b]]; });
    for (const [, b] of steps.sort((x, y) => x[0] - y[0] || x[1] - y[1])) out.most = Math.max(out.most, held += b);
  }
  return out;
}

/** How much goes on at a time: most if some devices compute while others, or the same, communicate. */
function busy(t) {
  const c = clock(), part = talks => c.rows.reduce((n, r) => n + (r.lanes.some(l => (l.name !== DEVICE) === talks && l.shown.some(s => s.a <= t && t < s.b)) ? r.devices.length : 0), 0) / COUNT;
  const [computes, talks] = [part(false), part(true)];
  return (computes ? 2 : 0) + (talks ? 1 : 0) + computes + talks;
}

// ---- what is done with it

$('each').checked = S.each;
$('each').onchange = () => { S.each = $('each').checked; layout(); };
const tile = ev => ev.target.closest('[data-value]');
// not `click`: while it plays, what was pressed is drawn anew before it is let go
$('cards').addEventListener('pointerdown', ev => { if (tile(ev) && ev.button === 0) { ev.preventDefault(); the('tip').hidden = true; open(+tile(ev).dataset.value); } });
// what helps to read a page clicks without a pointer
$('cards').addEventListener('click', ev => { if (tile(ev) && !ev.detail) open(+tile(ev).dataset.value); });
$('cards').addEventListener('keydown', ev => { if (tile(ev) && (ev.key === 'Enter' || ev.key === ' ')) { ev.preventDefault(); open(+tile(ev).dataset.value); } });
$('cards').addEventListener('pointermove', ev => {
  if (!tile(ev)) { the('tip').hidden = true; return; }
  const k = +tile(ev).dataset.value;
  tip(ev, [D.values[k].name, D.values[k].type, `made by ${D.lines[MADE.get(k)].at}. Click for more.`]);
});
$('cards').addEventListener('pointerleave', () => { the('tip').hidden = true; });

/** The part of the time in which the devices wait, or null if this clock does not say it. */
function waitingPart() {
  const c = clock();
  return c.id === 'estimate' && c.overlap ? waits(c).reduce((n, w) => n + (w.b - w.a) * c.rows[w.n].devices.length, 0) / COUNT / c.total : null;
}

return {
  plan, clocks, waits: waitingPart, count: COUNT, draw, details, table, moment, figures, busy, shut,
  about: `${COUNT} ${DEVICE}s: ${D.levels.map(l => `${l.count} ${l.name}s`).join(' × ')}. ${D.lines.length} lines`,
  move() { put(); unmarked(); moment(); },
  /** No line is chosen any more. */
  unmark() { S.line = null; },
  /** The times are another clock's. */
  again() { S.line = null; S.wait = null; details(); },
  /** The cards have to be made anew. */
  reset() { scene = null; },
};
