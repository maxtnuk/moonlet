// What every device has at one moment.

const MADE = new Map(D.lines.flatMap((l, i) => l.makes.map(k => [k, i])));
const READ = D.values.map(() => []);
D.lines.forEach((l, i) => new Set(l.reads).forEach(k => READ[k].push(i)));
const RETURNED = new Set(D.returns);
/** What a loop loads is gone after the round, like all that is made there. With several memories, it is seen where each value is and when, also a loaded one. */
const loaded = k => !D.memories && D.lines[MADE.get(k)]?.does === 'load' && !D.values[k].rounds.length;
/** For each value, the loops and the rounds that yield it: `[[line, round], …]`. */
const YIELDED = D.values.map(() => []);
D.lines.forEach((l, i) => l.loop?.yields.forEach((all, n) => all.forEach(k => YIELDED[k].push([i, n]))));

/**
 * `made`: when a value is ready. One that was loaded stays, and comes out of the shelf
 * while a line reads it. What a loop puts together has its place from the first round on, and what a round yields stays until the round is over (SPEC-PROVISIONAL 5).
 */
function lives(c, r, d) {
  const out = [], drawn = new Set(r.lanes.flatMap(l => l.spans.map(s => s.i)));
  D.values.forEach((_, k) => {
    if (!shareOf(d, k)) return;
    const times = READ[k].filter(i => r.when.has(i)).map(i => [...r.when.get(i), i]).filter(([a, b]) => b > a);
    if (loaded(k)) {
      let last = null;
      for (const [a, b] of times.filter(([, , i]) => drawn.has(i)).sort((x, y) => x[0] - y[0])) {
        if (last && a <= last.end) last.end = Math.max(last.end, b);
        else out.push(last = { k, from: a, made: a, end: b });
      }
      return;
    }
    // the lines of a loop that was measured as one have no times: only what is needed later can be shown
    const maker = MADE.get(k), whole = D.lines[maker].rounds.map(([at]) => r.when.get(at)).find(x => x);
    if (!r.when.has(maker) && whole && !times.length && !RETURNED.has(k)) return;
    const [from, made] = r.when.get(maker) ?? whole ?? [0, 0];
    const end = RETURNED.has(k) ? Infinity : Math.max(made, ...times.map(x => x[1]), ...YIELDED[k].map(([at, n]) => r.ends.get(at)[n]));
    if (end > from) out.push({ k, from, made, end });
  });
  return out.sort((x, y) => x.from - y.from || x.k - y.k);
}

/** A few values that are much longer than the others do not make those small: they are cut off, with a sign. */
const LONG = 62, NAME = 6.7, TAG = 5.8, WIDE = [128, 104, 84];
let scaled = null;
function scale() {
  if (scaled) return scaled;
  const all = D.values.map(v => Math.max(1, ...v.axes.map(wholeOf))).sort((a, b) => b - a);
  return scaled = LONG / all[Math.floor(all.length * 0.05)];
}

/** The piece of the first device is strong, and those of the others are pale if they are not `together` in one memory. */
function drawing(k, devices, grown = 1, side = null, together = false) {
  const has = [...new Set(devices.map(d => shareOf(d, k)).filter(Boolean))], parts = has.filter(h => h.part);
  const seen = new Set(), regions = has.filter(h => !seen.has(String(h.cells)) && seen.add(String(h.cells))).map((h, n) => ({ cells: h.cells, pale: n > 0 && !together }));
  return picture(D.values[k], regions, {
    scale: scale(), cap: LONG * 1.3, least: 6, fill: colour(D.lines[MADE.get(k)])[0], grown, side,
    sheets: parts.length ? { of: parts[0].part[1], own: parts.flatMap(added) } : null,
  }).svg;
}

/** What happens to a value now stands last, so the first words go if there is no room: `permute, expand, view, read` → `… view, read`. */
function fitting(words, width) {
  let n = 0;
  const said = () => (n ? '… ' : '') + words.slice(n).join(', ');
  while (n < words.length - 1 && said().length * TAG > width) n++;
  return said();
}

const cutName = (name, n) => name.length <= n ? name : `${name.slice(0, Math.ceil(n * 0.6) - 1)}…${name.slice(name.length - Math.floor(n * 0.4))}`;

/** Asked for often, so values of the same shape are drawn once for it. */
const extents = new Map();
function extent(k, devices, shared, widest) {
  const { rows, wide } = rowsOf(k, devices, shared, widest), key = JSON.stringify([D.values[k].axes, rows, devices.map(d => { const h = shareOf(d, k); return h && [h.cells, h.part]; })]);
  if (!extents.has(key)) { const s = drawing(k, devices); extents.set(key, [Math.max(84, +s.getAttribute('width'), wide), +s.getAttribute('height'), rows]); }
  return extents.get(key);
}

// ---- the cards, which stay until the width, the clock or the folding changes

let scene = null;

/** Devices with the same text are one card. */
const kindOf = (c, d) => S.each ? `${c.kinds[d]} ${hasAll(d)}` : `${c.kinds[d]}`;

function build() {
  const c = clock(), box = $('cards');
  scene = { c, cards: [], panes: [], boxes: [], box };
  $('each').parentElement.hidden = COUNT < 2;
  const cardsOf = (first, count) => {
    const out = new Map();
    for (let d = first; d < first + count; d++) {
      const row = c.kinds[d], key = kindOf(c, d);
      out.has(key) ? out.get(key).devices.push(d) : out.set(key, { row, devices: [d] });
    }
    return [...out.values()];
  };
  const level = (k, first, folded) => {
    const l = D.levels[k], last = k === D.levels.length - 1, inside = el('div', { className: `inside ${last ? 'chips' : 'boxes'}` });
    if (!last) inside.append(...drawBoxes(k, first, alikeBoxes(k, first, d => kindOf(c, d)), {
      own: n => Array.from({ length: step(k) }, (_, x) => hasAll(first + n * step(k) + x)).join('|'),
      draw: (n, name, note, alike) => group(k + 1, first + n * step(k), name, l.count * step(k), note, folded || alike), again: layout,
    }));
    else for (const { row, devices } of cardsOf(first, l.count)) {
      const r = c.rows[row], card = { r, devices, lives: D.memories ? [] : lives(c, r, devices[0]), panes: ownOf(c, devices) }, many = devices.length > 1;
      const names = `${DEVICE}${many ? 's' : ''} ${ranges(devices.map(d => place(d, k)))}`;
      const differ = many && D.values.some((v, k) => { const h = shareOf(devices[0], k); return h && devices.some(d => shareOf(d, k) !== h); });
      card.does = el('div', { className: 'does' });
      if (c.id === 'together') {
        const lane = r.lanes.find(l => l.name === DEVICE), { rows, more } = piled(c, r, lane);
        // room for the step with the most lines, so that nothing below it jumps
        card.most = Math.max(1, ...[...Map.groupBy(rows.flat(), s => s.a)].map(([a, all]) => all.length + (more.some(m => m[0].a === a) ? 1 : 0)));
        card.hidden = new Set(r.lanes.flatMap(l => [...piled(c, r, l).hidden]));
      }
      card.holds = el('div', { className: 'holds quiet' });
      card.svg = document.createElementNS(SVG, 'svg');
      card.shelf = D.values.map((_, k) => k).filter(k => loaded(k) && shareOf(devices[0], k));
      card.stock = el('div', { className: 'stock' });
      card.button = el('button', { type: 'button', className: 'shelf', hidden: !card.shelf.length, onclick: () => { S.shelf.has(devices[0]) ? S.shelf.delete(devices[0]) : S.shelf.add(devices[0]); layout(); } });
      card.button.setAttribute('aria-expanded', S.shelf.has(devices[0]));
      inside.append(card.box = el('div', { className: 'chip' }, el('b', {}, names, numbered(devices, folded), many ? el('span', { className: 'link' }, differ ? ` do the same, each with its own piece: that of ${DEVICE} ${place(devices[0], k)} is strong` : ' do the same with the same') : ''), card.does, ...(D.memories ? card.panes.map(p => p.box) : [card.holds, card.svg, card.button, card.stock])));
      scene.cards.push(card);
      scene.panes.push(...card.panes);
    }
    return inside;
  };
  const group = (k, first, name, around, note = [], folded = false) => {
    const l = D.levels[k], links = l.link === null ? '' : `${l.name}s joined by ${l.link}${l.bw === null ? '' : ` ${l.bw} GB/s`}${l.shape === 'switch' ? '' : `, ${l.shape}`}`;
    const pills = el('div', { className: 'pills' }), many = l.count * step(k);
    scene.boxes.push({ level: l.name, first, many, pills });
    const shared = sharedBy(c, first, many, around);
    scene.panes.push(...shared);
    return el('div', { className: 'box' }, el('div', { className: 'title' }, name, el('span', { className: 'link' }, ...[links, ...paired(k, first)].filter(Boolean).flatMap((x, n) => [n ? ' and ' : '', el('span', {}, x)])), ...note), pills, ...shared.map(p => p.box), level(k, first, folded));
  };
  [scene.over, scene.dots] = ['over', 'over dots'].map(name => shape(document.createDocumentFragment(), 'svg', { class: name, 'aria-hidden': 'true' }));
  box.classList.toggle('memories', D.memories !== undefined);
  box.replaceChildren(group(0, 0, D.top ?? 'all'), scene.over, scene.dots);
  scene.panes.forEach(p => p.arrange());
  if (!D.memories) for (const card of scene.cards) {
    const w = card.box.clientWidth - 18, h = (card.places = new Places(card, w)).high;
    card.svg.setAttribute('width', w); card.svg.setAttribute('height', h); card.svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
  }
  const columns = new Set(scene.cards.map(card => card.box.getBoundingClientRect().left));
  box.classList.toggle('stacked', scene.cards.length > 1 && columns.size === 1);
}

function layout() { build(); moment(); }

/** `side`: the axis that the rounds fill, or null for a sum over them. */
function filled(r, k) {
  const l = D.lines[MADE.get(k)], carries = l.loop.yields[0].length - l.makes.length, part = D.values[l.loop.yields[0][carries + l.makes.indexOf(k)]];
  const side = part.axes.findIndex(a => a.over.includes(l.loop.name));
  return { over: c => r.ends.get(MADE.get(k)).filter(b => b > 0 && b <= c).length, count: l.loop.count, side: side < 0 ? null : side };
}

/** How much of the time from `a` to `b` is over, from 0 to 1. */
const far = ([a, b]) => b > a ? Math.min(1, Math.max(0, (T.now - a) / (b - a))) : 1;

function current(r, t = T.now) {
  const out = [];
  for (const l of r.lanes) for (const s of l.shown) if (s.a <= t && t < s.b) out.push(s.i);
  return out;
}

/** `A · B → C`, or `silu A → B`. */
function formula(l) {
  const names = all => all.length > 3 ? `${all.slice(0, 2).map(shortOf).join(', ')} and ${all.length - 2} more` : all.map(shortOf).join(l.op === 'matmul' ? ' · ' : ', ');
  return `${names(l.reads)} → ${names(l.makes)}`;
}

/** Draws the values of a card, or of one memory. */
function values(card, active) {
  const { r } = card, [d] = card.devices;
  card.svg.replaceChildren();
  const there = card.lives.filter(x => x.from <= T.now && T.now < x.end), spots = new Map(), places = card.places.at(T.now, T.playing), before = card.before ?? places;
  const wires = shape(card.svg, 'g');
  let bytes = 0;
  const read = new Set();
  for (const x of there) {
    const by = active.filter(i => D.lines[i].reads.includes(x.k)), making = T.now < x.made && !loaded(x.k), maker = MADE.get(x.k);
    if (!loaded(x.k)) bytes += shareOf(d, x.k)?.bytes ?? 0;
    if (loaded(x.k)) read.add(x.k);
    const talks = D.lines[maker].does === 'comm', loop = making && D.lines[maker].loop && r.ends.get(maker).at(-1) > 0 ? filled(r, x.k) : null, over = loop?.over(T.now);
    // a sum is as large after one round as after all
    const p = !making ? 1 : !loop ? far([x.from, x.made]) : loop.side === null ? Math.min(1, over) : over / loop.count;
    const tags = [];
    if (loop) tags.push(`${over} of ${loop.count} rounds`);
    else if (making) tags.push(`${talks || copied(maker) ? 'arrives' : D.memories && D.lines[maker].does === 'load' ? 'is loaded' : 'is made'} ${Math.floor(p * 100)} %`);
    if (by.some(copied)) tags.push('is copied');
    else if (by.some(i => D.lines[i].does !== 'comm')) tags.push('is read');
    if (by.some(i => D.lines[i].does === 'comm')) tags.push('is sent');
    if (D.values[x.k].view) tags.unshift(D.values[x.k].view[1]);
    const chosen = S.line !== null && active.includes(S.line) && (by.includes(S.line) || making && maker === S.line);
    const same = card.shared ? card.devices.filter(e => shareOf(e, x.k)).length / new Set(card.devices.map(e => shareOf(e, x.k)).filter(Boolean)).size : 1;
    const at = places.get(x.k), [X, Y, w, h] = [at.x, at.y, at.w - EDGE, at.h - footOf(at.rows)], state = stateOf(x.k, card.devices, card.shared), low = Y + h + footOf(at.rows);
    const g = shape(card.svg, 'g', { class: `tile${tags.length > (D.values[x.k].view ? 1 : 0) ? ' busy' : ''}${chosen ? ' of' : ''}${S.open === x.k || T.open && T.open.plan !== plan && T.open.name === base(x.k) ? ' open' : ''}`, 'data-value': x.k, tabindex: 0, role: 'button', 'aria-label': `${shortOf(x.k)}: ${[...state.map(s => s.join(' ')), tags.join(', ') || 'waits to be read'].join(', ')}` });
    shape(g, 'rect', { x: X + 0.75, y: Y + 0.75, width: w + 6, height: low - Y, rx: 4, class: 'back' });
    const s = drawing(x.k, card.devices, p, loop?.side, card.shared);
    s.setAttribute('x', X + 4); s.setAttribute('y', Y + 4 + h - +s.getAttribute('height'));
    g.append(s);
    shape(g, 'text', { x: X + 4, y: Y + h + 15, class: 'name' }, `${same > 1 ? `${same} × ` : ''}${cutName(D.values[x.k].view?.[0] ?? shortOf(x.k), Math.floor(w / NAME) - (same > 1 ? 4 : 0))}`);
    at.rows.forEach(([what, says], n) => {
      shape(shape(g, 'text', { x: X + 4, y: Y + h + 15 + LINE * (n + 1), class: 'has' }, what && `${what} `), 'tspan', {}, says);
    });
    if (at.rows.length > state.length || at.rows.some(([, says]) => says[0] === '…')) shape(g, 'title', {}, state.map(s => s.join(' ')).join(', '));
    const words = tags.flatMap(t => t.split(', ')), all = words.length > 1 ? words.map(t => t.replace(/^is /, '')) : words, tag = fitting(all, w + 2);
    shape(g, 'text', { x: X + 4, y: low - 4, class: 'tag' }, tag);
    if (tag[0] === '…') shape(g, 'title', {}, all.join(', '));
    spots.set(x.k, { x: X + 0.75, y: Y + 0.75, w: w + 6, h: low - Y });
    const was = before.get(x.k);
    if (!T.playing && MOVES.matches && was && (was.x !== at.x || was.y !== at.y)) g.animate([{ transform: `translate(${was.x - X}px, ${was.y - Y}px)` }, { transform: 'none' }], { duration: 260, easing: 'ease-out' });
  }
  card.before = places;
  const apart = active.filter(i => card.hidden?.has(i)).length;
  if (card.places.waits(T.now)) shape(card.svg, 'text', { x: card.places.left ?? 0, y: card.places.line, class: 'quiet kept' }, apart ? `of the ${apart} more, and kept for later` : 'kept for later');
  const computed = active.filter(i => D.lines[i].does !== 'comm' && !card.hidden?.has(i));
  const lanes = new Map();
  for (const mine of clock().id === 'together' ? computed : computed.slice(0, 1)) {
    const l = D.lines[mine], team = card.places.team(T.now, l.makes);
    // what several lines read stands with the first of them
    const [own, shared] = [true, false].map(is => [...new Set(l.reads)].filter(k => spots.has(k) && (clock().id !== 'together' || !team || team.reads.includes(k)) === is).map(k => spots.get(k)));
    for (const a of shared) {
      if (!lanes.has(a)) lanes.set(a, lanes.size);
      for (const b of l.makes) if (spots.has(b)) beside(wires, a, spots.get(b), lanes.get(a), card.places.below ? Math.max(...[...spots.values()].map(s => s.x + s.w)) : null);
    }
    const reads = own;
    if (reads.length) {
      const all = around(reads);
      if (reads.length > 1) shape(wires, 'rect', { x: all.x, y: all.y, width: all.w, height: all.h, rx: 7, class: 'together' });
      for (const b of l.makes) if (spots.has(b)) wire(wires, all, spots.get(b));
    }
  }
  return { spots, bytes, read };
}

function moment() {
  if (!scene) return;
  const { c } = scene, focus = document.activeElement?.dataset?.value, moving = new Map();
  $('when').textContent = !MANY ? `At ${time(c, T.now)}` : T.now >= c.total * (1 - 1e-9) ? `${D.name}: done${counted(c) ? '' : ` at ${time(c, c.total)}`}` : `${D.name} at ${time(c, T.now)}`;
  const sends = (card, active, spots) => {
    // a `move` leaves the frame of this program
    for (const i of active) if (D.lines[i].does === 'comm' && !D.lines[i].other) {
      if (!moving.has(i)) moving.set(i, { when: card.r.when.get(i), ends: [] });
      moving.get(i).ends.push({ card, spots });
    }
  };
  for (const card of scene.cards) {
    const active = current(card.r), r = card.r, d = card.devices[0];
    const mine = active.find(i => D.lines[i].does !== 'comm'), own = r.lanes.find(l => l.name === DEVICE)?.shown ?? [];
    const next = own.find(s => s.a > T.now), on = next && waitsFor(r, next.i);
    const says = l => { const i = el('i'); i.style.background = colour(l)[0]; return [i, el('b', {}, `${l.op} `), formula(l)]; };
    if (mine !== undefined && c.id === 'together') {
      const all = active.filter(i => D.lines[i].does !== 'comm'), some = all.filter(i => !card.hidden.has(i));
      card.does.replaceChildren(...some.map(i => el('div', {}, ...says(D.lines[i]))), ...(all.length > some.length ? [el('div', { className: 'link' }, `and ${all.length - some.length} more`)] : []));
    } else if (mine !== undefined) {
      card.does.replaceChildren(...says(D.lines[mine]));
    } else if (next) card.does.replaceChildren(el('i', { className: 'waits' }), on === null || on === undefined ? 'waits' : `waits for ${D.lines[on].at}`);
    else card.does.replaceChildren(own.length ? 'nothing left to compute' : 'computes nothing');
    if (card.most) {
      // not all of it is the text, which covers the arrows behind it
      const lines = Math.max(1, card.does.querySelectorAll(':scope > div').length);
      card.does.style.height = `${18 * lines}px`; card.does.style.marginBottom = `${18 * (card.most - lines)}px`;
    }
    card.does.title = mine === undefined ? '' : `${D.lines[mine].at}: ${formula(D.lines[mine])}`;

    if (D.memories) continue;
    const { spots, bytes, read } = values(card, active);
    sends(card, active, spots);
    const ready = card.shelf.filter(k => (r.when.get(MADE.get(k)) ?? [0, 0])[1] <= T.now);
    const stock = ready.reduce((n, k) => n + shareOf(d, k).bytes, 0);
    // nobody has all that at once if the lines only could run together
    card.holds.textContent = c.id === 'together' ? '' : `${size(bytes)} of values${D.run ? ', without views' : ''}${card.devices.length > 1 ? ` on each ${DEVICE}` : ''}`;
    card.button.textContent = `${S.shelf.has(d) ? '▾' : '▸'} ${ready.length} loaded, ${size(stock)}${read.size ? `, ${read.size} read now` : ''}`;
    if (S.shelf.has(d)) card.stock.replaceChildren(...ready.slice(0, 200).map(k => {
      const g = el('div', { className: `piece${read.has(k) ? ' busy' : ''}`, tabIndex: 0, role: 'button' }, drawing(k, card.devices), el('code', {}, cutName(shortOf(k), 14)));
      g.dataset.value = k;
      return g;
    }));
  }
  for (const p of scene.panes) {
    const active = current(p.r);
    p.spots = values(p, active).spots;
    // only the default memory sends and receives (ME5)
    if (!p.memory.from) sends(p, active, p.spots);
    p.fill();
  }
  links(moving);
  if (D.memories) copies();
  if (PROGRAMS) moves();
  modules();
  if (focus !== undefined) scene.box.querySelector(`[data-value="${focus}"]`)?.focus({ preventScroll: true });
}

/** What a line reads, as one: `A · B` before the arrow. */
function around(all) {
  const [x, y] = [Math.min(...all.map(a => a.x)), Math.min(...all.map(a => a.y))], out = all.length > 1 ? FRAME - 0.75 : 0;
  return { x: x - out, y: y - out, w: Math.max(...all.map(a => a.x + a.w)) - x + 2 * out, h: Math.max(...all.map(a => a.y + a.h)) - y + 2 * out };
}

/** Between the boxes and not behind them: below `a`, down on the way between the two sides, and into `b`. If all stand in one column, `edge` is where
 * it ends, and the wire goes down beside it. `n`: each value has a lane of its own. */
function beside(parent, a, b, n, edge) {
  const y = b.y + Math.min(b.h / 2 - 8, 14 + 7 * n), left = b.x - 14 - 6 * n, right = edge + 9 + 6 * n, low = a.y + a.h + 9;
  const all = edge === null ? [[a.x + a.w / 2, a.y + a.h], [a.x + a.w / 2, low], [left, low], [left, y], [b.x, y]] : [[a.x + a.w, a.y + a.h / 2], [right, a.y + a.h / 2], [right, y], [b.x + b.w, y]];
  const [X, u] = [all.at(-1)[0], edge === null ? 1 : -1];
  shape(parent, 'path', { d: `${rounded(all)}L${X} ${y}M${X - 5 * u} ${y - 4}L${X} ${y}L${X - 5 * u} ${y + 4}`, class: 'wire' });
}

function wire(parent, a, b) {
  const [ax, ay, bx, by] = [a.x + a.w / 2, a.y + a.h / 2, b.x + b.w / 2, b.y + b.h / 2], [dx, dy] = [bx - ax, by - ay];
  const out = r => 1 / Math.max(Math.abs(dx) / (r.w / 2), Math.abs(dy) / (r.h / 2), 1e-9);
  const [p, q] = [out(a), 1 - out(b)];
  if (q <= p) return;
  const [x, y, X, Y] = [ax + dx * p, ay + dy * p, ax + dx * q, ay + dy * q], n = Math.hypot(dx, dy), [u, v] = [dx / n, dy / n];
  shape(parent, 'path', { d: `M${x} ${y}L${X} ${Y}M${X - 5 * u - 4 * v} ${Y - 5 * v + 4 * u}L${X} ${Y}L${X - 5 * u + 4 * v} ${Y - 5 * v - 4 * u}`, class: 'wire' });
}

/** A colour that no value on the page has. With too many colours in use, the numbers alone tell the senders apart. */
function sender(d) {
  const keys = [...COLOURS[T.colour][1]], used = T.colour === 'kind' ? [0, 1] : Math.max(...keys) > 7 ? [0] : keys;
  const free = [0, 1, 2, 3, 4, 5, 6, 7].filter(k => !used.includes(k));
  return free.length < 2 ? 'var(--ink)' : `var(--c${free[d % free.length]})`;
}

/** The numbers of a device from level `k` on: `1.0` is chip 0 of node 1. */
const numbers = (d, k) => D.levels.map((_, n) => n).slice(k).map(n => place(d, n)).join('.');

/** `0—1, 2—3 by nvlink 900 GB/s`: of the devices of a box, those that no smaller box has both of. */
function paired(k, first) {
  const box = d => Math.floor(d / (D.levels[k].count * step(k))), here = box(first);
  return (D.pairs ?? []).flatMap(({ link, bw, between }) => {
    const mine = between.filter(p => p.every(d => box(d) === here) && place(p[0], k) !== place(p[1], k)), some = mine.slice(0, mine.length > 4 ? 3 : 4), more = mine.length - some.length;
    return mine.length ? [`${some.map(p => p.map(d => numbers(d, k)).join('—')).join(', ')}${more ? ` and ${more} more pairs` : ''} by ${link}${bw === null ? '' : ` ${bw} GB/s`}`] : [];
  });
}

/** The signs of a line in one box: one for each group, as `{0 1}{2 3}` are two sums that know nothing of each other. */
function signs(b, i, p, mine) {
  const l = D.lines[i], k = D.levels.findIndex(x => x.name === b.level), all = teamsOf(l).filter(t => t.some(d => d >= b.first && d < b.first + b.many));
  const said = team => { const t = team && becomes(l, team); return t ? ` ${t},` : ''; };
  const sign = what => {
    const sig = document.createElementNS(SVG, 'svg');
    sig.setAttribute('width', 13); sig.setAttribute('height', 13);
    signed(sig, l.op, 0.5, 0.5, 'var(--surface)');
    const pill = el('span', { className: `pill${S.line === i ? ' of' : ''}` }, sig, `${l.op} ${what} ${Math.floor(p * 100)} %`);
    b.pills.append(pill);
    return pill;
  };
  const teams = all.map(team => ({ l, p, team, ends: mine.filter(({ card }) => card.shared ? card.devices.some(d => team.includes(d)) : team.includes(card.devices[0])) })).filter(s => s.ends.length);
  if (teams.length > 1) {
    const some = t => t.length > 4 ? [...t.slice(0, 3).map(d => numbers(d, k)), '…', numbers(t.at(-1), k)] : t.map(d => numbers(d, k));
    // what it does to the value goes first if there is no room
    for (const says of [t => said(t), () => '']) {
      const own = teams.map((s, n) => ({ ...s, n, side: 0, pill: sign(`of ${DEVICE}s ${some(s.team).join(' ')},${says(s.team)}`) }));
      if (own.reduce((n, s) => n + s.pill.offsetWidth + 8, -8) <= b.pills.clientWidth) return own;
      own.forEach(s => s.pill.remove());
    }
  }
  const one = l.makes.length ? shortOf(l.makes[0]) : '', words = `${one}${all.length > 1 ? ` in ${all.length} groups` : ''}`, more = said(all[0]);
  let pill = sign(`${words}${more ? `,${more}` : all.length > 1 ? ',' : ''}`);
  if (more && pill.offsetWidth > b.pills.clientWidth) { pill.remove(); pill = sign(`${words}${all.length > 1 ? ',' : ''}`); }
  return teams.length > 1 ? teams.map((s, n) => ({ ...s, n, side: (n + 0.5) / teams.length - 0.5, pill })) : [{ l, p, team: null, ends: mine, side: 0, pill }];
}

/** Each sign goes above the middle of its own devices, as far as the others leave room. */
function spread(box, all) {
  const { left, width } = box.getBoundingClientRect(), middles = new Map();
  for (const s of all) for (const e of s.ends) { const r = e.card.box.getBoundingClientRect(); middles.set(s.pill, [...middles.get(s.pill) ?? [], r.left + r.width / 2 - left]); }
  const at = [...middles].map(([pill, xs]) => ({ pill, w: pill.offsetWidth, was: pill.getBoundingClientRect().left - left, middle: xs.reduce((n, x) => n + x, 0) / xs.length })).sort((a, b) => a.middle - b.middle);
  // those that would cover each other stand side by side around the middle that they share
  const rows = [];
  for (const s of at) {
    let row = { all: [s], w: s.w, x: s.middle - s.w / 2 };
    while (rows.length && rows.at(-1).x + rows.at(-1).w + 8 > row.x) {
      const last = rows.pop(), all = [...last.all, ...row.all], w = last.w + 8 + row.w;
      row = { all, w, x: Math.max(0, Math.min(width - w, all.reduce((n, s) => n + s.middle, 0) / all.length - w / 2)) };
    }
    rows.push(row);
  }
  for (const row of rows) row.all.reduce((x, s) => (s.x = x) + s.w + 8, Math.max(0, Math.min(width - row.w, row.x)));
  for (const s of at) s.pill.style.left = `${s.x - s.was}px`;
}

/** From the values that are sent, through a sign at the level whose links are used, to those that arrive. */
function links(moving) {
  const zero = scene.box.getBoundingClientRect(), W = scene.box.scrollWidth, H = scene.box.scrollHeight;
  for (const o of [scene.over, scene.dots]) { o.setAttribute('width', W); o.setAttribute('height', H); o.replaceChildren(); }
  for (const b of scene.boxes) {
    b.pills.replaceChildren();
    const all = [];
    for (const [i, { when, ends }] of moving) {
      const mine = D.lines[i].level === b.level ? ends.filter(e => e.card.devices.some(d => d >= b.first && d < b.first + b.many)) : [];
      if (mine.length) all.push(...signs(b, i, far(when), mine));
    }
    if (all.some(s => s.team)) spread(b.pills, all);
    for (const s of all) ways(s, zero);
  }
}

function ways({ l, p, team, ends, n, side, pill }, zero) {
  const at = pill.getBoundingClientRect(), hub = [at.left + at.width * (0.5 + side * 0.8) - zero.left, at.bottom - zero.top];
  // one of the group, or null if several values become one on the way
  const teams = team ? [team] : teamsOf(l), gives = d => l.reads.some(k => shareOf(d, k));
  const from = d => { const all = teams.find(t => t.includes(d))?.filter(gives) ?? []; return all.length === 1 ? all[0] : null; };
  const all = [...new Set(ends.map(e => e.card.devices[0]).filter(gives))].sort((x, y) => x - y), apart = side ? 0 : Math.min(20, (at.width - 24) / Math.max(1, all.length - 1));
  const differ = D.levels.map((_, k) => k).filter(k => new Set(all.map(d => place(d, k))).size > 1);
  const number = d => (differ.length ? differ : [D.levels.length - 1]).map(k => place(d, k)).join('.');
  // the ways of two senders can be told apart, and if there are groups, those of two groups
  const whole = team ? sender(n) : 'var(--ink)';
  const way = d => d === null || !all.includes(d) ? { hub, fill: whole, number: '' } : { hub: [hub[0] + (all.indexOf(d) - (all.length - 1) / 2) * apart, hub[1]], fill: team ? whole : sender(d), number: number(d) };
  for (const { card, spots } of ends) {
    const s = card.svg.getBoundingClientRect(), end = k => {
      const q = spots.get(k);
      if (!q) return null;
      const [x, y] = [s.left - zero.left + q.x, s.top - zero.top + q.y];
      // from the side if another value stands above it
      if (![...spots.values()].some(o => o !== q && o.y < q.y && o.x < q.x + q.w / 2 && q.x + q.w / 2 < o.x + o.w)) return { x: x + q.w / 2, y, side: 0 };
      const side = hub[0] > x + q.w / 2 ? 1 : -1;
      return { x: x + (side > 0 ? q.w : 0), y: y + q.h / 2, side };
    };
    for (const k of l.reads) if (end(k)) flow(end(k), way(card.shared ? null : card.devices[0]), p * 2, false);
    for (const k of l.makes) if (end(k)) flow(end(k), way(card.shared ? null : from(card.devices[0])), p * 2 - 1, true);
  }
}

/** `p`: the part of the way that is gone, in the direction of the data. */
function flow({ x, y, side }, { hub: [X, Y], fill, number }, p, arrives) {
  const a = x + side * 8, m = (y + Y) / 2;
  const head = !arrives ? '' : side ? `M${x + side * 6} ${y - 4}L${x} ${y}L${x + side * 6} ${y + 4}` : `M${x - 4} ${y - 6}L${x} ${y}L${x + 4} ${y - 6}`;
  shape(scene.over, 'path', { d: `M${x} ${y}H${a}C${a} ${m} ${X} ${m} ${X} ${Y}`, class: 'link', style: `stroke:${fill}` });
  if (head) shape(scene.over, 'path', { d: head, class: 'link head', style: `stroke:${fill}` });
  if (p <= 0 || p >= 1) return;
  // a point of the same curve
  const t = arrives ? 1 - p : p, q = 1 - t, at = (a, b, c, d) => q ** 3 * a + 3 * q * q * t * b + 3 * q * t * t * c + t ** 3 * d;
  const [cx, cy] = [at(a, a, X, X), at(y, m, m, Y)];
  if (!number) return void shape(scene.dots, 'circle', { cx, cy, r: 4, class: 'dot' });
  const w = Math.max(17, number.length * 7 + 8);
  shape(scene.dots, 'rect', { x: cx - w / 2, y: cy - 8.5, width: w, height: 17, rx: 8.5, class: 'from', style: `stroke:${fill}` });
  shape(scene.dots, 'text', { x: cx, y: cy + 4, 'text-anchor': 'middle', class: 'from' }, number);
}

// ---- what is done with it

$('each').checked = S.each;
$('each').onchange = () => { S.each = $('each').checked; layout(); };
const tile = ev => ev.target.closest('[data-value]');
// the view is made again for the same elements when modules open or close, so each has one listener.
// not `click`: while it plays, what was pressed is drawn anew before it is let go
$('cards').onpointerdown = ev => { if (tile(ev) && ev.button === 0) { ev.preventDefault(); the('tip').hidden = true; open(+tile(ev).dataset.value); } };
// what helps to read a page clicks without a pointer
$('cards').onclick = ev => { if (tile(ev) && !ev.detail) open(+tile(ev).dataset.value); };
$('cards').onkeydown = ev => { if (tile(ev) && (ev.key === 'Enter' || ev.key === ' ')) { ev.preventDefault(); open(+tile(ev).dataset.value); } };
$('cards').onpointermove = ev => {
  if (!tile(ev)) { the('tip').hidden = true; return; }
  const k = +tile(ev).dataset.value;
  tip(ev, [D.values[k].name, D.values[k].type, `made by ${D.lines[MADE.get(k)].at}. Click for more.`]);
};
$('cards').onpointerleave = () => { the('tip').hidden = true; };
