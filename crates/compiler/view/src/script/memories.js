// The memories of a plan that has several. Each one is a box with its own values: beside the devices if they share it, and in the card of the
// device if not. A `copy` goes from box to box. All bytes are counted already.

const MEMORIES = D.memories?.all ?? [], STEPS = MEMORIES[0]?.each[0].bytes.length ?? 0;
/** Also other lines can have values in two memories. The logs of a run have a `copy` too, which is none of these. */
const copied = i => D.memories !== undefined && D.lines[i].op === 'copy';
/** After the end, the last step goes on. */
const stepAt = t => Math.min(STEPS - 1, Math.max(0, Math.floor(t + 1e-9)));

/** Beside what a line reads and makes, if there is room: a copy to the devices below must not run through what waits. */
class SharedPlaces extends Places {
  shelve(card, top) {
    const end = Math.max(0, ...this.parts.flatMap(p => p.teams.flatMap(t => [...t.reads, ...t.makes])).map(k => Math.max(...this.parts.filter(p => p.at.has(k)).map(p => p.at.get(k).x + p.at.get(k).w))));
    const widest = Math.max(0, ...this.parts.flatMap(p => p.waits).map(k => this.size.get(k).w)), left = end ? end + 34 : 0;
    if (left + widest > this.width) return super.shelve(card, top);
    const whole = this.width;
    this.width = whole - left;
    const high = super.shelve(card, 22);
    this.width = whole;
    // the slots are the same objects in several parts
    for (const p of this.parts) for (const k of p.kept.keys()) p.at.set(k, { ...p.at.get(k), x: p.at.get(k).x + left });
    [this.line, this.left] = [14, left];
    return Math.max(high, top - 20);
  }
}

/** One memory. It has what `Places` and `values` need of a card. */
class Pane {
  constructor(c, memory, devices) {
    Object.assign(this, { c, memory, devices, shared: memory.devices > 1 });
    this.filling = memory.each[Math.floor(devices[0] / memory.devices)];
    this.most = this.filling.bytes.reduce((a, b) => Math.max(a, b), 0);
    this.r = this.row();
    this.lives = this.filling.stays.filter(s => !s.cut).map(s => {
      const maker = MADE.get(s.value), when = this.r.when.get(maker);
      return { k: s.value, from: s.steps[0], made: when ? when[1] : s.steps[0], end: s.steps[1] === STEPS - 1 ? Infinity : s.steps[1] + 1 };
    }).sort((x, y) => x.from - y.from || x.k - y.k);
    this.svg = document.createElementNS(SVG, 'svg');
    this.bytes = el('div', { className: 'bytes' });
    this.history = document.createElementNS(SVG, 'svg');
    this.history.setAttribute('class', 'history');
    this.said = el('div', { className: 'quiet' });
    const { name, from } = memory, bw = from?.[1] ? `${from[0]} ${from[1]} GB/s` : from?.[0];
    const about = this.shared ? `one for ${memory.devices === COUNT ? 'all ' : ''}${memory.devices} ${DEVICE}s${bw ? ` ↔ ${bw}` : ''}` : bw ? `↔ ${bw}` : '';
    this.box = el('div', { className: `memory${this.shared ? ' shared' : ''}` }, el('div', { className: 'head' }, el('b', {}, name), ' ', el('span', { className: 'link' }, about)), this.bytes, el('div', { className: 'body' }, this.svg, el('div', { className: 'past' }, this.history, this.said)));
  }

  /** What all of its devices do. Every line has one time here. */
  row() {
    const rows = this.c.rows.filter(r => r.devices.some(d => this.devices.includes(d)));
    if (rows.length === 1) return rows[0];
    const lanes = new Map();
    for (const l of rows.flatMap(r => r.lanes)) lanes.set(l.name, [...new Map([...(lanes.get(l.name) ?? []), ...l.shown].map(s => [s.i, s])).values()]);
    const ends = new Map([...rows[0].ends].map(([at, all]) => [at, all.map((_, n) => Math.max(...rows.map(r => r.ends.get(at)[n])))]));
    return { devices: this.devices, lanes: [...lanes].map(([name, shown]) => ({ name, shown })), when: new Map(rows.flatMap(r => [...r.when])), ends };
  }

  arrange() {
    const inside = this.box.clientWidth - 14, w = this.shared ? Math.max(100, inside - Math.max(150, inside * 0.3)) : inside;
    this.places = this.shared ? new SharedPlaces(this, w) : new Places(this, w);
    this.svg.setAttribute('width', w); this.svg.setAttribute('height', this.places.high); this.svg.setAttribute('viewBox', `0 0 ${w} ${this.places.high}`);
    this.past();
  }

  /** The bytes of all steps, one value on the other. Two values at the same height do not have the same address. */
  past() {
    const [W, H, svg] = [this.said.parentElement.clientWidth, 48, this.history], { stays, bytes } = this.filling, near = this.memory.size < this.most * 4, top = near ? this.memory.size : this.most;
    this.x = t => t / STEPS * W;
    const y = b => H - 1 - b / Math.max(1, top) * (H - 6);
    svg.setAttribute('width', W); svg.setAttribute('height', H);
    svg.replaceChildren();
    const under = Array(STEPS).fill(0), bar = (a, b, low, high, given) => shape(svg, 'rect', { x: this.x(a) + 0.3, y: y(high), width: Math.max(0.3, this.x(b) - this.x(a) - 0.6), height: Math.max(0.5, y(low) - y(high) - 0.6), ...given });
    // so many would be thinner than a line
    if (stays.length > 400) bytes.forEach((b, t) => bar(t, t + 1, 0, b, { fill: 'var(--none)' }));
    else for (const s of [...stays].sort((a, b) => (b.steps[1] - b.steps[0]) - (a.steps[1] - a.steps[0]) || a.steps[0] - b.steps[0])) {
      const fill = colour(D.lines[MADE.get(s.value)])[0], given = s.cut ? { fill: 'none', stroke: fill } : { fill, 'fill-opacity': 0.75 };
      let first = s.steps[0];
      for (let t = first; t <= s.steps[1]; t++) {
        if (t === s.steps[1] || under[t + 1] !== under[t]) { bar(first, t + 1, under[t], under[t] + s.bytes, given); first = t + 1; }
      }
      for (let t = s.steps[0]; t <= s.steps[1]; t++) under[t] += s.bytes;
    }
    if (near) shape(svg, 'path', { d: `M0 ${y(top)}H${W}`, class: 'full' });
    this.hand = shape(svg, 'path', { class: 'hand' });
    this.said.textContent = `at most ${size(this.most)}, at step ${bytes.indexOf(this.most) + 1}`;
  }

  fill() {
    const t = stepAt(T.now), now = this.filling.bytes[t], cut = this.filling.stays.filter(s => s.cut && s.steps[0] <= t && t <= s.steps[1]), part = b => `${Math.min(100, b / this.memory.size * 100)}%`;
    const meter = el('div', { className: 'meter' }, el('i', { style: `width:${part(now)}` }), el('em', { style: `left:${part(this.most)}` }));
    const read = cut.length ? `, with ${size(cut.reduce((n, s) => n + s.bytes, 0))} for the part of ${[...new Set(cut.map(s => D.values[s.value].name))].join(', ')} that is read` : '';
    this.bytes.replaceChildren(meter, el('b', {}, size(now)), ` of ${size(this.memory.size)}`, el('span', { className: 'link' }, read));
    this.hand.setAttribute('d', `M${this.x(Math.min(T.now, STEPS))} 0V48`);
  }
}

/** The memories that the devices of a box share, if no box around it has them already. */
const sharedBy = (c, first, many, around) => MEMORIES.filter(m => many > 1 && m.devices === many && many !== around).map(m => new Pane(c, m, Array.from({ length: many }, (_, n) => first + n)));
const ownOf = (c, devices) => MEMORIES.filter(m => m.devices === 1).map(m => new Pane(c, m, devices));

/** From one memory to another, for every card. */
function copies() {
  const zero = scene.box.getBoundingClientRect(), all = [];
  scene.cards.forEach((card, n) => {
    const d = card.devices[0], at = k => scene.panes.find(p => p.spots.has(k) && p.devices.includes(d));
    for (const i of current(card.r).filter(i => D.lines[i].does !== 'comm')) for (const a of new Set(D.lines[i].reads)) for (const b of D.lines[i].makes) {
      const [from, to] = [at(a), at(b)];
      if (from && to && from !== to) all.push({ i, n, d, from, to, a: from.spots.get(a), b: to.spots.get(b) });
    }
  });
  for (const { i, n, d, from, to, a, b } of all) {
    const end = (p, q) => {
      const s = p.svg.getBoundingClientRect(), beside = scene.cards.filter(c => p.devices.includes(c.devices[0])), k = beside.findIndex(c => c.devices[0] === d);
      return { x: s.left - zero.left + q.x + q.w * (p.shared ? (k + 0.5) / beside.length : 0.5), top: s.top - zero.top + q.y, bottom: s.top - zero.top + q.y + q.h, box: p.box.getBoundingClientRect() };
    };
    const [p, q] = [end(from, a), end(to, b)], down = p.top < q.top, u = down ? 1 : -1, [y, Y] = down ? [p.bottom, q.top] : [p.top, q.bottom];
    // in the free row below the upper box, each in a lane of its own, so that none crosses another
    const upper = down ? from : to, beside = scene.cards.filter(c => upper.devices.includes(c.devices[0])).length, place = scene.cards.slice(0, n).filter(c => upper.devices.includes(c.devices[0])).length;
    const lane = (down ? p : q).box.bottom - zero.top + 6 + ((q.x > p.x) === down ? beside - 1 - place : place) * Math.min(7, 26 / Math.max(1, beside - 1));
    // a card in a lower row is reached between the columns, and not through the card above it
    const cards = scene.cards.map(c => c.box.getBoundingClientRect()), own = cards[n], inner = down ? q : p, turn = inner === q ? Y - 14 : y - 14;
    const under = !(down ? to : from).shared && own.top > Math.min(...scene.cards.flatMap((c, k) => upper.devices.includes(c.devices[0]) ? [cards[k].top] : [])) + 5, side = own.left - zero.left - 4;
    const way = !under ? [[p.x, lane], [q.x, lane]] : down ? [[p.x, lane], [side, lane], [side, turn], [q.x, turn]] : [[p.x, turn], [side, turn], [side, lane], [q.x, lane]];
    carry([[p.x, y], ...way, [q.x, Y]], u, far(scene.c.rows[0].when.get(i) ?? from.r.when.get(i)));
  }
}

/** A line with round corners, and on it a box that is `p` of the way along. */
function carry(points, u, p) {
  const long = points.slice(1).map((b, k) => Math.abs(b[0] - points[k][0]) + Math.abs(b[1] - points[k][1])), last = points.at(-1);
  const towards = (a, b, by) => [a[0] + Math.sign(b[0] - a[0]) * by, a[1] + Math.sign(b[1] - a[1]) * by];
  const corners = points.slice(1, -1).map((b, k) => { const bend = Math.min(6, long[k] / 2, long[k + 1] / 2); return `L${towards(b, points[k], bend)}Q${b} ${towards(b, points[k + 2], bend)}`; });
  shape(scene.over, 'path', { d: `M${points[0]}${corners.join('')}L${last[0]} ${last[1] - u * 5}`, class: 'copy' });
  shape(scene.over, 'path', { d: `M${last[0] - 5} ${last[1] - u * 7}L${last}L${last[0] + 5} ${last[1] - u * 7}Z`, class: 'copy head' });
  let go = p * long.reduce((n, x) => n + x, 0), k = 0;
  while (k < long.length - 1 && go > long[k]) go -= long[k++];
  const [x, y] = towards(points[k], points[k + 1], go);
  shape(scene.dots, 'rect', { x: x - 4.5, y: y - 4.5, width: 9, height: 9, class: 'crate' });
}
