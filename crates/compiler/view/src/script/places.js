// Where the values of a card stand: what a line reads on the left, what it makes on the right, and below them what waits for a later line.

const EDGE = 6, FOOT = 31, LINE = 12, NEAR = 14, FRAME = 5, ARROW = 58;
/** The name, `rows` of words about what is there, and what happens to it. */
const footOf = rows => FOOT + LINE * rows.length;

/** `at(t)`: a rectangle for each value that is there. The card is as high as it ever has to be, so that nothing below it jumps. */
class Places {
  constructor(card, width) {
    this.width = width;
    this.beside = card.most > 1;
    this.parts = [];
    for (const [from, active, there] of this.cuts(card)) this.parts.push({ from, ...this.roles(active, there) });
    // the words of a value make it wider, but not so that what is made has no room at the side
    if (!WIDE.some(most => !this.measure(card, most).below)) this.measure(card, WIDE[0]);
    for (const p of this.parts) this.stage(p);
    const high = Math.max(0, ...this.parts.map(p => p.high));
    this.line = high + 16;
    this.high = this.shelve(card, high + 22);
  }

  /** `widest`: a value is no wider than this for its words. */
  measure(card, widest) {
    const { width } = this;
    this.size = new Map(card.lives.map(x => { const [w, h, rows] = extent(x.k, card.devices, card.shared, widest); return [x.k, { w: w + EDGE, h: h + footOf(rows), rows }]; }));
    const most = (all, of) => Math.max(0, ...all.map(of));
    const teams = this.parts.flatMap(p => p.teams);
    this.right = most(teams.flatMap(t => t.makes), k => this.size.get(k).w);
    this.reads = most(teams.flatMap(t => t.reads), k => this.size.get(k).w);
    /** So many can stand next to each other, as in `A · B → C`. */
    this.fit = Math.max(1, Math.floor((width - this.right - ARROW - 2 * FRAME + NEAR) / (this.reads + NEAR)));
    this.whole = Math.max(1, Math.floor((width - 2 * FRAME + NEAR) / (this.reads + NEAR)));
    this.usual = Math.min(2, this.fit, Math.max(1, most(teams, t => t.reads.length)));
    /** Too narrow for two sides: then what is made stands below what it is made of. */
    this.below = width < this.after(1) - ARROW / 2 + this.right;
    return this;
  }

  /** Where the right side begins after so many columns. */
  after(columns) { return columns * (this.reads + NEAR) - NEAR + 2 * FRAME + ARROW; }

  /** From each moment at which something changes to the next one: the lines that go on, and the values that are there. */
  *cuts(card) {
    const spans = card.r.lanes.flatMap((l, n) => l.shown.filter(s => !card.hidden?.has(s.i)).map(s => ({ ...s, n }))), times = new Set([0]);
    for (const s of spans) times.add(s.a).add(s.b);
    for (const x of card.lives) for (const t of [x.from, x.made, x.end]) if (t < Infinity) times.add(t);
    const all = [...times].sort((a, b) => a - b), begin = [...spans].sort((x, y) => x.a - y.a), born = [...card.lives].sort((x, y) => x.from - y.from);
    let active = [], there = [], s = 0, v = 0;
    for (const [n, from] of all.entries()) {
      while (s < begin.length && begin[s].a <= from) active.push(begin[s++]);
      while (v < born.length && born[v].from <= from) there.push(born[v++]);
      active = active.filter(x => x.b > from);
      there = there.filter(x => x.end > from);
      // the links are above the devices, so what is sent stands above what is computed
      yield [from, [...active].sort((x, y) => (y.n > 0) - (x.n > 0) || x.a - y.a), there.map(x => ({ k: x.k, making: from < x.made && !loaded(x.k) })), n];
    }
  }

  roles(active, there) {
    const making = new Map(there.map(x => [x.k, x.making])), free = new Set(making.keys()), take = (all, ok) => [...new Set(all)].filter(k => free.has(k) && ok(k) && free.delete(k));
    const teams = active.map(({ i }) => ({ reads: take(D.lines[i].reads, k => !making.get(k)), makes: take(D.lines[i].makes, k => making.get(k)) }));
    // at the end, one result stands where it was made, and several in a row
    if (!active.length && [...free].every(k => RETURNED.has(k))) return { teams: free.size > 1 ? [{ reads: [...free], makes: [] }] : free.size ? [{ reads: [], makes: [...free] }] : [], waits: [] };
    return { teams: teams.filter(t => t.reads.length + t.makes.length), waits: [...free] };
  }

  /** Every line has its own rows, one below the other. */
  stage(p) {
    p.at = new Map();
    let y = FRAME;
    // what several lines read has its wires on the way between the two sides, so that must be in one place
    const most = this.beside ? Math.max(...p.teams.map(t => t.reads.length)) : 0;
    for (const t of p.teams) {
      // the right side stays where it is, but for a line that reads more than the others
      const rows = [], columns = Math.max(this.usual, Math.min(t.makes.length ? this.fit : this.whole, Math.max(most, t.reads.length))), right = this.below ? FRAME : Math.min(this.width - this.right - 2, this.after(columns));
      for (let n = 0; n < t.reads.length; n += columns) rows.push(t.reads.slice(n, n + columns));
      const tall = all => Math.max(0, ...all.map(k => this.size.get(k).h)), sum = all => all.reduce((n, h) => n + h + NEAR, 0) - (all.length ? NEAR : 0);
      const reads = sum(rows.map(tall)), makes = sum(t.makes.map(k => this.size.get(k).h)), high = this.below ? reads + (reads && makes ? 30 : 0) + makes : Math.max(reads, makes);
      let at = y + (this.below ? 0 : (high - reads) / 2);
      for (const row of rows) {
        const most = tall(row);
        row.forEach((k, n) => { const { w, h, rows } = this.size.get(k); p.at.set(k, { x: FRAME + n * (this.reads + NEAR), y: at + most - h, w, h, rows }); });
        at += most + NEAR;
      }
      at = this.below ? y + high - makes : y + (high - makes) / 2;
      for (const k of t.makes) { const { w, h, rows } = this.size.get(k); p.at.set(k, { x: right, y: at, w, h, rows }); at += h + NEAR; }
      y += high + NEAR + FRAME;
    }
    p.high = p.teams.length ? y - NEAR : 0;
  }

  /** What waits keeps its place until it is read. */
  shelve(card, top) {
    const slots = [], stays = new Map();
    for (const p of this.parts) {
      const waits = new Set(p.waits);
      for (const [k, s] of stays) if (!waits.has(k)) { stays.delete(k); s.free = true; }
      for (const k of p.waits) if (!stays.has(k)) {
        const { w, h } = this.size.get(k), grows = s => Math.max(s.w, w) * Math.max(s.h, h) - s.w * s.h;
        let s = slots.filter(s => s.free).sort((a, b) => (b.last === k) - (a.last === k) || grows(a) - grows(b))[0];
        if (!s) slots.push(s = { w: 0, h: 0 });
        stays.set(k, Object.assign(s, { w: Math.max(s.w, w), h: Math.max(s.h, h), free: false, last: k }));
      }
      p.kept = new Map(stays);
    }
    let x = 0, y = top, row = { high: 0 };
    for (const s of slots) {
      if (x && x + s.w > this.width) { x = 0; y += row.high + NEAR; row = { high: 0 }; }
      Object.assign(s, { x, y, row });
      x += s.w + NEAR; row.high = Math.max(row.high, s.h);
    }
    for (const p of this.parts) for (const [k, s] of p.kept) { const { w, h, rows } = this.size.get(k); p.at.set(k, { x: s.x, y: s.y + s.row.high - h, w, h, rows }); }
    return (slots.length ? y + row.high : top - 22) + 2;
  }

  find(t) { return Math.max(0, this.parts.findLastIndex(p => p.from <= t)); }

  /** With what a line makes. */
  team(t, makes) { return this.parts[this.find(t)].teams.find(team => team.makes.some(k => makes.includes(k))); }

  waits(t) { return this.parts[this.find(t)].waits.length > 0; }

  /** While it plays, a value that changes sides goes there in the first part of the time. */
  at(t, moves) {
    const n = this.find(t), p = this.parts[n], next = this.parts[n + 1];
    if (!moves || !n || !next) return p.at;
    const far = Math.min(1, (t - p.from) / (next.from - p.from) / 0.3), part = far * far * (3 - 2 * far), before = this.parts[n - 1].at;
    if (far === 1) return p.at;
    return new Map([...p.at].map(([k, b]) => { const a = before.get(k); return [k, a ? { ...b, x: a.x + (b.x - a.x) * part, y: a.y + (b.y - a.y) * part } : b]; }));
  }
}

