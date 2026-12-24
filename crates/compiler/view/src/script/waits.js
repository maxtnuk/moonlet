// When a device computes nothing though it still has something to compute, and what kept it from that.

/** Only an estimate in which computing and communicating overlap says how long something waits. */
const NO_WAITS = {
  order: 'Only the order is known, and nobody can say how long anything waits.',
  measured: 'What waits is only found in the estimate: in a measured run, the start of a line also has the time of the program itself in it.',
  estimate: 'Here every device does one line after the other, so all communication keeps it from computing.',
};

/**
 * The gaps of all devices: `a` to `b`, the line `next` that is computed after it, and `parts`, the lines that lasted until it could begin, the last
 * one first. Each part was waited for from `a` to `b` on device `d`, which can be another one.
 */
function waits(c) {
  if (c.waits) return c.waits;
  if (c.id !== 'estimate' || !c.overlap) return c.waits = [];
  const near = 1e-9 * c.total, rowOf = d => c.rows.findIndex(r => r.devices.includes(d)), rows = Array.from({ length: COUNT }, (_, d) => rowOf(d));
  // the line before each one in its lane
  const before = c.rows.map(r => new Map(r.lanes.flatMap(l => l.spans.map((s, k) => [s.i, l.spans[k - 1]?.i]))));
  /** What ended when line `i` began on device `d`, or on one that began it together with that. */
  const kept = (i, d) => {
    const l = D.lines[i];
    let best = null;
    for (const x of teamsOf(l).find(t => t.includes(d)) ?? [d]) for (const p of [...l.after, before[rows[x]].get(i)]) {
      const at = c.rows[rows[x]].when.get(p);
      if (at && (!best || at[1] > best.b + near)) best = { i: p, d: x, a: at[0], b: at[1] };
    }
    return best;
  };
  c.waits = [];
  c.rows.forEach((r, n) => {
    let end = 0;
    for (const s of r.lanes.find(l => l.name === DEVICE)?.shown ?? []) {
      if (s.a > end + near) {
        const w = { n, a: end, b: s.a, next: s.i, parts: [] };
        for (let p = kept(s.i, r.devices[0]); p && p.b > w.a + near; p = kept(p.i, p.d)) if (p.b > p.a) w.parts.push({ ...p, n: rows[p.d], a: Math.max(w.a, p.a) });
        c.waits.push(w);
      }
      end = Math.max(end, s.b);
    }
  });
  return c.waits;
}

/** The parts of communication that kept something from being computed: by row and line, from when to when. */
function blocking(c) {
  if (c.blocking) return c.blocking;
  c.blocking = new Map();
  for (const w of waits(c)) for (const p of w.parts) if (D.lines[p.i].does === 'comm') {
    const key = `${p.n} ${p.i}`, was = c.blocking.get(key);
    // several devices can wait for parts of the same line
    c.blocking.set(key, was ? [Math.min(was[0], p.a), Math.max(was[1], p.b)] : [p.a, p.b]);
  }
  return c.blocking;
}

/** What a device waited for, in words: how long for which devices and which kind of work. */
function reasons(c, w) {
  const sums = new Map();
  for (const p of w.parts.toReversed()) {
    const l = D.lines[p.i], talks = l.does === 'comm', key = talks ? l.op : `computes ${p.n}`;
    if (!sums.has(key)) sums.set(key, { talks, op: l.op, n: p.n, sum: 0, all: new Set() });
    const s = sums.get(key);
    s.sum += p.b - p.a; s.all.add(p.i);
  }
  return [...sums.values()].map(s => ({ ...s, words: s.talks ? `${s.op} takes ${took(c, s.sum)}` : `${called(c.rows[s.n].devices).replace(', the same', '')} ${c.rows[s.n].devices.length > 1 ? 'compute' : 'computes'} for ${took(c, s.sum)}` }));
}

/** Goes to a gap, and shows what is behind it. */
function waitAt(w) {
  S.line = null;
  S.wait = w;
  T.now = (w.a + w.b) / 2;
  const x = T.now / clock().whole;
  if (x < T.from || x > T.to) { const half = (T.to - T.from) / 2; look(x - half, x + half); }
  redraw();
}

/** Below the times: how long the devices wait, and the reason for the gap that was chosen. */
function waited(c) {
  const box = $('waits'), all = waits(c);
  box.replaceChildren();
  if (c.id !== 'estimate' || !c.overlap) return box.append(NO_WAITS[c.id]);
  if (!all.length) return box.append(`No ${DEVICE} waits for anything.`);
  const sum = w => (w.b - w.a) * c.rows[w.n].devices.length, whole = all.reduce((n, w) => n + sum(w), 0), who = w => called(c.rows[w.n].devices).replace(', the same', '');
  const line = el('p', {}, el('i', { className: 'waits' }), el('b', {}, `The ${DEVICE}s wait ${percent(whole / COUNT / c.total)} of the time`), `, ${took(c, whole)}${COUNT > 1 ? ` added up over ${COUNT} ${DEVICE}s` : ''}. ${all.length > 1 ? 'The longest: ' : ''}`);
  for (const w of [...all].sort((x, y) => sum(y) - sum(x) || x.a - y.a).slice(0, 3)) {
    const b = el('button', { type: 'button', onclick: () => waitAt(w) }, `${who(w)}, ${took(c, w.b - w.a)}`);
    b.setAttribute('aria-pressed', S.wait === w);
    line.append(b, ' ');
  }
  box.append(line);
  const w = S.wait;
  if (!w || !all.includes(w)) return;
  const go = i => el('button', { type: 'button', onclick: () => choose(i) }, D.lines[i].at);
  const why = el('p', { className: 'why' }, el('b', {}, who(w)), ` ${c.rows[w.n].devices.length > 1 ? 'compute' : 'computes'} nothing from ${time(c, w.a)} to ${time(c, w.b)}. Next is `, go(w.next), w.parts.length ? ', which waits for ' : '', w.parts.length ? go(w.parts[0].i) : '', '. Until then: ');
  reasons(c, w).forEach((r, k) => why.append(k ? '; ' : '', r.words, ...(r.all.size <= 3 ? [' (', ...[...r.all].flatMap((i, k) => k ? [' ', go(i)] : [go(i)]), ')'] : [` (${r.all.size} lines)`])));
  why.append('.');
  box.append(why);
}

/** The part of the time in which the devices wait, or null if this clock does not say it. */
function waitingPart() {
  const c = clock();
  return c.id === 'estimate' && c.overlap ? waits(c).reduce((n, w) => n + (w.b - w.a) * c.rows[w.n].devices.length, 0) / COUNT / c.total : null;
}
