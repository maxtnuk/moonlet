// Numbers about the whole time, and what the page may ask of a plan.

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

return {
  plan, clocks, waits: waitingPart, count: COUNT, draw, details, table, moment, figures, busy, shut,
  move() { put(); unmarked(); moment(); },
  /** No line is chosen any more. */
  unmark() { S.line = null; },
  /** The times are another clock's. */
  again() { S.line = null; S.wait = null; details(); },
  /** The cards have to be made anew. */
  reset() { scene = null; },
};
