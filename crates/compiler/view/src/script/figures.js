/** `busy`: the part of the time in which a device computes. `sent`: bytes of the device that gives most. `most`: bytes in the memory of one at once,
 * with what was loaded. */
function figures() {
  const c = clock(), out = { busy: 0, sent: 0, most: 0 };
  for (const r of c.rows) {
    const d = r.devices[0], own = r.lanes.find(l => l.name === DEVICE);
    out.busy += (own?.busy ?? 0) / c.total * r.devices.length / COUNT;
    out.sent = Math.max(out.sent, D.lines.filter((l, i) => l.does === 'comm' && r.when.has(i) && l.reads.some(k => shareOf(d, k))).reduce((n, l) => n + (traffic(l, d).gives ?? l.bytes), 0));
    let held = D.values.reduce((n, _, k) => n + (loaded(k) ? shareOf(d, k)?.bytes ?? 0 : 0), 0);
    out.most = Math.max(out.most, held);
    const steps = lives(c, r, d).filter(x => !loaded(x.k)).flatMap(x => { const b = shareOf(d, x.k).bytes; return [[x.from, b], [x.end, -b]]; });
    for (const [, b] of steps.sort((x, y) => x[0] - y[0] || x[1] - y[1])) out.most = Math.max(out.most, held += b);
  }
  return out;
}

/** Computing counts more than communicating, and both at once most. */
function busy(t) {
  const c = clock(), part = talks => c.rows.reduce((n, r) => n + (r.lanes.some(l => (l.name !== DEVICE) === talks && l.shown.some(s => s.a <= t && t < s.b)) ? r.devices.length : 0), 0) / COUNT;
  const [computes, talks] = [part(false), part(true)];
  // the page opens where many could run together, but not where the lines that wait for nothing are, of all layers
  const beside = c.id === 'together' ? Math.min(HIGH, Math.max(...c.rows.map(r => current(r, t).length))) : 0;
  return (computes ? 2 : 0) + (talks ? 1 : 0) + computes + talks + beside;
}

return {
  plan, clocks, choose, open, waits: waitingPart, count: COUNT, draw, details, table, moment, figures, busy, shut,
  move() { put(); unmarked(); moment(); },
  unmark() { S.line = null; },
  /** What stays when modules open or close. */
  kept: () => ({ value: S.open, each: S.each, shelf: S.shelf, apart: S.apart, tall: S.tall }),
  /** For another clock: a line or a gap of the old one can be missing there. */
  again() { S.line = null; S.wait = null; details(); },
  /** So that the cards are made anew. */
  reset() { scene = null; },
};
