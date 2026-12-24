// From moment to moment: where lines begin and end, and how fast the time goes on between them.

/** All times at which something begins or ends, in any plan. */
const known = new Map();
function events() {
  if (known.has(T.clock)) return known.get(T.clock);
  const all = [0, ...views.map(v => v.clocks[T.clock]).flatMap(c => [c.total, ...c.spans.flat().flatMap(s => [s[0], s[1]])])].sort((a, b) => a - b), out = [];
  // those that are nearly the same are one, the last of them, so that all have happened
  for (const t of all) if (out.length && t - out.at(-1) < 1e-9 * whole()) out[out.length - 1] = t; else out.push(t);
  known.set(T.clock, out);
  return out;
}

/** To where the next line begins or ends, or the one before. */
function jump(by) {
  const all = events(), near = 1e-9 * whole();
  const t = by > 0 ? all.find(t => t > T.now + near) : all.findLast(t => t < T.now - near);
  if (t === undefined) return;
  T.now = t;
  views.forEach(v => v.unmark());
  const w = T.to - T.from, at = t / whole();
  if (at < T.from || at > T.to) look(at - w / 2, at + w / 2);
  redraw();
}

/** How many seconds of playing belong to each time between two events: in proportion, but none so short that nobody sees it. */
function pace(from, to) {
  const all = [from, ...events().filter(t => t > from && t < to), to], least = Math.min(0.35, 60 / all.length);
  let at = 0;
  return all.slice(1).map((t, k) => { const s = Math.max(least, 12 * (t - all[k]) / (to - from)); return { a: all[k], b: t, at, for: s, end: (at += s) }; });
}

/** The first moment to show: near the middle, where as many devices as possible compute and communicate at once. */
function lively() {
  const all = events();
  let best = null;
  for (let k = 1; k < all.length; k++) {
    const t = (all[k - 1] + all[k]) / 2;
    const score = views.reduce((n, v) => n + v.busy(t), 0) + (all[k] - all[k - 1] > whole() / 2000 ? 0.5 : 0) - Math.abs(t / whole() - 0.5);
    if (!best || score > best.score) best = { t, score };
    if (all.length > 4000) k += 3;
  }
  return best?.t ?? 0;
}
