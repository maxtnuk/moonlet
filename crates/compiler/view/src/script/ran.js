// A run that was measured: how much of the communication is while the same rank computes, and what is kept from computing by the rest of it.

/** `[[0, 2], [1, 3], [5, 6]]` → `[[0, 3], [5, 6]]` */
function united(all) {
  const out = [];
  for (const [a, b] of [...all].sort((x, y) => x[0] - y[0])) if (out.length && a <= out.at(-1)[1]) out.at(-1)[1] = Math.max(out.at(-1)[1], b); else out.push([a, b]);
  return out;
}
/** What of these is in none of `those`, which are united. */
function without(all, those) {
  const out = [];
  for (const [a, b] of all) {
    let at = a;
    for (const [p, q] of those) if (q > at && p < b) { if (p > at) out.push([at, p]); at = Math.max(at, q); }
    if (at < b) out.push([at, b]);
  }
  return out;
}
const long = all => all.reduce((n, [a, b]) => n + b - a, 0);

/** For each device. From all lines, since a closed module is one bar from its beginning to its end, with the time between its operations. */
let ranks = null;
function ran() {
  if (ranks) return ranks;
  const spans = WHOLE.clocks.find(c => c.id === 'trace').spans;
  ranks = Array.from({ length: COUNT }, (_, d) => {
    const of = does => spans.flatMap((all, i) => WHOLE.lines[i].does === does ? all.filter(s => s[2].includes(d) && s[1] > s[0]).map(s => [s[0], s[1], i]) : []);
    const computes = united(of('compute')), sends = of('comm'), talks = united(sends);
    return { computes, sends, bare: without(talks, computes), talks };
  });
  return ranks;
}

/** Between two bars: with stripes if something is on its way, and else nothing is known but that no operation runs. */
function between(svg, c, r, { x, y, cut, id }) {
  const d = r.devices[0];
  for (const [p, q] of ran()[d].bare) {
    const [a, b] = [cut(x(p)), cut(x(q))];
    if (b - a < 1) continue;
    const e = shape(svg, 'rect', { x: a + 0.5, y: y + 2, width: Math.max(1, b - a - 1), height: BAR - 4, fill: `url(#${id})`, class: 'gap' }), on = ran()[d].sends.filter(s => s[0] < q && s[1] > p).map(s => WHOLE.lines[s[2]].op);
    hover(e, () => [`computes nothing for ${took(c, q - p)}`, `${[...new Set(on)].join(', ')} is on its way. It is not known whether the program waits for it.`]);
  }
}

function measuredWaits(c, box) {
  const table = el('table', { className: 'ran' }), head = el('tr');
  for (const h of [DEVICE, 'computes', 'communicates', 'of that, while it computes', 'neither']) head.append(el('th', {}, h));
  table.append(head);
  ran().forEach((r, d) => {
    const row = el('tr'), number = x => el('td', { className: 'number' }, x), all = long(r.talks), bare = long(r.bare), busy = long(r.computes);
    row.append(el('td', {}, `${DEVICE} ${d}`), number(took(c, busy)), number(took(c, all)), number(all ? `${took(c, all - bare)}, ${percent(1 - bare / all)}` : 'none'), number(took(c, c.total - busy - bare)));
    table.append(row);
  });
  box.append(table, el('p', { className: 'about' }, 'Only operations count, also those in a closed module. Its bar covers the time between them too.'));
}
