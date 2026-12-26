/** `chip 1` has piece 1 of 2 of an axis with `/chip`: `[1, 2]`. */
function piece(d, over, rounds) {
  return over.reduce(([k, of], name) => { const [n, count] = digit(D, name, rounds, d); return [k * count + n, of * count]; }, [0, 1]);
}
function readBy(d, [value, axes], rounds) {
  const v = D.values[value];
  if (!axes.length) return v.has.find(h => h.devices.includes(d))?.cells ?? v.axes.map(a => [0, a.size ?? 1]);
  return v.axes.map(a => {
    const [k, of] = piece(d, axes.find(x => x[0] === a.name)?.[1] ?? [], rounds), each = (a.size ?? 1) / of;
    return [k * each, (k + 1) * each];
  });
}

/** The names of axes in a run are guesses, but which dimensions these operations sum is certain. In `q · kᵀ` of one text, the result has an axis
 * `tok'` that neither of them has, and then there is no picture of a product. */
function multiplied(l, [a, b], gone, made) {
  return made.v.axes.every(x => [a, b].some(r => r.v.axes.some(y => y.name === x.name))) && ['mm', 'bmm', 'matmul'].includes(l.op) && gone.length === 1 && a.v.axes.at(-1).name === gone[0] && b.v.axes.at(-2)?.name === gone[0];
}

function calculation(l, d) {
  const fill = colour(l)[0], box = el('div', { className: 'figure' });
  // what the loop carries comes first in `yields`, and no result is put together from it
  const pieces = l.loop && l.loop.yields.map(all => all[all.length - l.makes.length]).filter(k => k !== undefined);
  const reads = (pieces || !l.operands.length ? (pieces ?? l.reads.filter(k => !D.run || D.values[k].has.some(h => h.devices.includes(d)))).map(k => [k, []]) : l.operands).map(o => ({ v: D.values[o[0]], cells: readBy(d, o, l.rounds) }));
  const makes = (l.loop ? l.makes.slice(0, 1) : l.makes).map(k => ({ v: D.values[k], cells: D.values[k].has.find(h => h.devices.includes(d))?.cells })).filter(m => m.cells);
  if (!makes.length) return null;
  const made = new Set(makes.flatMap(m => m.v.axes.map(a => a.name)));
  const gone = [...new Set(reads.flatMap(r => r.v.axes.map(a => a.name)))].filter(n => !made.has(n));
  const product = reads.length === 2 && makes.length === 1 && gone.length && gone.every(n => reads.every(r => r.v.axes.some(a => a.name === n))) && (!D.run || multiplied(l, reads, gone, makes[0]));
  if (product) box.append(corner(reads, makes[0], gone, fill));
  else {
    const row = el('div', { className: 'row' }), shown = reads.slice(0, 5);
    const all = [...shown, ...makes].flatMap(r => r.v.axes.map(wholeOf)), big = Math.max(1, ...all);
    const one = r => el('div', { className: 'one' }, picture(r.v, [{ cells: r.cells }], { fill, most: Math.max(26, 104 * Math.max(...r.v.axes.map(wholeOf), 1) / big), high: 58, labels: true }).svg, el('code', {}, r.v.name));
    shown.forEach((r, k) => row.append(k ? el('span', { className: 'between' }, ',') : '', one(r)));
    if (reads.length > 5) row.append(el('span', { className: 'between' }, `and ${reads.length - 5} more`));
    row.append(el('span', { className: 'between' }, reads.length ? `${l.op} →` : `${l.op}:`), ...makes.map(one));
    box.append(row);
    // the same axis can have another name in the result of a run
    if (!D.run && gone.length && l.op !== 'cut' && l.op !== 'join' && l.op !== 'rename') box.append(el('p', { className: 'quiet' }, `${gone.join(', ')}: not in the result`));
  }
  const list = el('table', { className: 'shapes' });
  const line = (what, r) => list.append(el('tr', {}, el('td', { className: 'quiet' }, what), el('td', {}, el('code', {}, r.v.name)), el('td', {}, sizes(r.v, r.cells))));
  reads.slice(0, 8).forEach(r => line(l.loop ? 'yielded' : 'reads', r));
  makes.forEach(r => line('makes', r));
  box.append(list);
  return box;
}

/** Equal axes stand along each other: the first value at the left of the result, the second above it. The axis that is summed meets at the corner. */
function corner([a, b], c, gone, fill) {
  const find = (r, n) => r.v.axes.findIndex(x => x.name === n), has = (r, n) => find(r, n) >= 0;
  const sized = (r, n) => wholeOf(r.v.axes[find(r, n)]);
  const largest = (r, names) => [...names].sort((x, y) => sized(r, y) - sized(r, x))[0] ?? null;
  const names = r => r.v.axes.map(x => x.name);
  const down = largest(a, names(a).filter(n => has(c, n) && !has(b, n))), across = largest(b, names(b).filter(n => has(c, n) && !has(a, n))), inner = largest(a, gone);
  const each = names(c).filter(n => n !== down && n !== across), more = gone.filter(n => n !== inner);
  const s = [down && sized(a, down), sized(a, inner), across && sized(b, across)].map(n => n || 1);
  const scale = Math.min(270 / (s[1] + s[2]), 190 / (s[0] + s[1])), least = [down, inner, across].map((n, k) => { const r = k === 2 ? b : a; return n ? room(r.v.axes[find(r, n)], 14) : 14; }), [D0, I, A] = s.map((n, k) => Math.max(least[k], n * scale));
  const exact = s.every((n, k) => n * scale >= least[k]), gap = 9, left = down ? 8 + 6.4 * `${label(a, down)}`.length : 4, back = each.length ? 5 : 0, top = 18 + back;
  const x1 = left + I + gap, y1 = top + I + gap, W = Math.max(x1 + A + 14 + 6.4 * label(a, inner).length, 200), H = y1 + D0 + 20;
  const svg = document.createElementNS(SVG, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('width', W); svg.setAttribute('height', H); svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', `${a.v.name} times ${b.v.name} is ${c.v.name}; ${gone.join(', ')} is summed`);
  const block = (x, y, w, h, r, rows, columns, letter) => {
    for (let k = back ? 2 : 0; k > 0; k--) shape(svg, 'rect', { x: x + k * 2.5, y: y - k * 2.5, width: w, height: h, fill: 'var(--surface)', stroke: 'var(--edge)' });
    shape(svg, 'rect', { x, y, width: w, height: h, fill: 'var(--surface)', stroke: 'var(--soft)' });
    const part = (n, ownCells) => { if (!n) return [0, 1]; const k = find(r, n), ax = r.v.axes[k], first = ax.window?.[1] ?? 0; return (ownCells ? r.cells[k] : [0, ax.size ?? 1]).map(m => (first + m) / wholeOf(ax)); };
    const put = (own, given) => { const [p, q] = [part(columns, own), part(rows, own)]; shape(svg, 'rect', { x: x + p[0] * w, y: y + q[0] * h, width: (p[1] - p[0]) * w, height: (q[1] - q[0]) * h, fill, ...given }); };
    put(false, { 'fill-opacity': 0.15 });
    put(true, { 'fill-opacity': 0.8 });
    const text = shape(svg, 'text', { x: x + w / 2, y: y + h / 2 + 5, 'text-anchor': 'middle', class: 'letter' }, letter);
    text.append();
  };
  block(left, y1, I, D0, a, down, inner, 'A');
  block(x1, top, A, I, b, inner, across, 'B');
  block(x1, y1, A, D0, c, down, across, 'C');
  // the same dash for the same axis, so that it is not told by colour alone
  const edge = (x, y, X, Y, dash) => shape(svg, 'line', { x1: x, y1: y, x2: X, y2: Y, stroke: 'var(--ink)', 'stroke-width': 2.5, 'stroke-dasharray': dash });
  if (down) { edge(left - 3, y1, left - 3, y1 + D0, 'none'); edge(x1 - 4, y1, x1 - 4, y1 + D0, 'none'); shape(svg, 'text', { x: left - 7, y: y1 + D0 / 2 + 4, 'text-anchor': 'end' }, label(a, down)); }
  if (across) { edge(x1, top - 4 - back, x1 + A, top - 4 - back, '1.5 3'); edge(x1, y1 - 4, x1 + A, y1 - 4, '1.5 3'); shape(svg, 'text', { x: x1 + A / 2, y: 9, 'text-anchor': 'middle' }, label(b, across)); }
  edge(left, y1 + D0 + 4, left + I, y1 + D0 + 4, '6 3'); edge(x1 + A + 4 + back, top, x1 + A + 4 + back, top + I, '6 3');
  shape(svg, 'text', { x: left, y: y1 + D0 + 17 }, label(a, inner));
  shape(svg, 'text', { x: x1 + A + 10 + back, y: top + I / 2 + 4 }, label(b, inner));
  const says = el('p', { className: 'quiet' }, `A · B = C. ${gone.join(', ')} (dashes) meets ${gone.join(', ')}, is summed, and is not in C.`);
  const size = n => { const r = has(a, n) ? a : b, k = find(r, n); return `${n} ${r.cells[k][1] - r.cells[k][0]}`; };
  if (each.length) says.append(` The same for each ${each.map(size).join(' × ')}.`);
  if (more.length) says.append(` Drawn is only ${inner} of them.`);
  if (!exact) says.append(' Some sides are drawn longer than in proportion.');
  return el('div', {}, svg, says);
}
const label = (r, n) => { const k = r.v.axes.findIndex(x => x.name === n), a = r.v.axes[k]; return `${nameOf(a)} ${wholeOf(a)}`; };

/** The cells that are in both. */
const meets = (p, q) => p.map(([a, b], k) => [Math.max(a, q[k][0]), Math.min(b, q[k][1])]);

function exchange(l, d) {
  const teams = teamsOf(l), at = Math.max(0, teams.findIndex(t => t.includes(d))), team = teams[at], fill = colour(l)[0];
  const all = { before: l.reads, after: l.makes }, before = ofThis(l.reads, d) ?? D.values[l.reads[0]], after = ofThis(l.makes, d) ?? D.values[l.makes[0]];
  const own = (v, d) => (v.has.find(h => h.devices.includes(d)) ?? ofThis(v === before ? all.before : all.after, d)?.has.find(h => h.devices.includes(d)));
  // without places or with other values, nothing says whose cells came where
  const told = !before.unknown && !after.unknown && before.number === after.number;
  const shown = team.length > 8 ? [...team.slice(0, 7), team.at(-1)] : team, n = shown.length;
  const wide = Math.max(78, Math.min(130, 440 / n)), W = wide * n, most = wide - 20;
  // so that a piece is as large before as after
  const rooms = {};
  for (const a of [...before.axes, ...after.axes]) rooms[nameOf(a)] = Math.max(rooms[nameOf(a)] ?? 0, room(a, 11));
  let exact = true;
  const draw = (v, d, mark) => {
    const h = own(v, d);
    const p = picture(h ? ofThis(v === before ? all.before : all.after, d) : v, h ? mark(h) : [], { most: Math.min(90, most), high: 46, rooms, fill, never: !h, sheets: h?.part ? { of: h.part[1], own: added(h) } : null });
    exact &&= p.exact;
    return p.svg;
  };
  // the devices that had some of these cells
  const comes = h => !told ? [] : team.map((d, k) => ({ k, has: own(before, d) })).filter(x => x.has).map(x => ({ k: x.k, cells: before.axes.length === after.axes.length ? meets(h.cells, x.has.cells) : h.cells })).filter(x => x.cells.every(([a, b]) => b > a));
  const sum = D.run ? l.op.startsWith('all_reduce') : /\bop=/.test(l.text);
  // each device gets other cells of what this one has
  const gives = told && l.op === 'all_to_all' ? h => team.map((d, k) => ({ cells: meets(h.cells, own(after, d).cells), label: `${k}` })) : null;
  const top = shown.map(d => draw(before, d, h => gives ? gives(h) : [{ cells: h.cells, label: h.part ? '' : `${team.indexOf(d)}` }]));
  const low = shown.map(d => draw(after, d, h => {
    const from = comes(h);
    // if pieces overlap, no device is the only one that had a cell
    const apart = new Set(from.map(f => String(f.cells))).size === from.length;
    return !sum && apart && from.length ? from.map(f => ({ cells: f.cells, label: `${f.k}` })) : [{ cells: h.cells, label: sum ? '' : `${from[0]?.k ?? ''}` }];
  }));
  const high = list => Math.max(...list.map(s => +s.getAttribute('height')));
  const [h1, h2] = [high(top), high(low)], hub = 18 + h1 + 34, H = hub + 26 + 34 + h2 + 34;
  const svg = document.createElementNS(SVG, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('width', W); svg.setAttribute('height', H); svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', `${l.op}: ${n} devices before and after`);
  const middle = k => (k + 0.5) * wide, tall = 26, word = `${l.op}`, pill = word.length * 7.3 + 40;
  const flow = (x0, y0, x1, y1, head) => { shape(svg, 'path', { d: `M${x0} ${y0}C${x0} ${(y0 + y1) / 2} ${x1} ${(y0 + y1) / 2} ${x1} ${y1}`, class: 'flow' }); if (head) shape(svg, 'path', { d: `M${x1 - 4} ${y1 - 6}L${x1} ${y1}L${x1 + 4} ${y1 - 6}`, class: 'flow' }); };
  const into = k => W / 2 + (k - (n - 1) / 2) * Math.min(16, (pill - 24) / n);
  const put = (list, v, y, gives) => list.forEach((s, k) => {
    const d = shown[k], h = own(v, d), w = +s.getAttribute('width'), tallest = +s.getAttribute('height');
    s.setAttribute('x', middle(k) - w / 2); s.setAttribute('y', y + (gives ? h1 : 0) - (gives ? tallest : 0));
    svg.append(s);
    if (h && gives) flow(middle(k), y + h1 + 3, into(k), hub, false);
    if (h && !gives) flow(into(k), hub + tall, middle(k), y - 3, true);
  });
  shown.forEach((d, k) => shape(svg, 'text', { x: middle(k), y: 11, 'text-anchor': 'middle', class: 'row' }, within(team, d)));
  put(top, before, 17, true);
  put(low, after, hub + tall + 34, false);
  shape(svg, 'rect', { x: (W - pill) / 2, y: hub, width: pill, height: tall, rx: 13, fill: 'var(--ink)' });
  signed(svg, l.op, (W - pill) / 2 + 12, hub + 7, 'var(--surface)');
  shape(svg, 'text', { x: (W - pill) / 2 + 30, y: hub + 17.5, class: 'pill' }, word);
  shown.forEach((d, k) => { const h = own(after, d); shape(svg, 'text', { x: middle(k), y: hub + tall + 34 + h2 + 14, 'text-anchor': 'middle' }, h ? size(h.bytes) : 'nothing'); });
  if (n < team.length) shape(svg, 'text', { x: wide * 7, y: 11, 'text-anchor': 'middle' }, '…');
  const says = [], one = own(before, team.find(d => own(before, d)) ?? team[0]), last = own(after, team.find(d => own(after, d)) ?? team[0]);
  if (one) says.push(`Before, above: ${one.part ? 'every device has a part of the sum, as large as the whole' : `${sizes(before, one.cells)} on ${team.filter(d => own(before, d)).length === 1 ? 'one device' : 'each'}`}, ${size(one.bytes)}.`);
  if (last) says.push(`After, below: ${sizes(after, last.cells)}${last.part ? ', still not the whole sum' : ''}. ${low.some(s => s.querySelector('.mark')) ? gives ? 'The numbers above say which device of the group gets the cells, and those below which one had them.' : 'The numbers say which device of the group had the cells.' : ''}`);
  if (l.makes.length > 1 && D.run) says.push('Drawn is the first of its results on each.');
  if (l.order) says.push(sum ? (l.order === 'any' ? 'Every device can add in an order of its own.' : `They are added in the order ${l.order}.`) : `order=${l.order}: which device of the group has each piece.`);
  if (!exact) says.push('Some sides are drawn longer than in proportion.');
  const where = called(team).replace(', the same', '');
  says.push(teams.length > 1 ? `This is group ${at + 1} of ${teams.length} that do it at the same time: ${where}.` : `One group: ${where}.`);
  return el('div', { className: 'figure' }, svg, el('p', { className: 'quiet' }, says.join(' ')));
}
