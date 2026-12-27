// Lines that could run together stand one above the other, in the lane of their device or of its link.
//
//     step     1    2    3                    step     1    2
//     chip    [q ] [dot] [mul]                chip    [a ] [f ]
//             [k ]                                    [b ]
//             [v ]                                    [c ]
//                                                     [+ 2 more]   a click shows all five

const HIGH = 4;

/** `rows`: the lines of each. `more`: for each step those that have no row. */
function piled(c, r, lane) {
  if (c.id !== 'together') return { rows: [lane.shown], more: [] };
  const key = `${r.devices[0]} ${lane.name}`, all = S.tall.has(key);
  if (lane.piled?.all === all) return lane.piled;
  const rows = [[]], more = [], at = new Map();
  let many = 0;
  for (const step of Map.groupBy(lane.shown, s => s.a).values()) {
    many = Math.max(many, step.length);
    const count = all || step.length <= HIGH ? Math.max(step.length, HIGH, rows.length) : HIGH - 1, free = new Set(Array(count).keys()), left = [];
    const put = (s, n) => { free.delete(n); at.set(s.i, n); while (rows.length <= n) rows.push([]); rows[n].push(s); };
    // a line stays beside what it waits for, so that a branch can be followed, and where two meet, the upper one goes on
    for (const s of step) { const n = Math.min(...D.lines[s.i].after.map(p => at.get(p)).filter(n => free.has(n))); if (n < count) put(s, n); else left.push(s); }
    const rest = left.filter(s => { const [n] = free; if (n === undefined) return true; put(s, n); return false; });
    if (rest.length) more.push(rest);
  }
  return lane.piled = { all, key, rows, more, many, hidden: new Set(more.flat().map(s => s.i)) };
}

function unpile(key) {
  S.tall.has(key) ? S.tall.delete(key) : S.tall.add(key);
  scene = null;
  redraw();
}

/** The last row of a lane that has more than there is room for. */
function rest(svg, c, n, { more, key }, { x, y, cut, spots }) {
  for (const all of more) {
    const [a, b] = [cut(x(all[0].a)), cut(x(all[0].b)) - 1.2];
    for (const s of all) spots.set(`${n} ${s.i}`, { a: x(s.a), b: x(s.b), y });
    if (b - a <= 0) continue;
    const e = shape(svg, 'rect', { x: a, y, width: b - a, height: BAR, rx: 3, class: 'rest' }), words = [`+ ${all.length} more`, `+${all.length}`].find(w => w.length * 6.4 + 8 < b - a);
    if (words) shape(svg, 'text', { x: a + 5, y: y + 11.5, class: 'in' }, words);
    hover(e, () => [`${all.length} more in ${time(c, all[0].a)}. Click to show all.`, ...all.slice(0, 12).map(s => `${D.lines[s.i].op}  ${D.lines[s.i].at}`), ...(all.length > 12 ? ['…'] : [])]);
    e.addEventListener('click', ev => { unpile(key); ev.stopPropagation(); });
  }
}
