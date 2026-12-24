// One plan: its times, and the details of a value. `D` is its data, and `at` the elements that it draws into. All of this, up to figures.js, is
// inside one function, which runs once for every plan of the page.

const $ = id => at[id];

// ---- devices

const COUNT = D.levels.reduce((n, l) => n * l.count, 1);
const DEVICE = D.levels.at(-1).name;
const step = k => D.levels.slice(k + 1).reduce((n, l) => n * l.count, 1);
const place = (d, k) => Math.floor(d / step(k)) % D.levels[k].count;

/** `node 0 · all 4 chips` */
function called(devices) {
  if (devices.length === COUNT && COUNT > 1) return `all ${COUNT} ${DEVICE}s, the same`;
  const sets = D.levels.map((_, k) => new Set(devices.map(d => place(d, k))));
  if (sets.reduce((n, s) => n * s.size, 1) !== devices.length) return `${DEVICE}s ${ranges(devices)}`;
  return sets.map((s, k) => {
    const l = D.levels[k];
    return s.size === l.count && l.count > 1 ? `all ${l.count} ${l.name}s` : `${l.name} ${ranges(s)}`;
  }).join(' · ');
}

// ---- clocks

const clocks = D.clocks.map(c => ({ ...c }));
if (D.measured) {
  const m = JSON.parse(D.measured.json), at = new Map(D.lines.map((l, i) => [l.at, i])), spans = D.lines.map(() => []);
  for (const r of m.instructions) {
    if (at.has(r.instruction) && r.middle_run_us) spans[at.get(r.instruction)].push([r.middle_run_us[0] / 1e6, r.middle_run_us[1] / 1e6, [r.device]]);
  }
  clocks.push({ id: 'measured', overlap: true, hidden: null, spans, runs: m.runs, warning: m.warning });
}
/** A loop lasts from its first line to its last one, on every device. */
function loops(spans) {
  D.lines.forEach((l, i) => {
    if (!l.loop || spans[i]?.length) return;
    const all = new Map();
    D.lines.forEach((x, k) => { if (!x.loop && x.rounds.some(([at]) => at === i)) for (const [a, b, devices] of spans[k]) for (const d of devices) all.set(d, [Math.min(a, all.get(d)?.[0] ?? a), Math.max(b, all.get(d)?.[1] ?? b)]); });
    spans[i] = [...Map.groupBy(all, ([, s]) => String(s)).values()].map(same => [...same[0][1], same.map(([d]) => d)]);
  });
  return spans;
}
for (const c of clocks) {
  c.spans = loops([...c.spans]);
  c.total = Math.max(1e-12, ...c.spans.flat().map(s => s[1]));
  const said = { order: 'order only', measured: 'measured' }[c.id] ?? (c.overlap ? 'estimate' : 'estimate, one line at a time');
  c.name = said;
  // devices that do the same at the same time are one row
  const like = Array.from({ length: COUNT }, () => []);
  c.spans.forEach((all, i) => all.forEach((s, g) => s[2].forEach(d => like[d].push(i, g))));
  const rows = new Map();
  like.forEach((l, d) => { const key = l.join(); rows.has(key) ? rows.get(key).push(d) : rows.set(key, [d]); });
  c.rows = [...rows.values()].map(devices => row(c, devices));
}

/** What some devices do: their lanes, each with its lines in the order of time. */
function row(c, devices) {
  const lanes = new Map(), when = new Map();
  c.spans.forEach((all, i) => {
    const s = all.find(s => s[2].includes(devices[0]));
    if (!s) return;
    when.set(i, [s[0], s[1]]);
    // only in a measured run is a loop one bar: there its lines have no times
    if (D.lines[i].loop && c.id !== 'measured') return;
    const lane = D.lines[i].lane;
    if (!lanes.has(lane)) lanes.set(lane, []);
    lanes.get(lane).push({ i, a: s[0], b: s[1] });
  });
  const order = [DEVICE, ...D.levels.map(l => l.link).reverse()];
  const rank = l => { const k = order.indexOf(l); return k < 0 ? order.length : k; };
  const all = [...lanes].sort((x, y) => rank(x[0]) - rank(y[0])).map(([name, spans]) => {
    spans.sort((x, y) => x.a - y.a || x.b - y.b);
    let busy = 0, end = 0;
    for (const s of spans) { busy += Math.max(0, s.b - Math.max(s.a, end)); end = Math.max(end, s.b); }
    return { name, spans, busy, shown: spans.filter(s => s.b > s.a) };
  }).filter(l => l.shown.length || l.name === DEVICE);
  // when each round of a loop is over: not before those that began earlier
  const ends = new Map(D.lines.flatMap((l, i) => l.loop ? [[i, Array(l.loop.count).fill(0)]] : []));
  for (const [i, [, b]] of when) for (const [at, n] of D.lines[i].rounds) ends.get(at)[n] = Math.max(ends.get(at)[n], b);
  for (const all of ends.values()) all.forEach((b, n) => { all[n] = Math.max(b, all[n - 1] ?? 0); });
  const r = { devices, lanes: all, when, ends, layers: [], strip: [] };
  const layers = new Map();
  for (const [i, [a, b]] of when) {
    const l = D.lines[i];
    if (l.layer === null || l.does === 'comm' && l.op === 'send') continue;
    if (!layers.has(l.layer)) layers.set(l.layer, [Infinity, 0]);
    if (b > a) { const x = layers.get(l.layer); x[0] = Math.min(x[0], a); x[1] = Math.max(x[1], b); }
  }
  r.layers = [...layers.keys()].sort((a, b) => a - b);
  const strip = [...layers].filter(([, x]) => x[1] > x[0]).map(([n, [a, b]]) => ({ n, a, b })).sort((x, y) => x.a - y.a);
  if (strip.every((x, k) => !k || x.a >= strip[k - 1].b - 1e-9 * c.total)) r.strip = strip;
  return r;
}

/** Why a line does not begin earlier: the line that it waits for on this device, if that ends when it begins. */
function waitsFor(r, i) {
  let last = null;
  for (const a of D.lines[i].after) if (r.when.has(a) && (last === null || r.when.get(a)[1] > r.when.get(last)[1])) last = a;
  return last;
}

// ---- the state of this plan

const S = {
  // the line that was clicked in the timeline, and its row
  line: null, row: 0,
  // the gap that was clicked, out of `waits`
  wait: null,
  // the value whose details are open, and the line that they are about
  open: null, about: null,
  // whether every device has a card, and the cards of which what was loaded is shown
  each: COUNT <= 4 && !(MANY && COUNT > 2), shelf: new Set(),
};
const clock = () => clocks[T.clock];

/** Goes to a line: to the middle of its time. */
function choose(i, r) {
  S.line = i;
  S.wait = null;
  const c = clock();
  if (r === undefined && !c.rows[S.row]?.when.has(i) || r !== undefined) S.row = r ?? Math.max(0, c.rows.findIndex(x => x.when.has(i)));
  const [a, b] = c.rows[S.row]?.when.get(i) ?? [0, 0];
  T.now = a + (b - a) / 2;
  const [x, y] = [T.from * c.whole, T.to * c.whole];
  if (T.now < x || T.now > y) { const w = T.to - T.from; look(T.now / c.whole - w / 2, T.now / c.whole + w / 2); }
  redraw();
}

/** Opens the details of a value, about the line that does something with it now, or else the one that made it. */
function open(k) {
  const c = clock(), now = c.rows.flatMap(r => current(r)).find(i => D.lines[i].reads.includes(k) || D.lines[i].makes.includes(k));
  const was = S.open === null;
  views.forEach(v => v.plan !== plan && T.open?.plan === v.plan && v.shut());
  S.open = k;
  S.about = now ?? MADE.get(k);
  T.open = { plan, name: base(k) };
  details();
  // the cards are narrower beside it
  if (was) layout(); else moment();
  others();
}
function shut() { S.open = null; T.open = null; details(); layout(); others(); }
/** The same value stands out in the other plans. */
const others = () => views.forEach(v => v.plan !== plan && v.moment());
/** The name of a value without the number of its piece: `x` for `x.i2`. */
const base = k => D.values[k].rounds.length || D.lines[MADE.get(k)].piece === null ? D.values[k].base : D.values[k].name.replace(/\.i\d+$/, '');
