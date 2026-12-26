// The modules of a run. What a closed one computes from one communication to the next is one bar, so that a page of many layers can be read.
// Communication and what stands out always have a bar of their own.
//
//     mm, silu, all_reduce, add in `mlp`, which is closed  →  mlp, all_reduce, mlp (2)

const WHOLE = DATA[0], CALLS = WHOLE.run?.modules ?? [];
const calledAs = k => CALLS[k].name;
const aroundOf = l => { const out = []; for (let k = l.within; k !== undefined; k = CALLS[k].within) out.unshift(k); return out; };
const isLayer = k => /(^|\.)\d+$/.test(calledAs(k));
/** For each line the calls that it is in, the outermost first. Without those that have the layers in them, such as `model`: they are always open. */
const AROUND = (() => {
  const all = WHOLE.lines.map(aroundOf);
  const above = new Set(all.flatMap(c => c.slice(0, Math.max(0, c.findIndex(isLayer)))).map(calledAs));
  return all.map(c => c.filter(k => !above.has(calledAs(k))));
})();
const DEEPEST = Math.max(0, ...AROUND.filter((_, i) => WHOLE.lines[i].does === 'compute').map(c => c.length));
/** The names of the modules that are open if the first `n` of each line are. */
const opened = n => new Set(AROUND.flatMap(c => c.slice(0, n)).map(calledAs));
const MARKED = new Set(WHOLE.run?.found.flatMap(f => f.lines));
/** With fewer bars, all of them have room for their names. */
const FEW = 40;

/** `layers.0.mlp.gate` → `mlp.gate`: the layer is above the bars already. */
const inLayer = name => name.replace(/^.*?(?:^|\.)\d+\.(?=.*[^\d.])/, '');

/** The data of the page with one line for each bar. `at` leads from a time of the whole run to one of these lines, and `back` from there. */
function fold(open) {
  const bars = [], to = [], last = [];
  WHOLE.lines.forEach((l, i) => {
    const key = l.does === 'compute' && !MARKED.has(i) ? AROUND[i].find(k => !open.has(calledAs(k))) : undefined, before = last[l.devices[0]];
    // nothing else may be between them on any of the devices
    const joins = key !== undefined && before?.key === key && String(WHOLE.lines[before.of[0]].devices) === String(l.devices) && l.devices.every(d => last[d] === before);
    const bar = joins ? before : { key, of: [], n: bars.length };
    if (!joins) bars.push(bar);
    bar.of.push(i);
    to[i] = bar.n;
    if (l.does !== 'load') for (const d of l.devices) last[d] = bar;
  });

  // of values, only those stay that something outside of the bar reads
  const returned = new Set(WHOLE.returns), readIn = WHOLE.values.map(() => new Set());
  WHOLE.lines.forEach((l, i) => l.reads.forEach(k => readIn[k].add(to[i])));
  const values = [], number = new Map();
  for (const b of bars) {
    const made = b.of.flatMap(i => WHOLE.lines[i].makes), own = new Set(made);
    b.reads = [...new Set(b.of.flatMap(i => WHOLE.lines[i].reads))].filter(k => !own.has(k));
    b.makes = b.of.length === 1 ? made : made.filter(k => returned.has(k) || [...readIn[k]].some(n => n !== b.n));
    for (const [k, v] of withMemory(made, b.makes)) { number.set(k, values.length); values.push(v); }
  }

  const spansOf = c => bars.map(b => b.of.length === 1 ? c.spans[b.of[0]] : joined(b.of.flatMap(i => c.spans[i])));
  // of the clock with the order, only the times at which a bar begins or ends stay, and these become one step apart
  const spans = spansOf(WHOLE.clocks[0]), cuts = [...new Set([0, ...spans.flat().filter(([a, b]) => b > a).flatMap(([a, b]) => [a, b])])].sort((a, b) => a - b);
  const steps = t => { const k = Math.max(0, cuts.findLastIndex(c => c <= t)); return k + (k < cuts.length - 1 ? (t - cuts[k]) / (cuts[k + 1] - cuts[k]) : 0); };
  const ofSteps = t => { const k = Math.min(cuts.length - 1, Math.floor(t)); return cuts[k] + (k < cuts.length - 1 ? (t - k) * (cuts[k + 1] - cuts[k]) : 0); };
  const at = t => T?.clock ? t : steps(t), back = t => T?.clock ? t : ofSteps(t);

  const times = new Map(), lines = bars.map(b => {
    const first = WHOLE.lines[b.of[0]], around = AROUND[b.of[0]], inside = b.of.map(i => WHOLE.lines[i]);
    const l = {
      ...first, reads: b.reads.map(k => number.get(k)), makes: b.makes.map(k => number.get(k)), after: [...new Set(inside.flatMap(x => x.after).map(i => to[i]))].filter(n => n !== b.n),
      // the innermost open one around it, which can be closed
      inside: around.length ? calledAs(around.at(-1)) : null, closes: around.map(calledAs).findLast(name => open.has(name)), module: around.length ? inLayer(calledAs(around.at(-1))) : null,
    };
    if (b.of.length === 1) return l;
    const name = calledAs(b.key), nth = (times.get(name) ?? 0) + 1, depth = around.indexOf(b.key) + 1;
    times.set(name, nth);
    const parts = [...new Set(b.of.map(i => AROUND[i][depth]).filter(k => k !== undefined).map(k => calledAs(k).startsWith(`${name}.`) ? calledAs(k).slice(name.length + 1) : calledAs(k)))];
    const most = Math.max(...first.devices.map(d => b.makes.reduce((n, k) => n + (values[number.get(k)].has.find(h => h.devices.includes(d))?.bytes ?? 0), 0)));
    const text = inside.map(x => x.text), more = text.length - 60;
    return { ...l, at: nth > 1 ? `${name} (${nth})` : name, op: name, bytes: most, opens: name, count: b.of.length, parts: isLayer(b.key) && parts.length ? parts : [inLayer(name)], text: [...text.slice(0, more > 0 ? 60 : undefined), ...(more > 0 ? [`and ${more} more`] : [])].join('\n') };
  });
  // the clock knows the lines by their numbers here
  const data = { ...WHOLE, values, lines, returns: WHOLE.returns.map(k => number.get(k)), clocks: WHOLE.clocks.map((c, k) => ({ ...c, spans: k ? spansOf(c) : spans.map(s => s.map(([a, b, devices]) => [steps(a), steps(b), devices])) })) };
  data.run = { ...WHOLE.run, found: WHOLE.run.found.map(f => ({ ...f, lines: [...new Set(f.lines.map(i => to[i]))] })) };
  return { data, open, to, number, at, back };
}

/** The values `kept` of those that a bar makes. If one is a view and the value with the memory is gone, it has the memory now. */
function withMemory(made, kept) {
  const owner = new Map(made.map(k => [WHOLE.values[k].name, WHOLE.values[k]])), stays = new Set(kept.map(k => WHOLE.values[k].name)), now = new Map();
  const cells = h => h.cells.reduce((n, [a, b]) => n * (b - a), 1);
  return kept.map(k => {
    const v = WHOLE.values[k], from = v.view && owner.get(v.view[0]);
    if (!from || stays.has(v.view[0])) return [k, v];
    if (now.has(from)) return [k, { ...v, view: [now.get(from), v.view[1]] }];
    now.set(from, v.name);
    const bytes = h => { const own = from.has.find(x => x.devices.includes(h.devices[0])); return own && cells(own) ? Math.min(own.bytes, own.bytes / cells(own) * cells(h)) : 0; };
    return [k, { ...v, view: undefined, has: v.has.map(h => ({ ...h, bytes: bytes(h) })) }];
  });
}

/** For each device from the first beginning to the last end. Devices with the same times are together. */
function joined(spans) {
  const own = new Map();
  for (const [a, b, devices] of spans) for (const d of devices) { const s = own.get(d) ?? [a, b]; own.set(d, [Math.min(s[0], a), Math.max(s[1], b)]); }
  return [...Map.groupBy([...own], ([, s]) => String(s)).values()].map(same => [...same[0][1], same.map(([d]) => d)]);
}

/** What is drawn now. `null` if the logs name no module. */
let folded = null;
if (CALLS.length) {
  const bars = WHOLE.clocks[0].spans.filter(all => all.some(s => s[1] > s[0])).length;
  folded = fold(opened(bars > FEW ? 0 : DEEPEST));
  DATA[0] = folded.data;
}

/** Opens and closes modules. The moment and the part of the time that is drawn stay where they are in the program. */
function refold(open) {
  const was = folded, [now, from, to] = [T.now, T.from * whole(), T.to * whole()].map(was.back), { value, ...kept } = views[0].kept(), k = [...was.number].find(([, n]) => n === value)?.[0];
  stop();
  folded = fold(open);
  DATA[0] = folded.data;
  views[0] = view(DATA[0], PARTS[0], 0, kept);
  clocked();
  known.clear();
  T.now = folded.at(now);
  look(folded.at(from) / whole(), folded.at(to) / whole());
  T.open = null;
  the('parts').value = levelOf(open);
  redraw();
  if (folded.number.has(k)) views[0].open(folded.number.get(k)); else views[0].details();
}
const openModule = name => refold(new Set([...folded.open, name]));
/** With all that is inside of it, so that it opens again as it did first. */
function closeModule(name) {
  const inside = new Set(AROUND.flatMap(c => { const n = c.findIndex(k => calledAs(k) === name); return n < 0 ? [] : c.slice(n).map(calledAs); }));
  refold(new Set([...folded.open].filter(m => !inside.has(m))));
}
/** How many of the modules around each line are open, or -1 if that differs. */
const levelOf = open => { for (let n = 0; n <= DEEPEST; n++) { const all = opened(n); if (all.size === open.size && [...all].every(m => open.has(m))) return n; } return -1; };
/** The choices, by how many modules are open around each line. */
const LEVELS = Array.from({ length: DEEPEST + 1 }, (_, n) => [n, n === DEEPEST ? 'every operation' : n ? `modules, ${n + 1} deep` : AROUND.some(c => c.some(isLayer)) ? 'layers' : 'modules']);
