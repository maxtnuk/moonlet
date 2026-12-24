// The details of a value: who has which piece, and the line that they are about.

/** Which devices have which piece of a value. */
function holders(k) {
  const c = clock(), v = D.values[k], maker = MADE.get(k), l = D.lines[S.about], teams = teamsOf(l);
  const own = d => shareOf(d, k);
  /** What some devices have together, drawn in the whole value. */
  const share = (devices, most, high, labels) => {
    const all = [...new Set(devices.map(own).filter(Boolean))], parts = all.filter(h => h.part);
    return picture(v, all.filter((h, k) => all.findIndex(x => String(x.cells) === String(h.cells)) === k), {
      most, high, labels, never: !all.length, fill: colour(D.lines[maker])[0], sheets: parts.length ? { of: parts[0].part[1], own: parts.flatMap(added) } : null,
    });
  };
  const level = (k, first) => {
    const l = D.levels[k], last = k === D.levels.length - 1;
    const inside = el('div', { className: `inside ${last ? 'chips' : 'boxes'}` });
    if (!last) for (let n = 0; n < l.count; n++) inside.append(group(k + 1, first + n * step(k), `${l.name} ${n}`));
    else for (const same of alike(c, first, l.count, v, teams)) inside.append(holder(same, v, own(same[0]), share(same, 90, 44, false).svg, teams));
    return inside;
  };
  const group = (k, first, name) => {
    const l = D.levels[k], many = l.count * step(k), devices = Array.from({ length: many }, (_, n) => first + n);
    const one = teams.length && teams.some(t => t.length === many && t.every(d => devices.includes(d)));
    const box = el('div', { className: `box${one ? ' team' : ''}` }, el('div', { className: 'title' }, name, one ? el('span', { className: 'tag' }, 'one group') : ''));
    {
      const p = share(devices, k ? 120 : 170, k ? 52 : 72, true);
      box.append(el('div', { className: 'share' }, p.svg, el('div', { className: 'has' }, ...together(v, devices.map(own).filter(Boolean), k === 0, p))));
    }
    box.append(level(k, first));
    return box;
  };
  return group(0, 0, D.top ?? 'all');
}

/** Which parts of a sum are in what a device has. */
const added = h => h.sum ?? [h.part[0]];
// a sum that is made in several stages: after the first one, a device has the parts of its whole group
for (const l of D.lines) {
  const own = (k, d) => D.values[k].has.find(h => h.devices.includes(d));
  for (const h of l.makes.flatMap(k => D.values[k].has)) {
    const d = h.devices[0], from = l.reads.map(k => own(k, d)).find(x => x?.part && x.part[1] === h.part?.[1]);
    if (!from) continue;
    const team = l.does === 'comm' && /\bop=/.test(l.text) ? teamsOf(l).find(t => t.includes(d)) ?? [d] : [d];
    h.sum = [...new Set(team.map(x => own(l.reads[0], x) ?? from).filter(x => x.part).flatMap(added))].sort((p, q) => p - q);
  }
}

/** The number of a device, by the levels at which the devices of a group differ: `chip 2`. */
const within = (team, d) => D.levels.map((x, k) => [x, k]).filter(([, k]) => new Set(team.map(d => place(d, k))).size > 1).map(([x, k]) => `${x.name} ${place(d, k)}`).join(' ') || `${DEVICE} ${place(d, D.levels.length - 1)}`;

/** Who gives how much to whom. */
function moved(l) {
  const teams = teamsOf(l), team = teams[0], own = (k, d) => D.values[k].has.find(h => h.devices.includes(d));
  const give = team.filter(d => own(l.reads[0], d)), get = team.filter(d => own(l.makes[0], d));
  if (give.length === team.length) return `${size(l.bytes)} from each ${DEVICE}, ${l.group} ${DEVICE}s together`;
  const to = get.length === 1 ? within(team, get[0]) : `each of ${get.length} ${DEVICE}s`, one = size(own(l.makes[0], get[0])?.bytes ?? 0);
  const from = `${size(l.bytes)} from ${give.map(d => within(team, d)).join(', ')}`;
  return `${from}${one === size(l.bytes) ? '' : `, ${one}`} to ${to}${teams.length > 1 ? `, in each of ${teams.length} groups` : ''}`;
}

/** The groups of devices that do a line together. */
function teamsOf(l) {
  return l.does === 'comm' ? Array.from({ length: l.devices.length / l.group }, (_, k) => l.devices.slice(k * l.group, (k + 1) * l.group)) : [];
}

/** `ffn 4096 of 8192`, for every axis; of a cut axis the whole one is named. */
function sizes(v, cells) {
  return v.axes.map((a, k) => {
    const n = cells[k][1] - cells[k][0], whole = wholeOf(a);
    const most = `${a.bound ? '≤ ' : ''}${whole}`;
    return `${nameOf(a)} ${n === whole ? most : `${n} of ${most}`}`;
  }).join(' × ') || 'one number';
}

/** What a level has of a value, in words. `whole` is for the outermost one. */
function together(v, has, whole, p) {
  if (whole) {
    const what = v.axes.map(a => `${nameOf(a)} ${a.bound ? '≤ ' : ''}${a.window ? `${a.size} of ${a.window[2]}` : a.size ?? '?'}${a.actual !== null && a.actual < a.size ? ` (${a.actual} and padding)` : ''}`).join(' × ') || 'one number';
    const notes = [];
    if (p.rest.length) notes.push(`not drawn: ${p.rest.map(a => `× ${a.name} ${a.size}`).join(' ')}`);
    if (p.deep) notes.push(`into the page: ${nameOf(p.deep)} ${wholeOf(p.deep)}`);
    if (!p.exact) notes.push('some sides are drawn longer than in proportion');
    return [el('b', {}, 'the value'), el('div', {}, `${what}${v.bytes === null ? '' : `, ${size(v.bytes)}`}`), ...notes.map(n => el('div', { className: 'quiet' }, n))];
  }
  if (!has.length) return ['never has it'];
  const cells = v.axes.map((_, k) => [Math.min(...has.map(h => h.cells[k][0])), Math.max(...has.map(h => h.cells[k][1]))]);
  const parts = new Set(has.filter(h => h.part).flatMap(added)), of = has[0].part?.[1], pieces = new Set(has.map(h => String(h.cells))).size;
  const all = cells.every(([a, b], k) => b - a === v.axes[k].size);
  return [el('div', {}, all ? (v.axes.some(a => a.window) ? 'has all of this piece' : 'has all of it') : `has ${sizes(v, cells)}`), el('div', {}, [pieces > 1 && `in ${pieces} pieces`, parts.size && `as ${parts.size} of ${of} parts of a sum`, `${size(has[0].bytes)} on each ${DEVICE}`].filter(Boolean).join(', '))];
}

/** Devices next to each other that have the same and always do the same are one card. */
function alike(c, first, count, v, teams) {
  // groups that are not next to each other have a number on their devices
  const team = d => teams.length > 1 ? teams.findIndex(t => t.includes(d)) : 0;
  const key = d => `${c.rows.findIndex(r => r.devices.includes(d))} ${v ? v.has.findIndex(h => h.devices.includes(d)) : ''} ${team(d)}`, out = new Map();
  for (let d = first; d < first + count; d++) out.has(key(d)) ? out.get(key(d)).push(d) : out.set(key(d), [d]);
  return [...out.values()];
}

function holder(devices, v, has, drawing, teams) {
  const d = devices[0], many = devices.length > 1, team = teams.findIndex(t => t.includes(d));
  // a group that is all of a node has its border already
  const boxed = team >= 0 && teams[team].every((x, k, all) => !k || x === all[k - 1] + 1) && D.levels.some((l, k) => l.count * step(k) === teams[team].length);
  const card = el('div', { className: 'chip' }, el('b', {}, `${DEVICE}${many ? 's' : ''} ${ranges(devices.map(d => place(d, D.levels.length - 1)))}${many ? ', the same' : ''}`));
  if (team >= 0 && !boxed && teams.length > 1) card.append(el('span', { className: 'tag' }, `group ${team + 1} of ${teams.length}`));
  card.append(el('div', { className: 'drawing' }, drawing), el('div', { className: 'has' }, ...words(v, has).map(w => el('div', {}, w))));
  return card;
}

/** What one device has. */
function words(v, has) {
  if (!has) return ['never has it'];
  const pieces = v.axes.map((a, k) => a.over.length ? `${a.name} ${has.cells[k][0]}–${has.cells[k][1] - 1}` : '').filter(Boolean);
  const out = [sizes(v, has.cells)];
  if (pieces.length) out.push(`the cells ${pieces.join(', ')}`);
  if (has.part) out.push(added(has).length > 1 ? `parts ${ranges(added(has).map(k => k + 1))} of ${has.part[1]} of a sum, added` : `part ${has.part[0] + 1} of ${has.part[1]} of a sum`);
  out.push(size(has.bytes));
  return out;
}

// ---- one line of the plan

/** `round 3 of i:0..7` */
const where = rounds => rounds.map(([at, n]) => { const { name, first, count } = D.lines[at].loop; return `round ${n + first} of ${name}:${first}..${first + count - 1}`; }).join(', ');

function details() {
  const box = $('details'), k = S.open;
  box.hidden = k === null;
  $('plan').classList.toggle('wide', k === null);
  if (k === null) return;
  const v = D.values[k], l = D.lines[S.about], dl = el('dl');
  const add = (name, ...what) => { if (what.length) dl.append(el('dt', {}, name), el('dd', {}, ...what)); };
  const go = i => { const b = el('button', { type: 'button', onclick: () => { S.about = i; details(); choose(i); } }, D.lines[i].at); b.setAttribute('aria-pressed', S.about === i); return b; };
  const few = (all, make) => all.length > 9 ? [...all.slice(0, 8).map(make), `and ${all.length - 8} more`] : all.map(make);
  const value = n => { const b = el('button', { type: 'button', onclick: () => { open(n); } }, D.values[n].name); b.setAttribute('aria-pressed', S.open === n); return b; };
  const of = el('dl');
  of.append(el('dt', {}, 'made by'), el('dd', {}, go(MADE.get(k))), el('dt', {}, 'read by'), el('dd', {}, ...(READ[k].length ? few(READ[k], go) : [RETURNED.has(k) ? 'nobody: it is the result' : 'nobody'])));
  add('on', called([...new Set(l.devices)]).replace(', the same', ''));
  for (const c of clocks) {
    const spans = c.spans[S.about], mine = spans.find(s => s[2].some(d => clock().rows[S.row]?.devices.includes(d))) ?? spans[0];
    if (mine) add(c.name, mine[1] > mine[0] ? `${c.id === 'order' ? time(c, mine[0]) : `${time(c, mine[0])} to ${time(c, mine[1])}, ${took(c, mine[1] - mine[0])}`}${c.id === 'measured' ? ` on device ${mine[2][0]}` : ''}` : 'takes no time here');
  }
  add('work', about(l).at(-1) + (l.muls ? `, ${l.muls.toLocaleString('en')} multiplications` : ''));
  if (shown(l)) add('waiting', shown(l));
  add('reads', ...few(l.reads, value));
  add('makes', ...few(l.makes, value));
  add('waits for', ...few(l.after, go));
  add('needed by', ...few(D.lines.map((x, i) => x.after.includes(S.about) ? i : -1).filter(i => i >= 0), go));
  const device = clock().rows[S.row]?.devices.find(d => l.devices.includes(d)) ?? l.devices[0];
  const figure = l.does === 'comm' ? exchange(l, device) : calculation(l, device);
  box.replaceChildren(
    el('div', { className: 'top' }, el('h2', {}, v.name), el('button', { type: 'button', onclick: shut }, 'Close')), el('p', { className: 'type' }, `${v.base} : ${v.type}`, v.rounds.length ? `, ${where(v.rounds)}` : '', v.later ? `. After the loop it is ${v.later}` : ''),
    of, holders(k),
    el('h2', { className: 'next' }, `${l.at}${[l.layer !== null && `, layer ${l.layer}`, l.piece !== null && `, piece ${l.piece}`].filter(Boolean).join('')}`), figure ?? '', el('pre', {}, l.text), dl);
  if (l.why) box.append(el('h2', { className: 'next' }, 'Why it communicates'), el('pre', { className: 'why' }, l.why));
}
