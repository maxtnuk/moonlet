function holders(k) {
  const c = clock(), v = D.values[k], maker = MADE.get(k), l = D.lines[S.about], teams = teamsOf(l), value = k;
  // which groups a box has: for each device the place of the first one of its group in the box, and how large the group is
  const team = new Map(teams.flatMap(t => t.map(d => [d, t])));
  const like = (d, start) => `${c.kinds[d]} ${shareOf(d, value) ? 1 : 0}${team.has(d) ? ` ${Math.min(...team.get(d).filter(x => x >= start)) - start} of ${team.get(d).length}` : ''}`;
  const own = d => shareOf(d, k);
  const share = (devices, most, high, labels) => {
    const all = [...new Set(devices.map(own).filter(Boolean))], parts = all.filter(h => h.part);
    return picture(v, all.filter((h, k) => all.findIndex(x => String(x.cells) === String(h.cells)) === k), {
      most, high, labels, never: !all.length, fill: colour(D.lines[maker])[0], sheets: parts.length ? { of: parts[0].part[1], own: parts.flatMap(added) } : null,
    });
  };
  const level = (k, first, folded) => {
    const l = D.levels[k], last = k === D.levels.length - 1;
    const inside = el('div', { className: `inside ${last ? 'chips' : 'boxes'}` });
    if (!last) inside.append(...drawBoxes(k, first, alikeBoxes(k, first, like), {
      own: n => Array.from({ length: step(k) }, (_, x) => placesOf(value)[first + n * step(k) + x]).join(), draw: (n, name, note, alike) => group(k + 1, first + n * step(k), name, note, folded || alike), again: details,
    }));
    else for (const same of alike(c, first, l.count, v, teams)) inside.append(holder(same, v, own(same[0]), share(same, 90, 44, false).svg, teams, folded));
    return inside;
  };
  const group = (k, first, name, note = [], folded = false) => {
    const l = D.levels[k], many = l.count * step(k), devices = Array.from({ length: many }, (_, n) => first + n);
    const one = teams.length && teams.some(t => t.length === many && t.every(d => devices.includes(d)));
    const box = el('div', { className: `box${one ? ' team' : ''}` }, el('div', { className: 'title' }, name, one ? el('span', { className: 'tag' }, 'one group') : '', ...note));
    {
      const p = share(devices, k ? 120 : 170, k ? 52 : 72, true);
      box.append(el('div', { className: 'share' }, p.svg, el('div', { className: 'has' }, ...together(v, devices.map(own).filter(Boolean), k === 0, p))));
    }
    box.append(level(k, first, folded));
    return box;
  };
  return group(0, 0, D.top ?? 'all');
}

/** A device can have several parts of a sum, added: `[0, 1]`. */
const added = h => h.sum ?? [h.part[0]];
// after the first stage of a sum, a device has the parts of its whole group
for (const l of D.lines) for (const k of l.makes) {
  const v = D.values[k];
  if (!v.has.some(h => h.part)) continue;
  const teams = new Map(l.does === 'comm' && /\bop=/.test(l.text) ? teamsOf(l).flatMap(t => t.map(d => [d, t])) : []);
  // another value with the same pieces can have other sums
  v.has = v.has.map(h => {
    const d = h.devices[0], from = l.reads.map(k => shareOf(d, k)).find(x => x?.part && x.part[1] === h.part?.[1]);
    if (!from) return h;
    return { ...h, sum: [...new Set((teams.get(d) ?? [d]).map(x => shareOf(x, l.reads[0]) ?? from).filter(x => x.part).flatMap(added))].sort((p, q) => p - q) };
  });
}

/** Only the levels at which the group differs: `chip 2`. */
const within = (team, d) => D.levels.map((x, k) => [x, k]).filter(([, k]) => new Set(team.map(d => place(d, k))).size > 1).map(([x, k]) => `${x.name} ${place(d, k)}`).join(' ') || `${DEVICE} ${place(d, D.levels.length - 1)}`;

/** The first of these values that a device has. Of a run, ranks can have different ones, if they are not known to be the same. */
const ofThis = (all, d) => D.values[all.find(k => shareOf(d, k))];
const shareOfThis = (all, d) => all.map(k => shareOf(d, k)).find(h => h);

/** The bytes that other devices get from this one, and those that it gets from them. `null` if that is not known: a sum can go in several ways,
 * and the logs of a run do not say which part of its cells a rank keeps. */
function traffic(l, d) {
  const [had, has] = [shareOfThis(l.reads, d), shareOfThis(l.makes, d)], again = /^all_?to_?all/.test(l.op);
  if (D.run || !again && l.op !== 'all_gather' || !had?.cells || !has?.cells) return { gives: again ? null : l.bytes, gets: null };
  const count = cells => cells.reduce((n, [a, b]) => n * Math.max(0, b - a), 1);
  const stays = had.bytes / Math.max(1, count(had.cells)) * count(meets(had.cells, has.cells));
  return { gives: again ? had.bytes - stays : had.bytes, gets: has.bytes - stays };
}

/** `4 chips together: each gives 48 B and gets 48 B` */
function moved(l) {
  // a call of which the logs do not say with whom it met
  if (D.run && (l.group === 1 || !l.reads.length || !l.makes.length)) return `gives ${size(l.bytes)} on each ${DEVICE}`;
  if (l.other) {
    const there = DATA[l.other[0]].name, [from, to] = l.makes.length ? [there, D.name] : [D.name, there];
    return `${size(l.bytes)} from ${from} to ${to}`;
  }
  const teams = teamsOf(l), team = teams[0], own = shareOfThis;
  const give = team.filter(d => own(l.reads, d)), get = team.filter(d => own(l.makes, d));
  if (give.length === team.length) {
    const { gives, gets } = traffic(l, l.devices[0]);
    return `${l.group} ${DEVICE}s together: each ${gives === null ? `has ${size(l.bytes)} before` : `gives ${size(gives)}`}${gets === null ? '' : ` and gets ${size(gets)}`}`;
  }
  const to = get.length === 1 ? within(team, get[0]) : `each of ${get.length} ${DEVICE}s`, one = size(own(l.makes, get[0])?.bytes ?? 0);
  const from = `${size(l.bytes)} from ${give.map(d => within(team, d)).join(', ')}`;
  return `${from}${one === size(l.bytes) ? '' : `, ${one}`} to ${to}${teams.length > 1 ? `, in each of ${teams.length} groups` : ''}`;
}

/** Empty for a line that does not communicate. */
function teamsOf(l) {
  return l.does === 'comm' && !l.other ? Array.from({ length: l.devices.length / l.group }, (_, k) => l.devices.slice(k * l.group, (k + 1) * l.group)) : [];
}

/** `4096 of 8192` for each axis. */
function lengths(v, cells) {
  return v.axes.map((a, k) => {
    const n = cells[k][1] - cells[k][0], whole = wholeOf(a), most = `${a.bound ? '≤ ' : ''}${whole}`;
    return v.unknown ? `${n}` : n === whole ? most : `${n} of ${most}`;
  });
}

/** `ffn 4096 of 8192`. A piece names the axis that it was cut from. */
const sizes = (v, cells) => lengths(v, cells).map((n, k) => `${nameOf(v.axes[k])} ${n}`).join(' × ') || 'one number';

/** `whole` is for the outermost level. */
function together(v, has, whole, p) {
  if (whole) {
    const what = v.axes.map(a => `${nameOf(a)} ${a.bound ? '≤ ' : ''}${a.window ? `${a.size} of ${a.window[2]}` : a.size ?? '?'}${a.actual !== null && a.actual < a.size ? ` (${a.actual} and padding)` : ''}`).join(' × ') || 'one number';
    const notes = [];
    if (p.rest.length) notes.push(`not drawn: ${p.rest.map(a => `× ${a.name} ${a.size}`).join(' ')}`);
    if (p.deep) notes.push(`into the page: ${nameOf(p.deep)} ${wholeOf(p.deep)}`);
    if (!p.exact) notes.push('some sides are drawn longer than in proportion');
    if (v.unknown) notes.push('it is not known how large the whole is, and which cells of it these are');
    return [el('b', {}, v.unknown ? `what one ${DEVICE} has` : 'the value'), el('div', {}, `${what}${v.bytes === null ? '' : `, ${size(v.bytes)}`}`), ...notes.map(n => el('div', { className: 'quiet' }, n))];
  }
  if (!has.length) return ['never has it'];
  if (v.unknown) return ['which cells of the whole is not known'];
  const cells = v.axes.map((_, k) => [Math.min(...has.map(h => h.cells[k][0])), Math.max(...has.map(h => h.cells[k][1]))]);
  const parts = new Set(has.filter(h => h.part).flatMap(added)), of = has[0].part?.[1], pieces = new Set(has.map(h => String(h.cells))).size;
  const all = cells.every(([a, b], k) => b - a === v.axes[k].size);
  return [el('div', {}, all ? (v.axes.some(a => a.window) ? 'has all of this piece' : 'has all of it') : `has ${sizes(v, cells)}`), el('div', {}, [pieces > 1 && `in ${pieces} pieces`, parts.size && `as ${parts.size} of ${of} parts of a sum`, `${size(has[0].bytes)} on each ${DEVICE}`].filter(Boolean).join(', '))];
}

/** Each list is one card: devices next to each other, with the same work and the same cells. */
function alike(c, first, count, v, teams) {
  // two groups that do the same are still two
  const team = d => teams.length > 1 ? teams.findIndex(t => t.includes(d)) : 0;
  const key = d => `${c.kinds[d]} ${v ? v.has.findIndex(h => h.devices.includes(d)) : ''} ${team(d)}`, out = new Map();
  for (let d = first; d < first + count; d++) out.has(key(d)) ? out.get(key(d)).push(d) : out.set(key(d), [d]);
  return [...out.values()];
}

function holder(devices, v, has, drawing, teams, folded) {
  const d = devices[0], many = devices.length > 1, team = teams.findIndex(t => t.includes(d));
  // a group that is all of a node has its border already
  const boxed = team >= 0 && teams[team].every((x, k, all) => !k || x === all[k - 1] + 1) && D.levels.some((l, k) => l.count * step(k) === teams[team].length);
  const card = el('div', { className: 'chip' }, el('b', {}, `${DEVICE}${many ? 's' : ''} ${ranges(devices.map(d => place(d, D.levels.length - 1)))}`, numbered(devices, folded), many ? ', the same' : ''));
  if (team >= 0 && !boxed && teams.length > 1) card.append(el('span', { className: 'tag' }, `group ${team + 1} of ${teams.length}`));
  card.append(el('div', { className: 'drawing' }, drawing), el('div', { className: 'has' }, ...words(v, has).map(w => el('div', {}, w))));
  return card;
}

/** `ffn 13–24 and 1 of padding` for the cells 13 to 25 of an axis of 25 that is padded to 26, and `null` if all are padding. */
function run(a, [from, to]) {
  const end = a.window || a.actual === null ? to : Math.max(from, Math.min(to, a.actual)), more = to - end;
  return end === from && more ? null : `${a.name} ${from}${end - from > 1 ? `–${end - 1}` : ''}${more ? ` and ${a.bound ? 'at least ' : ''}${more} of padding` : ''}`;
}

function words(v, has) {
  if (!has) return ['never has it'];
  const cut = v.axes.map((a, k) => [a, k]).filter(([a, k]) => a.over.length || D.run && !v.unknown && has.cells[k][1] - has.cells[k][0] < a.size);
  const pieces = cut.map(([a, k]) => run(a, has.cells[k])).filter(Boolean), empty = cut.filter(([a, k]) => run(a, has.cells[k]) === null).map(([a]) => a.name);
  const out = [sizes(v, has.cells)];
  if (has.unknown) out.push(`? ${has.unknown}`);
  if (pieces.length) out.push(`the cells ${pieces.join(', ')}`);
  if (empty.length) out.push(`only padding of ${empty.join(', ')}`);
  if (has.part) out.push(added(has).length > 1 ? `parts ${ranges(added(has).map(k => k + 1))} of ${has.part[1]} of a sum, added` : `part ${has.part[0] + 1} of ${has.part[1]} of a sum`);
  out.push(D.run && !has.bytes ? 'a view, without memory of its own' : size(has.bytes));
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
  const figure = l.does !== 'comm' ? calculation(l, device) : l.reads.length && l.makes.length && !(D.run && l.group === 1) ? exchange(l, device) : null;
  box.replaceChildren(
    el('div', { className: 'top' }, el('h2', {}, shortOf(k), shortOf(k) === v.name ? '' : el('span', { className: 'quiet' }, ` · ${v.name} in the plan`)), el('button', { type: 'button', onclick: shut }, 'Close')), el('p', { className: 'type' }, `${v.base} : ${v.type}`, v.rounds.length ? `, ${where(v.rounds)}` : '', v.later ? `. After the loop it is ${v.later}` : ''),
    of, holders(k),
    el('h2', { className: 'next' }, `${l.at}${[l.layer !== null && `, layer ${l.layer}`, l.piece !== null && `, piece ${l.piece}`].filter(Boolean).join('')}`), figure ?? '', el('pre', {}, l.text), dl);
  if (STANDS.has(l)) box.append(el('h2', { className: 'next' }, 'What stands out here'), ...STANDS.get(l).map(t => el('p', {}, t)));
  if (l.why) box.append(el('h2', { className: 'next' }, 'Why it communicates'), el('pre', { className: 'why' }, l.why));
}
