// What is said about all plans together.

function compared() {
  if (!MANY || PROGRAMS) return;
  const lines = DATA[0].own && DATA.map(D => D.own), t = el('table'), head = el('tr'), k = T.clock, waits = views[0].waits() !== null, order = counted(CLOCKS[k]), hidden = views.some(v => v.clocks[k].hidden !== null), counts = new Set(views.map(v => v.count)).size > 1;
  // nobody has all that at once if the lines only could run together
  const held = CLOCKS[k].id !== 'together';
  const all = ['plan', ...(lines ? ['only in its placement'] : []), ...(counts ? ['devices'] : []), ...(order ? ['steps'] : ['takes', 'computing']), ...(waits ? ['waiting'] : []), ...(hidden ? ['communication hidden'] : []), 'sent by a device', ...(held ? ['most in the memory of one'] : [])];
  head.append(...all.map(h => el('th', {}, h)));
  t.append(head);
  views.forEach((v, n) => {
    const c = v.clocks[k], row = el('tr'), number = (...x) => el('td', { className: 'number' }, ...x), f = v.figures();
    row.append(el('th', {}, DATA[n].name));
    if (lines) row.append(el('td', {}, ...(lines[n].length ? lines[n].map(l => el('code', {}, l)) : ['nothing'])));
    row.append(...(counts ? [number(`${v.count}`)] : []), ...(order ? [number(`${c.total}`)] : [number(time(c, c.total), el('small', {}, sooner(c))), number(percent(f.busy))]), ...(waits ? [number(percent(v.waits()))] : []));
    if (hidden) row.append(number(c.hidden === null ? '' : percent(c.hidden)));
    row.append(number(size(f.sent)), ...(held ? [number(size(f.most))] : []));
    t.append(row);
  });
  the('compared').replaceChildren(t);
}

function legend() {
  const box = the('legend'), item = (fill, name) => { const i = el('i'); fill === 'waits' ? i.className = 'waits' : i.style.background = fill; return el('span', {}, i, name); };
  const lines = DATA.flatMap(D => D.lines), c = CLOCKS[T.clock];
  box.replaceChildren();
  const [what, keys] = COLOURS[T.colour], all = [...keys].sort((a, b) => a - b);
  if (T.colour === 'kind') box.append(item('var(--c0)', 'computes'), item('var(--c1)', 'communicates'));
  else if (Math.max(...all) > 7) box.append(item('var(--even)', `even ${what}`), item('var(--odd)', `odd ${what}: neighbours take turns, the number says which`));
  else all.forEach(k => box.append(item(`var(--c${k})`, `${what} ${k}`)));
  if (T.colour !== 'kind' && lines.some(l => l[T.colour] === null && l.does !== 'load') || c.id === 'measured') box.append(item('var(--none)', T.colour === 'kind' ? 'reads files' : `no ${what}`));
  for (const op of new Set(lines.filter(l => l.does === 'comm').map(l => l.op))) {
    const svg = document.createElementNS(SVG, 'svg');
    svg.setAttribute('width', 13); svg.setAttribute('height', 13);
    signed(svg, op, 0.5, 0.5, 'var(--ink)');
    box.append(el('span', { className: 'sign' }, svg, `${op}${SAYS[op] ? `: ${SAYS[op]}` : ''}`));
  }
  if (DATA.some(D => D.memories)) {
    const svg = document.createElementNS(SVG, 'svg');
    svg.setAttribute('width', 13); svg.setAttribute('height', 13);
    shape(svg, 'rect', { x: 2, y: 2, width: 9, height: 9, class: 'crate' });
    box.append(el('span', { className: 'sign' }, svg, 'copy: from one memory to another'));
    if (T.colour === 'kind') box.append(el('span', {}, el('i', { className: 'copies' }), 'copies, which the device does like computing'));
  }
  if (c.overlap && (!DATA[0].run || document.querySelector('#time .gap'))) box.append(item('waits', c.id === 'trace' ? 'computes nothing while something is on its way' : 'computes nothing: waits'));
  if (c.overlap && c.id === 'estimate') { const i = el('i', { className: 'keeps' }); box.append(el('span', {}, i, 'communication that somebody waits for')); }
  if (!DATA[0].run && c.id !== 'together') box.append(el('span', {}, `right: how much of the whole time the lane is busy${DATA.some(D => D.memories) ? ', and how full a memory is at most' : ''}`));
}

function table() {
  if (the('table').open) the('table').querySelector('div').replaceChildren(...views.flatMap((v, n) => [...(MANY ? [el('h2', {}, DATA[n].name)] : []), v.table()]));
}
