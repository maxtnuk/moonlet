// What a `move` brings from one program to another, drawn over the frames of both.

let above = null;

function moves() {
  const zone = the('below'), zero = zone.getBoundingClientRect();
  if (!above) {
    const [lines, dots] = ['over', 'over dots'].map(name => shape(zone, 'svg', { class: name, 'aria-hidden': 'true' }));
    above = { lines, dots, pills: zone.appendChild(el('div', { className: 'passes' })) };
  }
  above.lines.replaceChildren(); above.dots.replaceChildren(); above.pills.replaceChildren();
  const box = e => { const r = e.getBoundingClientRect(); return { left: r.left - zero.left, right: r.right - zero.left, top: r.top - zero.top, bottom: r.bottom - zero.top }; };
  // where the values will stand: some are still on their way there
  const tiles = (n, k) => [...PARTS[n].cards.querySelectorAll(`.tile[data-value="${k}"] .back`)].map(e => {
    const at = box(e.ownerSVGElement), [x, y, w, h] = ['x', 'y', 'width', 'height'].map(a => +e.getAttribute(a));
    return { left: at.left + x, right: at.left + x + w, top: at.top + y, bottom: at.top + y + h };
  });
  let nth = 0;
  DATA.forEach((D, n) => D.lines.forEach((l, i) => {
    if (!l.other || l.makes.length) return;
    const [m, k] = l.other, [begins, ends] = views[n].clocks[T.clock].spans[i][0];
    if (T.now < begins || T.now >= ends) return;
    const p = (T.now - begins) / (ends - begins), [from, to] = [box(PARTS[n].plan), box(PARTS[m].plan)];
    // in the gap between the frames
    const beside = from.right <= to.left || to.right <= from.left, [a, b] = from.left < to.left || from.top < to.top ? [from, to] : [to, from];
    const x = beside ? (a.right + b.left) / 2 : zero.width / 2, y = beside ? Math.max(a.top, b.top) + 76 + 40 * nth : (a.bottom + b.top) / 2;
    if (beside) nth++;
    const sig = document.createElementNS(SVG, 'svg');
    sig.setAttribute('width', 13); sig.setAttribute('height', 13);
    signed(sig, l.op, 0.5, 0.5, 'var(--surface)');
    above.pills.append(el('div', { className: 'pill', style: `left:${x}px;top:${y}px` }, sig, ` ${l.op} ${D.values[l.reads[0]].state?.[0] ?? D.values[l.reads[0]].name} ${Math.floor(p * 100)} %`));
    for (const e of tiles(n, l.reads[0])) way(e, [x, y], p * 2, false);
    for (const e of tiles(m, DATA[m].lines[k].makes[0])) way(e, [x, y], p * 2 - 1, true);
  }));
}

/** Between a value and the pill, from the side of the value that is nearer. */
function way(e, [X, Y], p, arrives) {
  const x = (e.left + e.right) / 2, down = Y > e.bottom, [y, end] = down ? [e.bottom, Y - 12] : [e.top, Y + 12], m = (y + end) / 2, u = down ? 1 : -1;
  const line = shape(above.lines, 'path', { d: arrives ? `M${X} ${end}C${X} ${m} ${x} ${m} ${x} ${y}` : `M${x} ${y}C${x} ${m} ${X} ${m} ${X} ${end}`, class: 'link' });
  if (arrives) shape(above.lines, 'path', { d: `M${x - 4} ${y + 6 * u}L${x} ${y}L${x + 4} ${y + 6 * u}`, class: 'link head' });
  if (p <= 0 || p >= 1) return;
  const at = line.getPointAtLength(line.getTotalLength() * p);
  shape(above.dots, 'circle', { cx: at.x, cy: at.y, r: 4, class: 'dot' });
}
