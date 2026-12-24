// The controls, and the first moment.

function options(select, all, chosen, then) {
  for (const [value, name] of all) select.append(el('option', { value, selected: String(value) === String(chosen) }, name));
  select.addEventListener('change', () => { then(select.value); draw(); });
}

$('name').textContent = D.file;
$('devices').textContent = `${COUNT} ${DEVICE}s: ${D.levels.map(l => `${l.count} ${l.name}s`).join(' × ')}. ${D.lines.length} lines`;
options($('clock'), clocks.map((c, k) => [k, c.name]), S.clock, k => {
  const part = S.now / clock().total;
  S.clock = +k;
  S.now = part * clock().total;
  if (S.line !== null) return choose(S.line);
  if (S.open !== null) details();
});
if (clocks.at(-1).id === 'measured' && S.clock !== clocks.length - 1) S.other = clocks.length - 1;
options($('other'), [[-1, 'nothing'], ...clocks.map((c, k) => [k, c.name])], S.other, k => { S.other = +k; });
$('comparing').hidden = clocks.length < 2;
options($('colour'), Object.entries(COLOURS).filter(([, [, keys]]) => keys.size > 1).map(([k, [name]]) => [k, name]), S.colour, k => { S.colour = k; details(); });
$('in').onclick = () => zoom(0.5, Math.min(S.to, Math.max(S.from, S.now / clock().total)));
$('out').onclick = () => zoom(2);
$('fit').onclick = () => { look(0, 1); draw(); };
$('table').addEventListener('toggle', table);

$('before').onclick = () => { stop(); jump(-1); };
$('after').onclick = () => { stop(); jump(1); };
$('each').checked = S.each;
$('each').onchange = () => { S.each = $('each').checked; layout(); };
for (const x of [0.25, 0.5, 1, 2, 4]) $('speed').append(el('option', { value: x, selected: x === S.speed }, `${x}×`));
$('speed').onchange = () => { S.speed = +$('speed').value; };

let playing = null;
function stop() { cancelAnimationFrame(playing); playing = null; $('play').textContent = 'Play'; }
$('play').onclick = () => {
  if (playing !== null) return stop();
  $('play').textContent = 'Stop';
  const [a, b] = [S.from * clock().total, S.to * clock().total], c = clock();
  if (S.now < a || S.now >= b * (1 - 1e-6)) S.now = a;
  const all = pace(c, a, b), k = Math.max(0, all.findLastIndex(s => s.a <= S.now));
  let last = null, at = all[k].at + all[k].for * (S.now - all[k].a) / (all[k].b - all[k].a || 1), n = k;
  const tick = t => {
    if (c !== clock()) return stop();
    if (last !== null) at += (t - last) / 1000 * S.speed;
    last = t;
    while (n < all.length - 1 && at >= all[n].end) n++;
    const s = all[n];
    S.now = Math.min(b, s.a + (s.b - s.a) * Math.min(1, (at - s.at) / s.for));
    move();
    if (S.now >= b) stop(); else playing = requestAnimationFrame(tick);
  };
  playing = requestAnimationFrame(tick);
};
// whoever moves the time takes over
$('plots').addEventListener('pointerdown', stop);

// ---- keys. By their place on the keyboard, so that they work in every script that the keyboard is set to.

const HELD = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], KeyA: [-1, 0], KeyD: [1, 0], KeyW: [0, -1], KeyS: [0, 1] };
const held = new Map();
let running = null;
/** As long as something is held, the time moves by 0.6 of what is drawn in a second, or the zoom changes four times. */
function hold(name, what) {
  stop();
  held.set(name, what);
  if (running !== null) return;
  let last = null;
  const tick = t => {
    // also a short press moves it a little, and a slow computer does not jump
    const s = last === null ? 0.04 : Math.min(0.1, (t - last) / 1000), sum = k => Math.sign([...held.values()].reduce((n, x) => n + x[k], 0));
    last = t;
    if (sum(1)) { const c = clock(); zoom(4 ** (sum(1) * s), Math.min(S.to, Math.max(S.from, S.now / c.total))); }
    if (sum(0)) glide(sum(0) * 0.6 * s);
    for (const [k, x] of held) if (x.released) held.delete(k);
    running = held.size ? requestAnimationFrame(tick) : null;
  };
  running = requestAnimationFrame(tick);
}
/** It counts until the next frame, so that the shortest press does something. */
const release = name => { const x = held.get(name); if (x) x.released = true; };

addEventListener('keydown', ev => {
  if (ev.key === 'Escape' && !$('keys').matches(':popover-open') && S.open !== null) return shut();
  if (ev.altKey || ev.ctrlKey || ev.metaKey) return;
  const tile = ev.target.closest?.('[data-value]');
  if (tile && (ev.key === 'Enter' || ev.key === ' ')) { ev.preventDefault(); return open(+tile.dataset.value); }
  // those who choose from a list or scroll a text need their keys
  if (ev.target.closest?.('select, pre')) return;
  if (ev.key === '?') { ev.preventDefault(); return $('keys').togglePopover(); }
  const by = { Comma: -1, Period: 1 }[ev.code];
  if (!by && !HELD[ev.code] || ev.shiftKey) return;
  ev.preventDefault();
  if (by) { stop(); jump(by); } else if (!ev.repeat) hold(ev.code, [...HELD[ev.code]]);
});
addEventListener('keyup', ev => release(ev.code));
addEventListener('blur', () => held.clear());
for (const [id, by] of [['left', -1], ['right', 1]]) {
  $(id).addEventListener('pointerdown', ev => { if (ev.button === 0) hold(id, [by, 0]); });
  $(id).addEventListener('click', ev => { if (!ev.detail) { hold(id, [by, 0]); release(id); } });
}
for (const end of ['pointerup', 'pointercancel']) addEventListener(end, () => { release('left'); release('right'); });

// not `click`: while it plays, what was pressed is drawn anew before it is let go
$('now').addEventListener('pointerdown', ev => { const tile = ev.target.closest('[data-value]'); if (tile && ev.button === 0) { ev.preventDefault(); $('tip').hidden = true; open(+tile.dataset.value); } });
// what helps to read a page clicks without a pointer
$('now').addEventListener('click', ev => { const tile = ev.target.closest('[data-value]'); if (tile && !ev.detail) open(+tile.dataset.value); });
$('now').addEventListener('pointermove', ev => {
  const tile = ev.target.closest('[data-value]');
  if (!tile) { $('tip').hidden = true; return; }
  const v = D.values[+tile.dataset.value], i = MADE.get(+tile.dataset.value);
  tip(ev, [v.name, v.type, `made by ${D.lines[i].at}. Click for more.`]);
});
$('now').addEventListener('pointerleave', () => { $('tip').hidden = true; });

const theme = dark => { document.documentElement.dataset.theme = dark ? 'dark' : 'light'; $('theme').textContent = dark ? 'Light' : 'Dark'; };
theme(matchMedia('(prefers-color-scheme: dark)').matches);
$('theme').onclick = () => theme(document.documentElement.dataset.theme !== 'dark');

let width = innerWidth;
addEventListener('resize', () => { if (innerWidth !== width) { width = innerWidth; scene = null; draw(); } });

S.now = lively(clock());
details();
draw();
