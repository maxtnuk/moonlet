function options(select, all, chosen, then) {
  for (const [value, name] of all) select.append(el('option', { value, selected: String(value) === String(chosen) }, name));
  select.addEventListener('change', () => { then(select.value); compared(); redraw(); });
}

if (folded) {
  options(the('parts'), LEVELS, levelOf(folded.open), n => refold(opened(+n)));
  // for a page where only some are open. It cannot be chosen
  the('parts').append(el('option', { value: -1, hidden: true }, 'some opened'));
}
options(the('clock'), CLOCKS.map((c, k) => [k, c.name]).filter(([k]) => k !== ALIKE), T.clock, k => {
  const part = T.now / whole();
  T.clock = +k;
  T.now = part * whole();
  views.forEach(v => v.again());
});
if (!MANY && CLOCKS.at(-1).id === 'measured' && T.clock !== CLOCKS.length - 1) T.other = CLOCKS.length - 1;
options(the('other'), [[-1, 'nothing'], ...CLOCKS.map((c, k) => [k, c.name]).filter(([k]) => k !== ALIKE)], T.other, k => { T.other = +k; });
the('comparing').hidden = MANY || CLOCKS.length - (ALIKE < 0 ? 0 : 1) < 2;
options(the('colour'), Object.entries(COLOURS).filter(([, [, keys]]) => keys.size > 1).map(([k, [name]]) => [k, name]), T.colour, k => { T.colour = k; views.forEach(v => v.details()); });
the('in').onclick = () => zoom(0.5, Math.min(T.to, Math.max(T.from, T.now / whole())));
the('out').onclick = () => zoom(2);
the('fit').onclick = () => { look(0, 1); redraw(); };
the('table').addEventListener('toggle', table);

the('before').onclick = () => { stop(); jump(-1); };
the('after').onclick = () => { stop(); jump(1); };
the('speed').onchange = () => { T.speed = +the('speed').value; };

let playing = null;
function stop() { cancelAnimationFrame(playing); playing = null; T.playing = false; the('play').textContent = 'Play'; }
the('play').onclick = () => {
  if (playing !== null) return stop();
  the('play').textContent = 'Stop';
  T.playing = true;
  const [a, b] = [T.from * whole(), T.to * whole()], clock = T.clock;
  if (T.now < a || T.now >= b * (1 - 1e-6)) T.now = a;
  const all = pace(a, b), k = Math.max(0, all.findLastIndex(s => s.a <= T.now));
  let last = null, at = all[k].at + all[k].for * (T.now - all[k].a) / (all[k].b - all[k].a || 1), n = k;
  const tick = t => {
    if (clock !== T.clock) return stop();
    if (last !== null) at += (t - last) / 1000 * T.speed;
    last = t;
    while (n < all.length - 1 && at >= all[n].end) n++;
    const s = all[n];
    T.now = Math.min(b, s.a + (s.b - s.a) * Math.min(1, (at - s.at) / s.for));
    move();
    if (T.now >= b) stop(); else playing = requestAnimationFrame(tick);
  };
  playing = requestAnimationFrame(tick);
};
// so that playing does not pull the moment away from the pointer
the('time').addEventListener('pointerdown', stop);

// ---- keys. By their place on the keyboard, so that they work in every script that the keyboard is set to.

const HELD = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], KeyA: [-1, 0], KeyD: [1, 0], KeyW: [0, -1], KeyS: [0, 1] };
const held = new Map();
let running = null;
/** In a second, the time moves by 0.6 of what is drawn, and the zoom changes four times. */
function hold(name, what) {
  stop();
  held.set(name, what);
  if (running !== null) return;
  let last = null;
  const tick = t => {
    // also a short press moves it a little, and a slow computer does not jump
    const s = last === null ? 0.04 : Math.min(0.1, (t - last) / 1000), sum = k => Math.sign([...held.values()].reduce((n, x) => n + x[k], 0));
    last = t;
    if (sum(1)) { zoom(4 ** (sum(1) * s), Math.min(T.to, Math.max(T.from, T.now / whole()))); }
    if (sum(0)) glide(sum(0) * 0.6 * s);
    for (const [k, x] of held) if (x.released) held.delete(k);
    running = held.size ? requestAnimationFrame(tick) : null;
  };
  running = requestAnimationFrame(tick);
}
/** It counts until the next frame, so that the shortest press does something. */
const release = name => { const x = held.get(name); if (x) x.released = true; };

addEventListener('keydown', ev => {
  if (ev.key === 'Escape' && !the('keys').matches(':popover-open') && T.open) return views[T.open.plan].shut();
  if (ev.altKey || ev.ctrlKey || ev.metaKey) return;
  // those who choose from a list or scroll a text need their keys
  if (ev.target.closest?.('select, pre')) return;
  if (ev.key === '?') { ev.preventDefault(); return the('keys').togglePopover(); }
  const by = { Comma: -1, Period: 1 }[ev.code];
  if (!by && !HELD[ev.code] || ev.shiftKey) return;
  ev.preventDefault();
  if (by) { stop(); jump(by); } else if (!ev.repeat) hold(ev.code, [...HELD[ev.code]]);
});
addEventListener('keyup', ev => release(ev.code));
addEventListener('blur', () => held.clear());
for (const [id, by] of [['left', -1], ['right', 1]]) {
  the(id).addEventListener('pointerdown', ev => { if (ev.button === 0) hold(id, [by, 0]); });
  the(id).addEventListener('click', ev => { if (!ev.detail) { hold(id, [by, 0]); release(id); } });
}
for (const end of ['pointerup', 'pointercancel']) addEventListener(end, () => { release('left'); release('right'); });
