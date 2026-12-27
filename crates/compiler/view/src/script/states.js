// What a device has of a value, in words: how much of the shape, and how much of every number.

/** One name for all states of a value. The plan has `mlp.p` and `mlp`, which the details say. */
const shortOf = k => { const v = D.values[k]; return v.state ? v.state[0] + v.name.slice(v.base.length) : v.name; };

/** Several devices are the owners of one memory, which has all that they have. */
function stateOf(k, devices, shared) {
  const v = D.values[k], all = shared ? [...new Set(devices.map(d => shareOf(d, k)).filter(Boolean))] : [shareOf(devices[0], k)], [h] = all;
  const cells = v.axes.map((_, n) => [Math.min(...all.map(h => h.cells[n][0])), Math.max(...all.map(h => h.cells[n][1]))]);
  const out = [['shape', lengths(v, cells).join(' × ') || 'one number']];
  if (h.unknown) return out;
  // a value that never was a part of a sum has nothing to say here
  if (h.part) out.push(['value', all.length > 1 && new Set(all.map(h => String(h.part))).size > 1 ? `in ${all.length} parts` : `${added(h).length} of ${h.part[1]} parts`]);
  else if (v.state?.[1]) out.push(['value', 'complete']);
  return out;
}

/** About as wide as these words are drawn. Digits all have the width of the widest one. */
const wideOf = words => [...words].reduce((n, c) => n + (c >= '0' && c <= '9' ? 6.2 : c > '~' ? 9 : 5.3), 0);

/** The width and the rows of these words, if a value is no wider than `widest` for them.
 *
 *     shape 2 × 3 of 6 × 4 of 8 × 8 × 4    →    shape time 3 of 6
 *                                               row 4 of 8
 *                                               + 3 whole axes
 *
 * An axis that is divided always has its numbers, even if the value gets wider. */
function rowsOf(k, devices, shared, widest) {
  const v = D.values[k], long = row => wideOf(row.join(' ').trim()), fits = row => long(row) <= widest + 2;
  const rows = stateOf(k, devices, shared).flatMap(([what, says]) => {
    const row = [[what, says], ['', says]].find(fits);
    if (row) return [row];
    if (what !== 'shape') return [['', says]];
    const all = says.split(' × '), parts = all.map((n, k) => [nameOf(v.axes[k]), n]).filter(([, n]) => n.includes(' of ')), whole = all.length - parts.length;
    if (!parts.length) {
      while (all.length > 1 && !fits(['', `… × ${all.join(' × ')}`])) all.shift();
      return [['', `… × ${all.join(' × ')}`]];
    }
    const out = parts.map(([name, n]) => {
      let most = name.length;
      while (most > 4 && !fits(['', `${cutName(name, most)} ${n}`])) most--;
      return ['', `${cutName(name, most)} ${n}`];
    });
    if (fits(['shape', out[0][1]])) out[0][0] = 'shape';
    return whole ? [...out, ['', `+ ${whole} whole ${whole > 1 ? 'axes' : 'axis'}`]] : out;
  });
  return { rows, wide: Math.max(...rows.map(long)) - 2 };
}

/** `adds 1 + 1 of 4 parts`, for one group of a line. Empty if there is nothing to add or to join. */
function becomes(l, team) {
  const [a, b] = [l.reads[0], l.makes[0]].map(k => D.values[k]), [before, after] = [l.reads, l.makes].map(all => team.map(d => shareOfThis(all, d)));
  if (l.reads.length !== 1 || l.makes.length !== 1 || [...before, ...after].some(h => !h || h.unknown) || a.unknown || b.unknown) return '';
  const sum = all => all.length > 3 && new Set(all).size === 1 ? `${all.length} × ${all[0]}` : all.length > 4 ? '' : all.join(' + ');
  if (before.every(h => h.part)) {
    const all = sum(before.map(h => added(h).length));
    return all && (!after[0].part || added(after[0]).length > added(before[0]).length) ? `adds ${all} of ${before[0].part[1]} parts` : '';
  }
  const k = l.op === 'all_gather' ? a.axes.findIndex((x, n) => before[0].cells[n][1] - before[0].cells[n][0] < after[0].cells[n]?.[1] - after[0].cells[n]?.[0]) : -1;
  const all = k < 0 ? '' : sum(before.map(h => h.cells[k][1] - h.cells[k][0]));
  return all ? `joins ${all} of ${wholeOf(a.axes[k])} ${nameOf(a.axes[k])}` : '';
}
