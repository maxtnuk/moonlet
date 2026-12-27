// Boxes that do the same, such as the nodes of a cluster: one is drawn for all, and a button shows the others.
//
//     node 0, node 1, …, node 15, and node 7 does something else  →  nodes 0–6, 8–15 (that of node 0), node 7

/** Up to so many stay side by side, so that what runs between them can be seen. */
const BESIDE = 2;

/** The boxes of level `k` in the one that begins at device `first`: `[[0, 1, 2], [3]]`. `like(d, start)` says what device `d` of the box from `start` on
 * has to have in common with the one at its place in another box. */
function alikeBoxes(k, first, like) {
  const many = step(k), same = new Map(), all = Array.from({ length: D.levels[k].count }, (_, n) => n);
  for (const n of all) {
    const start = first + n * many, key = Array.from({ length: many }, (_, x) => like(start + x, start)).join();
    same.has(key) ? same.get(key).push(n) : same.set(key, [n]);
  }
  return [...same.values()].flatMap(boxes => boxes.length > BESIDE ? [boxes] : boxes.map(n => [n])).sort((a, b) => a[0] - b[0]);
}

/** Which box is drawn: `draw(n, name, note, folded)` for each, where `note` stands in its title and `folded` says that it stands for others too. `own(n)` is a text that differs if a box has other pieces. */
function drawBoxes(k, first, all, { own, draw, again }) {
  const { name } = D.levels[k];
  return all.flatMap(boxes => {
    const key = `${k} ${first + boxes[0] * step(k)}`, button = (words, then) => el('button', { type: 'button', className: 'fold', onclick: () => { then(); again(); } }, words);
    if (boxes.length === 1) return [draw(boxes[0], `${name} ${boxes[0]}`, [])];
    const names = `${name}s ${ranges(boxes)}`;
    if (S.apart.has(key)) return boxes.map((n, at) => draw(n, `${name} ${n}`, at ? [] : [button(`Draw ${names} as one`, () => S.apart.delete(key))]));
    const differ = new Set(boxes.map(own)).size > 1;
    return [draw(boxes[0], names, [el('span', { className: 'link' }, differ ? `do the same, each with its own pieces: ${name} ${boxes[0]} is drawn` : 'all the same'), button(`Show all ${boxes.length}`, () => S.apart.add(key))], true)];
  });
}
