//! How the driver goes over the cells of views.

use moonlet_runtime::{Along, View};

/// Loops over the cells of two views of the same shape, the longest rows inside: how many cells, and the steps in both.
fn rows(from: &View, to: &View) -> Vec<(usize, usize, usize)> {
    let mut all: Vec<(usize, usize, usize)> = vec![];
    let mut axes: Vec<(&Along, &Along)> = from.axes.iter().zip(&to.axes).filter(|(a, _)| a.size != 1).collect();
    axes.sort_by_key(|(a, b)| std::cmp::Reverse((b.step, a.step)));
    for (a, b) in axes {
        match all.last_mut() {
            Some((n, x, y)) if *x == a.step * a.size && *y == b.step * b.size => (*n, *x, *y) = (*n * a.size, a.step, b.step),
            _ => all.push((a.size, a.step, b.step)),
        }
    }
    all
}

/// How the driver goes over the cells of two views of the same shape: rows of `width` neighbours, `rows` of them at once, and that from
/// every one of `starts`.
pub(super) struct Pieces {
    pub(super) width: usize,
    /// How many, and the steps in both.
    pub(super) rows: (usize, usize, usize),
    pub(super) starts: Vec<(usize, usize)>,
}

pub(super) fn pieces(from: &View, to: &View) -> Pieces {
    let mut all = rows(from, to);
    // a row of neighbours is one piece, and the longest loop of the others is done by the driver
    let width = if let Some((n, 1, 1)) = all.last().copied() { all.pop(); n } else { 1 };
    let longest = (0..all.len()).max_by_key(|k| all[*k].0);
    let rows = longest.map_or((1, 0, 0), |k| all.remove(k));
    let starts = all.iter().fold(vec![(from.start, to.start)], |s, (n, x, y)| s.iter().flat_map(|(a, b)| (0..*n).map(move |i| (a + i * x, b + i * y))).collect());
    Pieces { width, rows, starts }
}
