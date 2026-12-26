use moonlet_runtime::{Along, View};

/// For two views of the same shape: rows of `width` neighbours, `rows` of them at once, and that from every one of `starts`.
///
/// `{2, 3, 4}` with the steps 20, 5, 1 into the steps 12, 4, 1: lines of 4, 3 of them at once, from 2 starts. If all cells follow each other in
/// both, it is one line of 24.
pub(super) struct Pieces {
    pub(super) width: usize,
    /// How many rows, and how far apart they are in both views, in cells.
    pub(super) rows: (usize, usize, usize),
    pub(super) starts: Vec<(usize, usize)>,
}

impl Pieces {
    pub(super) fn new(from: &View, to: &View) -> Pieces {
        let mut all = Pieces::loops(from, to);
        // a row of neighbours is one piece, and the longest loop of the others is done by the driver
        let width = if let Some((n, 1, 1)) = all.last().copied() { all.pop(); n } else { 1 };
        let longest = (0..all.len()).max_by_key(|k| all[*k].0);
        let rows = longest.map_or((1, 0, 0), |k| all.remove(k));
        let starts = all.iter().fold(vec![(from.start, to.start)], |s, (n, x, y)| s.iter().flat_map(|(a, b)| (0..*n).map(move |i| (a + i * x, b + i * y))).collect());
        Pieces { width, rows, starts }
    }

    /// As few loops as possible over two views of the same shape, with the smallest steps last: how many cells, and the steps in both.
    fn loops(from: &View, to: &View) -> Vec<(usize, usize, usize)> {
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::Name;
    use moonlet_runtime::Buffer;
    use test_case::test_case;

    /// Of three axes with these sizes and steps: the width, the rows with their steps, and how many starts.
    #[test_case([2, 3, 4], [12, 4, 1], [12, 4, 1] => (24, (1, 0, 0), 1); "all cells follow each other")]
    #[test_case([2, 3, 4], [20, 5, 1], [12, 4, 1] => (4, (3, 5, 4), 2); "lines with gaps")]
    #[test_case([2, 3, 4], [1, 2, 6], [12, 4, 1] => (1, (4, 6, 1), 6); "another order")]
    #[test_case([1, 1, 4], [9, 9, 1], [4, 4, 1] => (4, (1, 0, 0), 1); "steps of one cell count for nothing")]
    #[test_case([1, 1, 1], [1, 1, 1], [1, 1, 1] => (1, (1, 0, 0), 1); "one cell")]
    #[test_case([1, 1, 4], [1, 1, 1], [1, 1, 2] => (1, (4, 1, 2), 1); "a line into a column")]
    #[test_case([2, 0, 4], [12, 4, 1], [12, 4, 1] => (0, (2, 12, 12), 1); "nothing")]
    fn of_two_views(sizes: [usize; 3], from: [usize; 3], to: [usize; 3]) -> (usize, (usize, usize, usize), usize) {
        let view = |steps: [usize; 3]| {
            let mut v = View::whole(Buffer(0), ["a", "b", "c"].map(|n| Name::new(n).unwrap()).into_iter().zip(sizes));
            v.axes.iter_mut().zip(steps).for_each(|(a, step)| a.step = step);
            v
        };
        let p = Pieces::new(&view(from), &view(to));
        (p.width, p.rows, p.starts.len())
    }
}
