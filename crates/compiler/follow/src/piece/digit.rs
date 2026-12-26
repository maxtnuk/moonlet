//! The digits of the numbers of cells.

use std::collections::BTreeMap;

/// The number `cell / inner % count` of the cells of an axis: with `inner` 3 and `count` 4, it is 2 for the cells 6 to 8 of 12.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Digit {
    pub(crate) axis: String,
    pub(crate) inner: usize,
    pub(crate) count: usize,
}

impl Digit {
    /// All cells of an axis of this size.
    pub(crate) fn all(axis: &str, size: usize) -> Dim {
        if size == 1 { vec![] } else { vec![Digit::new(axis, 1, size)] }
    }

    pub(crate) fn new(axis: &str, inner: usize, count: usize) -> Digit {
        Digit { axis: axis.into(), inner, count }
    }

    /// The same cells again and again, such as after `expand`. It belongs to no axis.
    pub(crate) fn copies(count: usize) -> Digit {
        Digit::new("", 1, count)
    }

    pub(crate) fn is_copy(&self) -> bool {
        self.axis.is_empty()
    }
}

pub(crate) type Dim = Vec<Digit>;

pub(crate) type Fixed = BTreeMap<Digit, usize>;

pub(crate) fn size(dim: &[Digit]) -> usize {
    dim.iter().map(|d| d.count).product()
}

/// The same cells with the fewest digits: two digits of one axis that follow on each other become one.
pub(crate) fn merged(digits: impl IntoIterator<Item = Digit>) -> Dim {
    let mut out: Dim = vec![];
    for d in digits.into_iter().filter(|d| d.count > 1) {
        match out.last_mut() {
            Some(last) if last.is_copy() && d.is_copy() => last.count *= d.count,
            _ if d.is_copy() => out.push(Digit::copies(d.count)),
            Some(last) if last.axis == d.axis && last.inner == d.inner * d.count => (last.inner, last.count) = (d.inner, last.count * d.count),
            _ => out.push(d),
        }
    }
    out
}

pub(crate) fn merged_fixed(fixed: impl IntoIterator<Item = (Digit, usize)>) -> Fixed {
    // which of the copies it is does not matter
    let mut all: Vec<(Digit, usize)> = fixed.into_iter().filter(|(d, _)| d.count > 1 && !d.is_copy()).collect();
    // for each axis, the digit that counts most first
    all.sort_by(|(a, _), (b, _)| a.axis.cmp(&b.axis).then(b.inner.cmp(&a.inner)));
    let mut out: Vec<(Digit, usize)> = vec![];
    for (d, n) in all {
        match out.last_mut() {
            Some((last, k)) if last.axis == d.axis && last.inner == d.inner * d.count => {
                *k = *k * d.count + n;
                (last.inner, last.count) = (d.inner, last.count * d.count);
            }
            _ => out.push((d, n)),
        }
    }
    out.into_iter().collect()
}

/// `dim` in two parts, of which the second has `n` cells: 4 × 6 cells are 2 and 2 × 6 for 12. `None` for 8, where no digit can be cut.
pub(crate) fn cut(dim: &[Digit], mut n: usize) -> Option<(Dim, Dim)> {
    let (mut outer, mut inner) = (dim.to_vec(), vec![]);
    while n > 1 {
        let d = outer.pop()?;
        if n.is_multiple_of(d.count) {
            n /= d.count;
            inner.insert(0, d);
        } else if d.count % n == 0 {
            inner.insert(0, Digit::new(&d.axis, d.inner, n));
            outer.push(Digit::new(&d.axis, d.inner * n, d.count / n));
            n = 1;
        } else {
            return None;
        }
    }
    Some((outer, inner))
}

/// A dimension of two operands that go together cell by cell, in parts that are each the same in both, or that only one of them has: the
/// other has one cell there, or the same ones again and again. `x.repeat_interleave(3)` with the cells `k`, and `y` with `k · g:3`, have the
/// parts `k`, and `g` of `y` alone. `None` if they have different cells.
pub(crate) fn aligned(x: &[Digit], y: &[Digit]) -> Option<Vec<[Dim; 2]>> {
    if x.is_empty() || y.is_empty() || x == y {
        return Some(vec![[x.to_vec(), y.to_vec()]]);
    }
    let (mut x, mut y, mut parts) = (x.to_vec(), y.to_vec(), vec![]);
    while let (Some(a), Some(b)) = (x.last(), y.last()) {
        let (repeated, n) = match (a.is_copy(), b.is_copy()) {
            (true, true) => (true, a.count.min(b.count)),
            (true, false) => (true, a.count),
            (false, true) => (true, b.count),
            (false, false) => (false, a.count.min(b.count)),
        };
        let ((outer_x, inner_x), (outer_y, inner_y)) = (cut(&x, n)?, cut(&y, n)?);
        // of cells that are repeated in both, one has to stay
        let part = match (repeated, inner_x.iter().all(Digit::is_copy), inner_y.iter().all(Digit::is_copy)) {
            (false, ..) if inner_x == inner_y => [inner_x, inner_y],
            (true, _, true) => [inner_x, vec![]],
            (true, true, _) => [vec![], inner_y],
            _ => return None,
        };
        parts.insert(0, part);
        (x, y) = (outer_x, outer_y);
    }
    (size(&x) == 1 && size(&y) == 1).then_some(parts)
}

impl Digit {
    /// The digit in terms of others: `table` says for digits that cover the axis which ones they are. If `g` of 8 cells is `f:4 · two:2`, four
    /// neighbours in `g` are two of `f` with both of `two`. Axes that are not in the table stay. `None` for three neighbours, which are no digits
    /// of `f` and `two`.
    pub(crate) fn translate(&self, table: &[(Digit, Digit)]) -> Option<Dim> {
        if table.iter().all(|(from, _)| from.axis != self.axis) {
            return Some(vec![self.clone()]);
        }
        let mut out: Vec<(usize, Digit)> = vec![];
        for (from, to) in table.iter().filter(|(from, _)| from.axis == self.axis) {
            let (low, high) = (self.inner.max(from.inner), (self.inner * self.count).min(from.inner * from.count));
            if low < high {
                if low % from.inner != 0 || !high.is_multiple_of(low) {
                    return None;
                }
                out.push((low, Digit::new(&to.axis, to.inner * (low / from.inner), high / low)));
            }
        }
        out.sort_by_key(|(low, _)| std::cmp::Reverse(*low));
        let out: Dim = out.into_iter().map(|x| x.1).collect();
        (size(&out) == self.count).then_some(out)
    }
}
