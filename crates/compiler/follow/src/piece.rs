//! Which cells of a whole value a tensor has, and in which order.
//!
//! An axis of 8 cells that is cut into two pieces has the digits `(8/4) · 4`: the first says which piece, and the second which cell of it. A
//! dimension of a tensor is a list of digits, so reshaping only moves digits, and a digit that the tensor has one number of is fixed.

use std::collections::{BTreeMap, BTreeSet};

/// The number `cell / inner % count` of the cells of an axis.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Digit {
    pub(crate) axis: String,
    pub(crate) inner: usize,
    pub(crate) count: usize,
}

impl Digit {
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

/// A tensor of a run: these cells of the expression `of`, or, with `sums`, only a part of their sum.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct Piece {
    pub(crate) of: moonlet_same::Id,
    pub(crate) dims: Vec<Dim>,
    pub(crate) fixed: Fixed,
    /// Which term of the sum this is, by the digits of the axes that were summed. Several, if sums were added whose terms are divided
    /// among the ranks in different ways.
    pub(crate) sums: Vec<Fixed>,
}

pub(crate) fn size(dim: &[Digit]) -> usize {
    dim.iter().map(|d| d.count).product()
}

/// The same with the fewest digits.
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

/// The same with the fewest digits.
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

/// `dim` in two parts, of which the second has `n` cells. `None` if no digit can be cut there.
fn cut(dim: &[Digit], mut n: usize) -> Option<(Dim, Dim)> {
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
/// other has one cell there, or the same ones again and again. `None` if they have different cells.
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

impl Piece {
    /// Its cells again and again along a dimension: all of them, `n` times.
    pub(crate) fn repeated(&self, dim: usize, n: usize) -> Piece {
        let mut p = self.clone();
        p.dims[dim] = merged([Digit::copies(n)].into_iter().chain(p.dims[dim].drain(..)).collect::<Dim>());
        p
    }

    pub(crate) fn shape(&self) -> Vec<usize> {
        self.dims.iter().map(|d| size(d)).collect()
    }

    /// The same cells with another shape.
    pub(crate) fn viewed(&self, shape: &[usize]) -> Option<Piece> {
        let (mut rest, mut dims) = (self.dims.concat(), vec![]);
        for n in shape.iter().rev() {
            let (outer, inner) = cut(&rest, *n)?;
            dims.insert(0, merged(inner));
            rest = outer;
        }
        rest.iter().all(|d| d.count == 1).then(|| Piece { dims, ..self.clone() })
    }

    /// The cells `start .. start + n` along a dimension, which `keep` says whether it stays. `None` if they are not one number of a digit.
    /// Each `step`th cell of a dimension, from `start` on, which is before `step`.
    pub(crate) fn every(&self, dim: usize, start: usize, step: usize) -> Option<Piece> {
        let (outer, inner) = cut(&self.dims[dim], step)?;
        let (mut p, mut k) = (self.clone(), start);
        let mut fixed: Vec<(Digit, usize)> = p.fixed.into_iter().collect();
        for d in inner.into_iter().rev() {
            fixed.push((d.clone(), k % d.count));
            k /= d.count;
        }
        p.fixed = merged_fixed(fixed);
        p.dims[dim] = merged(outer);
        Some(p)
    }

    pub(crate) fn taken(&self, dim: usize, start: usize, n: usize, keep: bool) -> Option<Piece> {
        if n == 0 || !start.is_multiple_of(n) {
            return None;
        }
        let (outer, inner) = cut(&self.dims[dim], n)?;
        let mut p = self.clone();
        // the number of each digit, the last one first
        let mut k = start / n;
        let mut fixed: Vec<(Digit, usize)> = self.fixed.clone().into_iter().collect();
        for d in outer.into_iter().rev() {
            fixed.push((d.clone(), k % d.count));
            k /= d.count;
        }
        if k > 0 {
            return None;
        }
        p.fixed = merged_fixed(fixed);
        if keep {
            p.dims[dim] = merged(inner);
        } else {
            p.dims.remove(dim);
        }
        Some(p)
    }

    /// The pieces one after the other along `dim`. They must be all numbers of one digit, in order.
    pub(crate) fn joined(parts: &[&Piece], dim: usize) -> Result<Piece, Unjoined> {
        let first = parts[0];
        if parts.iter().any(|p| p.of != first.of || p.dims != first.dims || p.sums != first.sums || !p.fixed.keys().eq(first.fixed.keys())) {
            return Err(Unjoined::Other);
        }
        if parts.len() == 1 {
            return Ok(first.clone());
        }
        let different: Vec<&Digit> = first.fixed.keys().filter(|d| parts.iter().any(|p| p.fixed[*d] != first.fixed[*d])).collect();
        let [d] = different[..] else { return Err(if different.is_empty() { Unjoined::Same } else { Unjoined::Other }) };
        let numbers: Vec<usize> = parts.iter().map(|p| p.fixed[d]).collect();
        let mut sorted = numbers.clone();
        sorted.sort_unstable();
        // they are the numbers of a digit within this one
        let (n, step, low) = (parts.len(), sorted[1] - sorted[0], sorted[0]);
        let whole = step > 0 && sorted.iter().enumerate().all(|(k, x)| *x == low + k * step) && d.count % (step * n) == 0 && (low / step).is_multiple_of(n);
        if !whole {
            return Err(Unjoined::Numbers(numbers));
        }
        if numbers != sorted {
            return Err(Unjoined::Order(numbers.iter().map(|x| (x - low) / step).collect()));
        }
        let mut p = first.clone();
        p.fixed.remove(d);
        let rest = [(Digit::new(&d.axis, d.inner * step * n, d.count / (step * n)), low / (step * n)), (Digit::new(&d.axis, d.inner, step), low % step)];
        p.fixed = merged_fixed(p.fixed.into_iter().chain(rest));
        p.dims[dim] = merged([Digit::new(&d.axis, d.inner * step, n)].into_iter().chain(p.dims[dim].drain(..)).collect::<Dim>());
        Ok(p)
    }

    /// What the ranks have after they added up their parts, or why that is not the sum.
    pub(crate) fn reduced(parts: &[&Piece]) -> Result<Piece, Unreduced> {
        let first = parts[0];
        if parts.iter().any(|p| p.of != first.of || p.dims != first.dims || p.fixed != first.fixed || p.sums.len() != first.sums.len()) {
            return Err(Unreduced::Other);
        }
        if parts.len() == 1 {
            return Ok(first.clone());
        }
        if first.sums.is_empty() {
            return Err(Unreduced::Whole);
        }
        let mut sums = vec![];
        for (k, s) in first.sums.iter().enumerate() {
            if parts.iter().any(|p| !p.sums[k].keys().eq(s.keys())) {
                return Err(Unreduced::Other);
            }
            let (varies, stays): (Vec<&Digit>, Vec<&Digit>) = s.keys().partition(|d| parts.iter().any(|p| p.sums[k][*d] != s[*d]));
            let terms: BTreeSet<Vec<usize>> = parts.iter().map(|p| varies.iter().map(|d| p.sums[k][*d]).collect()).collect();
            if terms.len() != parts.len() {
                return Err(Unreduced::Twice);
            }
            let all: usize = varies.iter().map(|d| d.count).product();
            if all == parts.len() {
                sums.push(stays.into_iter().map(|d| (d.clone(), s[d])).collect::<Fixed>());
                continue;
            }
            // a group of the ranks that divide one axis between them
            let [d] = varies[..] else { return Err(Unreduced::Missing) };
            let numbers: Vec<Piece> = parts.iter().map(|p| Piece { of: 0, dims: vec![vec![]], fixed: [(d.clone(), p.sums[k][d])].into(), sums: vec![] }).collect();
            let mut numbers: Vec<&Piece> = numbers.iter().collect();
            numbers.sort_by_key(|p| p.fixed.values().copied().next());
            let left = Piece::joined(&numbers, 0).map_err(|_| Unreduced::Missing)?;
            sums.push(merged_fixed(left.fixed.into_iter().chain(stays.into_iter().map(|d| (d.clone(), s[d])))));
        }
        if sums.iter().all(|s| s.is_empty()) {
            sums.clear();
        } else if sums.iter().any(|s| s.is_empty()) {
            // one sum is complete, and would be counted again with the rest of the other
            return Err(Unreduced::Missing);
        }
        Ok(Piece { sums, ..first.clone() })
    }

    /// Whether this is `other`, but for axes that have one cell. They say nothing of a value: `[1, 64]` is `[64]`.
    pub(crate) fn same_but_for_single_cells(&self, other: &Piece) -> bool {
        fn long(p: &Piece) -> Vec<&Vec<Digit>> {
            p.dims.iter().filter(|d| !d.is_empty()).collect()
        }
        self.same_in_a_row(other) && long(self) == long(other)
    }

    /// Whether this has the cells of `other` in the same order, in any shape.
    pub(crate) fn same_in_a_row(&self, other: &Piece) -> bool {
        self.of == other.of && self.fixed == other.fixed && self.sums == other.sums && self.dims.iter().flatten().eq(other.dims.iter().flatten())
    }

    /// Without an axis that it has only this number of. `None` if it has other cells, or adds them up.
    pub(crate) fn without(&self, all: &Digit, k: usize) -> Option<Piece> {
        let mut p = self.clone();
        // an axis with one cell has no digits, and one that is fixed can say more than `all`: cell 10 of 12 is cell 1 of the last 3
        let fits = if all.count == 1 { k == 0 } else {
            let (d, n) = self.fixed.iter().find(|(d, _)| d.axis == all.axis && d.inner <= all.inner && d.inner * d.count == all.inner * all.count)?;
            let more = all.inner / d.inner;
            p.fixed.remove(d);
            p.fixed.extend((more > 1).then(|| (Digit::new(&d.axis, d.inner, more), n % more)));
            all.inner.is_multiple_of(d.inner) && n / more == k
        };
        (fits && !p.sums.iter().flat_map(|s| s.keys()).any(|d| d.axis == all.axis)).then_some(p)
    }

    /// As the piece with this number of a value that has one axis more.
    pub(crate) fn with(&self, all: &Digit, k: usize) -> Piece {
        Piece { fixed: merged_fixed(self.fixed.clone().into_iter().chain([(all.clone(), k)])), ..self.clone() }
    }

    /// With the axes that `table` gives for each digit. `None` if a digit does not fit.
    pub(crate) fn renamed(&self, of: moonlet_same::Id, table: &[(Digit, Digit)]) -> Option<Piece> {
        let digit = |d: &Digit| translate(d, table);
        let dims = self.dims.iter().map(|dim| Some(merged(dim.iter().map(digit).collect::<Option<Vec<_>>>()?.concat()))).collect::<Option<_>>()?;
        let mut fixed = vec![];
        for (d, n) in &self.fixed {
            let mut n = *n;
            for d in digit(d)?.into_iter().rev() {
                let count = d.count;
                fixed.push((d, n % count));
                n /= count;
            }
        }
        Some(Piece { of, dims, fixed: merged_fixed(fixed), sums: self.sums.clone() })
    }
}

/// Why pieces do not make a larger one.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Unjoined {
    Other,
    Same,
    Order(Vec<usize>),
    Numbers(Vec<usize>),
}

/// Why adding does not give the sum.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Unreduced {
    /// Not parts of one sum.
    Other,
    /// There is nothing to add.
    Whole,
    /// Several have the same term.
    Twice,
    /// Terms are left out.
    Missing,
}

/// The digit in terms of others: `table` says for digits that cover the axis which ones they are. Axes that are not in the table stay.
fn translate(d: &Digit, table: &[(Digit, Digit)]) -> Option<Dim> {
    if table.iter().all(|(from, _)| from.axis != d.axis) {
        return Some(vec![d.clone()]);
    }
    let mut out: Vec<(usize, Digit)> = vec![];
    for (from, to) in table.iter().filter(|(from, _)| from.axis == d.axis) {
        let (low, high) = (d.inner.max(from.inner), (d.inner * d.count).min(from.inner * from.count));
        if low < high {
            if low % from.inner != 0 || !high.is_multiple_of(low) {
                return None;
            }
            out.push((low, Digit::new(&to.axis, to.inner * (low / from.inner), high / low)));
        }
    }
    out.sort_by_key(|(low, _)| std::cmp::Reverse(*low));
    let out: Dim = out.into_iter().map(|x| x.1).collect();
    (size(&out) == d.count).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case((3, 4), 3, (3, 4), 3 => Some(vec![]); "just this")]
    #[test_case((1, 12), 10, (3, 4), 3 => Some(vec![(1, 3, 1)]); "one cell of it")]
    #[test_case((1, 12), 10, (3, 4), 2 => None; "a cell of another part")]
    #[test_case((6, 2), 1, (3, 4), 3 => None; "more than it")]
    #[test_case((2, 6), 4, (3, 4), 3 => None; "cells that do not fit")]
    fn without_a_part((inner, count): (usize, usize), n: usize, (whole, parts): (usize, usize), k: usize) -> Option<Vec<(usize, usize, usize)>> {
        let p = Piece { of: 0, dims: vec![], fixed: [(Digit::new("h", inner, count), n)].into(), sums: vec![] };
        Some(p.without(&Digit::new("h", whole, parts), k)?.fixed.into_iter().map(|(d, n)| (d.inner, d.count, n)).collect())
    }

    /// Axis, inner and count of a digit.
    type Expected = (usize, usize, usize);

    fn d(axis: &str, inner: usize, count: usize) -> Digit {
        Digit::new(axis, inner, count)
    }

    fn p(dims: &[&[Digit]], fixed: &[(Digit, usize)]) -> Piece {
        Piece { of: 0, dims: dims.iter().map(|d| d.to_vec()).collect(), fixed: fixed.iter().cloned().collect(), sums: vec![] }
    }

    fn term(k: usize, n: usize) -> Piece {
        Piece { sums: vec![[(d("h", 1, n), k)].into()], ..p(&[], &[]) }
    }

    #[test]
    fn views_move_digits() {
        let x = p(&[&[d("a", 1, 4)], &[d("b", 1, 6)]], &[]);
        let y = x.viewed(&[2, 4, 3]).unwrap();
        assert_eq!(y.dims, [vec![d("a", 2, 2)], vec![d("a", 1, 2), d("b", 3, 2)], vec![d("b", 1, 3)]]);
        assert_eq!(y.viewed(&[4, 6]).unwrap(), x);
        // 24 cells, but 8 of them are no equal part of the 6
        assert_eq!(x.viewed(&[3, 8]), None);
        assert_eq!(x.viewed(&[4, 3]), None);
    }

    #[test_case(0, 2, Some(0); "the first half")]
    #[test_case(2, 2, Some(1); "the second half")]
    #[test_case(1, 2, None; "the middle")]
    #[test_case(4, 2, None; "after the end")]
    #[test_case(0, 3, None; "three of four")]
    fn a_part_of_a_dimension(start: usize, n: usize, want: Option<usize>) {
        let half = p(&[&[d("a", 1, 4)]], &[]).taken(0, start, n, true);
        assert_eq!(half, want.map(|k| p(&[&[d("a", 1, 2)]], &[(d("a", 2, 2), k)])));
    }

    #[test_case(&[0, 1, 2, 3], Ok((4, vec![])); "all")]
    #[test_case(&[2, 3], Ok((2, vec![(8, 2, 1)])); "one half")]
    #[test_case(&[1, 3], Ok((2, vec![(4, 2, 1)])); "every other one")]
    #[test_case(&[1, 0], Err(Unjoined::Order(vec![1, 0])); "backwards")]
    #[test_case(&[1, 2], Err(Unjoined::Numbers(vec![1, 2])); "over the middle")]
    #[test_case(&[1, 1], Err(Unjoined::Same); "one twice")]
    fn pieces_joined(numbers: &[usize], want: Result<(usize, Vec<Expected>), Unjoined>) {
        // 16 cells in 4 pieces
        let parts: Vec<Piece> = numbers.iter().map(|k| p(&[&[d("a", 1, 4)]], &[(d("a", 4, 4), *k)])).collect();
        let joined = Piece::joined(&parts.iter().collect::<Vec<_>>(), 0).map(|j| (size(&j.dims[0]) / 4, j.fixed.into_iter().map(|(d, k)| (d.inner, d.count, k)).collect()));
        assert_eq!(joined, want);
    }

    #[test_case(&[0, 1], 2, Ok(true); "both terms")]
    #[test_case(&[0, 1], 4, Ok(false); "a half of the terms")]
    #[test_case(&[0, 0], 2, Err(Unreduced::Twice); "one term twice")]
    #[test_case(&[1, 2], 4, Err(Unreduced::Missing); "terms that are no half")]
    fn terms_added(numbers: &[usize], of: usize, whole: Result<bool, Unreduced>) {
        let parts: Vec<Piece> = numbers.iter().map(|k| term(*k, of)).collect();
        assert_eq!(Piece::reduced(&parts.iter().collect::<Vec<_>>()).map(|p| p.sums.is_empty()), whole);
    }

    #[test_case(&[(d("a", 1, 4), 3)], 3 => true; "this entry")]
    #[test_case(&[(d("a", 1, 4), 2)], 3 => false; "another entry")]
    #[test_case(&[(d("a", 2, 2), 1)], 1 => false; "two entries")]
    #[test_case(&[], 0 => false; "all entries")]
    fn one_entry(fixed: &[(Digit, usize)], k: usize) -> bool {
        let piece = p(&[&[d("b", 1, 6)]], fixed);
        let without = piece.without(&d("a", 1, 4), k);
        without.is_some_and(|w| w.fixed.is_empty() && w.with(&d("a", 1, 4), k) == piece)
    }

    #[test_case(&[&[], &[d("a", 1, 4)], &[d("b", 1, 6)]] => (true, true); "one cell more at the start")]
    #[test_case(&[&[d("a", 1, 4)], &[], &[d("b", 1, 6)], &[]] => (true, true); "one cell in between and at the end")]
    #[test_case(&[&[d("a", 1, 4), d("b", 1, 6)]] => (false, true); "one axis for two")]
    #[test_case(&[&[d("b", 1, 6)], &[d("a", 1, 4)]] => (false, false); "the other order")]
    #[test_case(&[&[], &[d("a", 1, 4)]] => (false, false); "an axis is missing")]
    fn shapes(dims: &[&[Digit]]) -> (bool, bool) {
        let (one, whole) = (p(dims, &[]), p(&[&[d("a", 1, 4)], &[d("b", 1, 6)]], &[]));
        (one.same_but_for_single_cells(&whole), one.same_in_a_row(&whole))
    }

    #[test_case(6, 0, 2 => Some((vec![d("a", 2, 3)], vec![0])); "the even ones")]
    #[test_case(6, 1, 2 => Some((vec![d("a", 2, 3)], vec![1])); "the odd ones")]
    #[test_case(6, 2, 3 => Some((vec![d("a", 3, 2)], vec![2])); "each third")]
    #[test_case(6, 0, 4 => None; "a step that does not divide")]
    fn every_second(n: usize, start: usize, step: usize) -> Option<(Dim, Vec<usize>)> {
        p(&[&[d("a", 1, n)]], &[]).every(0, start, step).map(|p| (p.dims[0].clone(), p.fixed.into_values().collect()))
    }

    #[test]
    fn copies_have_no_number() {
        let twice = p(&[&[d("a", 1, 4)]], &[]).repeated(0, 2);
        assert_eq!(twice.dims, [vec![Digit::copies(2), d("a", 1, 4)]]);
        // both halves are the same, and a half of one is not
        assert_eq!((twice.taken(0, 0, 4, true), twice.taken(0, 4, 4, true)), (Some(p(&[&[d("a", 1, 4)]], &[])), Some(p(&[&[d("a", 1, 4)]], &[]))));
        assert_eq!(twice.taken(0, 6, 2, true), Some(p(&[&[d("a", 1, 2)]], &[(d("a", 2, 2), 1)])));
        assert_eq!(twice.repeated(0, 3).dims, [vec![Digit::copies(6), d("a", 1, 4)]]);
        // a view that cuts the copies, and one that joins them again
        let cut = twice.repeated(0, 2).viewed(&[2, 8]).unwrap();
        assert_eq!(cut.dims, [vec![Digit::copies(2)], vec![Digit::copies(2), d("a", 1, 4)]]);
        assert_eq!(cut.viewed(&[16]).unwrap().dims, [vec![Digit::copies(4), d("a", 1, 4)]]);
    }

    #[test_case(&[d("k", 1, 2), Digit::copies(3)], &[d("k", 1, 2), d("g", 1, 3)] => Some(2); "three times for g")]
    #[test_case(&[d("k", 1, 2), Digit::copies(4)], &[d("k", 1, 2), d("g", 1, 2), d("j", 1, 2)] => Some(2); "for two axes")]
    #[test_case(&[Digit::copies(2), d("k", 1, 2)], &[d("k", 1, 2), d("g", 1, 2)] => None; "in another order")]
    #[test_case(&[d("k", 1, 2), Digit::copies(3)], &[d("k", 1, 3), d("g", 1, 2)] => None; "a digit that is cut")]
    #[test_case(&[Digit::copies(4)], &[Digit::copies(2)] => None; "another size")]
    #[test_case(&[d("k", 1, 2)], &[d("g", 1, 2)] => None; "another axis")]
    fn dimensions_that_go_together(x: &[Digit], y: &[Digit]) -> Option<usize> {
        aligned(x, y).map(|parts| parts.len())
    }

    #[test]
    fn a_sum_that_is_complete_is_not_added_again() {
        let whole = p(&[], &[]);
        assert_eq!(Piece::reduced(&[&whole, &whole]), Err(Unreduced::Whole));
        // s has two terms and t four: after two ranks, s is complete and t is not
        let both = |k: usize| Piece { sums: [term(k % 2, 2).sums, term(k, 4).sums].concat(), ..p(&[], &[]) };
        assert_eq!(Piece::reduced(&[&both(0), &both(1)]), Err(Unreduced::Missing));
    }

    #[test]
    fn other_axes() {
        // g is f (4) and two (2), so g's pieces of 4 cells are halves of f
        let table = [(d("g", 2, 4), d("f", 1, 4)), (d("g", 1, 2), d("two", 1, 2))];
        let piece = p(&[&[d("g", 1, 4)]], &[(d("g", 4, 2), 1)]);
        assert_eq!(piece.renamed(1, &table).unwrap(), Piece { of: 1, ..p(&[&[d("f", 1, 2), d("two", 1, 2)]], &[(d("f", 2, 2), 1)]) });
        // cells of g by threes are none of f and two
        assert_eq!(p(&[&[d("g", 1, 3)]], &[]).renamed(1, &table), None);
    }
}
