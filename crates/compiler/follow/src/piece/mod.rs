//! Which cells of a whole value a tensor has, and in which order.
//!
//! An axis of 8 cells that is cut into two pieces has the digits `(8/4) · 4`: the first says which piece, and the second which cell of it. A
//! dimension of a tensor is a list of digits, so reshaping only moves digits, and a digit that the tensor has one number of is fixed.

pub(crate) mod digit;

use std::collections::BTreeSet;
use crate::piece::digit::{Digit, Dim, Fixed, cut, merged, merged_fixed, size};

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

    pub(crate) fn viewed(&self, shape: &[usize]) -> Option<Piece> {
        let (mut rest, mut dims) = (self.dims.concat(), vec![]);
        for n in shape.iter().rev() {
            let (outer, inner) = cut(&rest, *n)?;
            dims.insert(0, merged(inner));
            rest = outer;
        }
        rest.iter().all(|d| d.count == 1).then(|| Piece { dims, ..self.clone() })
    }

    /// `x[start::step]`, with `start` before `step`.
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

    /// `x[start : start + n]` along a dimension, or without `keep` the entry `x[start]`. `None` if they are not one number of a digit: of 4 cells,
    /// `x[2:4]` is the second half, and `x[1:3]` is nothing.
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

    /// The pieces one after the other along `dim`. They must be all numbers of one digit, in order: of 4 pieces, the last two are a half, and the
    /// two in the middle are nothing.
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
        // the numbers must be those of a smaller digit within `d`: 4 and 5 of 8 are the two numbers within the third pair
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

    /// What the ranks have after they added up their parts, or why that is not the sum. Two of four terms can be a half of it, which another
    /// `all_reduce` completes.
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

    /// Whether this is `other` with neighbouring axes in one dimension, such as 9 × 64 cells for {tok:9, hc:4, hidden:16}. No axis is cut.
    pub(crate) fn joins_axes_of(&self, other: &Piece) -> bool {
        let ends = |p: &Piece| p.dims.iter().scan(0, |n, d| { *n += d.len(); Some(*n) }).collect::<Vec<_>>();
        let all = ends(other);
        self.same_in_a_row(other) && ends(self).iter().all(|n| *n == 0 || all.contains(n))
    }

    /// This piece without the axis of `all`, of which it has only the number `k`. `None` if it has other cells, or adds them up.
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

    /// This piece as a piece of a value that has the axis of `all` too, with the number `k` there.
    pub(crate) fn with(&self, all: &Digit, k: usize) -> Piece {
        Piece { fixed: merged_fixed(self.fixed.clone().into_iter().chain([(all.clone(), k)])), ..self.clone() }
    }

    /// With the axes that `table` gives for each digit. `None` if a digit does not fit.
    pub(crate) fn renamed(&self, of: moonlet_same::Id, table: &[(Digit, Digit)]) -> Option<Piece> {
        let digit = |d: &Digit| d.translate(table);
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

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Unjoined {
    Other,
    Same,
    Order(Vec<usize>),
    Numbers(Vec<usize>),
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;
    use crate::piece::digit::aligned;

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

    #[test_case(&[4, 18] => true; "the last two in one")]
    #[test_case(&[1, 72] => true; "all in one, and a batch of one")]
    #[test_case(&[4, 6, 3] => true; "each in its own")]
    #[test_case(&[8, 9] => false; "an axis is cut")]
    fn axes_in_one_dimension(shape: &[usize]) -> bool {
        let x = p(&[&[d("a", 1, 4)], &[d("b", 1, 6)], &[d("c", 1, 3)]], &[]);
        x.viewed(shape).unwrap().joins_axes_of(&x)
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
