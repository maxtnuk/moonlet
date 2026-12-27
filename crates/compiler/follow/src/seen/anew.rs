//! What is computed from all cells that a rank has along one dimension, and is the same for each cell of the other dimensions.
//!
//! ```text
//! rank 0: q {tok, heads 0..2, hd:8}    torch.cat([-q[…, 4:], q[…, :4]], -1)  → value 7, heads 0..2, and a new axis of 8 cells
//! rank 1: q {tok, heads 2..4, hd:8}    the same                              → value 7, heads 2..4
//! rank 1: the halves in another order                                        → value 8
//! ```
//!
//! Which halves these are makes it another value. Which heads the rank has does not.

use std::collections::{BTreeMap, BTreeSet};
use crate::piece::Piece;
use crate::piece::digit::{merged_fixed, Digit, Fixed};
use crate::seen::value::{Axis, Value, Values};

impl Values {
    /// `dim` becomes a new axis of `n` cells, computed from all cells of the parts along it. This has to be a linear operation, so that parts of
    /// sums stay parts of a sum. `None` if the other dimensions of the parts do not have the same cells.
    pub(super) fn anew(&mut self, how: &str, parts: &[Piece], dim: usize, n: usize) -> Option<Piece> {
        let copies = |p: &&Piece| p.dims.iter().enumerate().filter(|(k, _)| *k != dim).flat_map(|x| x.1).filter(|d| d.is_copy()).count();
        let first = parts.iter().min_by_key(copies)?;
        let named = parts.iter().map(|p| self.as_in(p, first, dim)).collect::<Option<Vec<_>>>()?;
        let mut fixed: Vec<Fixed> = named.iter().map(|x| x.fixed.clone()).collect();
        let shared = split_off_shared(&mut fixed, &named.iter().map(|x| &x.axes).collect::<Vec<_>>());
        if named.iter().any(|x| x.sums != first.sums) {
            return None;
        }
        let own: Vec<Fixed> = named.iter().zip(fixed).map(|(x, f)| f.into_iter().chain(x.others.clone()).collect()).collect();
        // a rank that uses only its half has a piece of something, and one that uses both or a half of its piece does what all others do
        let mut numbers: BTreeMap<&Digit, BTreeSet<usize>> = BTreeMap::new();
        for (d, k) in own.iter().flatten() {
            numbers.entry(d).or_default().insert(*k);
        }
        let within = |d: &Digit| parts.iter().chain([first]).any(|p| self.is_within_a_piece(p.of, d));
        let is_program = numbers.iter().all(|(d, k)| k.len() == d.count || within(d));
        let along: Vec<_> = parts.iter().zip(&named).zip(&own).map(|((p, x), own)| (&p.dims[dim], &x.to, own)).collect();
        let key = (format!("anew {how} {n} {along:?}"), parts.iter().map(|p| p.of).collect());
        let ids: Vec<_> = parts.iter().map(|p| p.of).collect();
        let of = self.add(key, |all, id| Value {
            axes: all.get(first.of).axes.iter().cloned().chain([Axis { name: new_axis(id), shown: format!("dim {dim}"), size: n, piece: n }]).collect(),
            place: all.place_after(&ids, is_program),
            basis: all.basis(&ids),
        });
        let mut dims = first.dims.clone();
        dims[dim] = Digit::all(&new_axis(of), n);
        Some(Piece { of, dims, fixed: shared, sums: first.sums.clone() })
    }

    /// The axes of `p` by the names that they have in `first`, whose dimensions other than `dim` must have the same cells.
    fn as_in(&self, p: &Piece, first: &Piece, dim: usize) -> Option<Named> {
        let mut to: BTreeMap<String, String> = BTreeMap::new();
        for (_, (d, e)) in p.dims.iter().zip(&first.dims).enumerate().filter(|(k, _)| *k != dim) {
            if d.len() != e.len() {
                return None;
            }
            for (x, y) in d.iter().zip(e) {
                // cells that are the same for all heads go with each head
                if x.is_copy() && x.count == y.count {
                    continue;
                }
                let same = !y.is_copy() && (x.inner, x.count) == (y.inner, y.count);
                let axis = |of, d: &Digit| self.get(of).axes.iter().find(|a| a.name == d.axis).map(|a| (a.size, a.piece));
                if !same || axis(p.of, x) != axis(first.of, y) || *to.entry(x.axis.clone()).or_insert_with(|| y.axis.clone()) != y.axis {
                    return None;
                }
            }
        }
        // such as the heads, if each rank has one and no dimension for them
        for a in &self.get(first.of).axes {
            if !to.contains_key(&a.name) && to.values().all(|x| *x != a.name) && self.get(p.of).axes.contains(a) {
                to.insert(a.name.clone(), a.name.clone());
            }
        }
        if to.values().collect::<BTreeSet<_>>().len() != to.len() {
            return None;
        }
        let renamed = |d: &Digit| to.get(&d.axis).map(|axis| Digit::new(axis, d.inner, d.count));
        let sums = p.sums.iter().map(|s| s.iter().map(|(d, k)| Some((renamed(d)?, *k))).collect()).collect::<Option<_>>()?;
        let (mut fixed, mut others) = (Fixed::new(), Fixed::new());
        for (d, k) in &p.fixed {
            match renamed(d) {
                Some(d) => fixed.insert(d, *k),
                None => others.insert(d.clone(), *k),
            };
        }
        let axes = p.dims.iter().flatten().chain(p.fixed.keys()).filter_map(|d| to.get(&d.axis).cloned()).collect();
        Some(Named { to, axes, fixed, others, sums })
    }
}

fn new_axis(id: moonlet_same::Id) -> String {
    format!("{id}.new")
}

struct Named {
    to: BTreeMap<String, String>,
    /// The axes of its dimensions and fixed digits, by the names in the first piece.
    axes: BTreeSet<String>,
    fixed: Fixed,
    /// Of axes that the first piece does not have, by their own names.
    others: Fixed,
    sums: Vec<Fixed>,
}

/// Takes out of `all` the digits of which all pieces with that axis have one number. Cells 4 and 5 of 8 are both in the third pair, and are its
/// first and its second cell: the pair is taken out, and the cells within it are left.
fn split_off_shared(all: &mut [Fixed], axes: &[&BTreeSet<String>]) -> Fixed {
    let mut shared = vec![];
    let digits: BTreeSet<Digit> = all.iter().flat_map(|f| f.keys().cloned()).collect();
    for d in digits.into_iter().filter(|d| all.iter().zip(axes).all(|(f, a)| f.contains_key(d) || !a.contains(&d.axis))).collect::<Vec<_>>() {
        let numbers: Vec<Option<usize>> = all.iter_mut().map(|f| f.remove(&d)).collect();
        let used: Vec<usize> = numbers.iter().flatten().copied().collect();
        let within = (1..=d.count).find(|n| d.count.is_multiple_of(*n) && used.iter().all(|k| k / n == used[0] / n)).unwrap_or(d.count);
        shared.push((Digit::new(&d.axis, d.inner * within, d.count / within), used[0] / within));
        for (f, k) in all.iter_mut().zip(numbers).filter(|_| within > 1) {
            f.extend(k.map(|k| (Digit::new(&d.axis, d.inner, within), k % within)));
        }
    }
    merged_fixed(shared)
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;
    use crate::seen::tests::cells;

    const HALVES: &str = "aten::slice(self=%0, dim=1, start=0, end=2, step=1) -> %2:float32[2,2]&0 @ f.py:1\naten::slice(self=%0, dim=1, start=2, end=4, step=1) -> %3:float32[2,2]&0 @ f.py:1\n";

    /// Of `x`, which has two of the 4 rows on each rank, and all 4 columns.
    #[test_case(&format!("{HALVES}aten::neg(self=%3) -> %4:float32[2,2]&4 @ f.py:2\naten::cat(tensors=[%4, %2], dim=1) -> %9:float32[2,4]&9 @ f.py:3\n") => ["0/4 0/4", "2/4 0/4", "one value"]; "rotary")]
    #[test_case(&format!("{HALVES}aten::cat(tensors=[%2, %3], dim=1) -> %9:float32[2,4]&9 @ f.py:3\n") => ["0/4 0/4", "2/4 0/4", "one value"]; "the halves as they were")]
    #[test_case("aten::slice(self=%0, dim=1, start=FROM, end=FROM+2, step=1) -> %2:float32[2,2]&0 @ f.py:1\naten::slice(self=%0, dim=1, start=OTHER, end=OTHER+2, step=1) -> %3:float32[2,2]&0 @ f.py:1
aten::cat(tensors=[%2, %3], dim=1) -> %9:float32[2,4]&9 @ f.py:3\n" => ["0/4 0/4", "2/4 0/4", "two values"]; "each rank in another order")]
    #[test_case("aten::slice(self=%0, dim=1, start=1, end=4, step=1) -> %9:float32[2,3]&0 @ f.py:1\n" => ["0/4 0/3", "2/4 0/3", "one value"]; "three of four columns")]
    #[test_case("aten::slice(self=%0, dim=1, start=RANK, end=RANK+2, step=1) -> %9:float32[2,2]&0 @ f.py:1\n" => with |c: Vec<String>| assert_eq!(c[2], "two values", "{c:?}"); "other columns on each rank")]
    #[test_case(&format!("{HALVES}aten::stack(tensors=[%3, %2], dim=2) -> %9:float32[2,2,2]&9 @ f.py:3\n") => ["0/4 0/2 0/2", "2/4 0/2 0/2", "one value"]; "stacked")]
    #[test_case("aten::slice(self=%0, dim=1, start=0, end=4, step=2) -> %9:float32[2,2]&0 @ f.py:1\n" => ["0/4 0/2 at 0/2", "2/4 0/2 at 0/2", "one value"]; "every second column")]
    #[test_case("aten::cat(tensors=[%0, %0], dim=0) -> %9:float32[4,4]&9 @ f.py:3\n" => ["0/4 0/4 at 0/2", "0/4 0/4 at 1/2", "one value"]; "a half twice, and which half it is")]
    #[test_case("aten::slice(self=%0, dim=1, start=FROM, end=FROM+2, step=1) -> %2:float32[2,2]&0 @ f.py:1\naten::neg(self=%2) -> %4:float32[2,2]&4 @ f.py:1\naten::slice(self=%0, dim=1, start=OTHER, end=OTHER+2, step=1) -> %3:float32[2,2]&0 @ f.py:1
aten::cat(tensors=[%4, %3], dim=1) -> %9:float32[2,4]&9 @ f.py:3\n" => ["0/4 0/4", "2/4 0/4", "two values"]; "each rank with the negative of another half")]
    #[test_case("aten::t(self=%0) -> %2:float32[4,2]&0 @ f.py:1\naten::mm(self=%2, mat2=%0) -> %3:float32[4,4]&3 @ f.py:1\naten::cat(tensors=[%3, %1], dim=1) -> %9:float32[4,8]&9 @ f.py:2\n" => ["?", "?", "two values"]; "a part of a sum and something whole")]
    #[test_case("input w %5:float32[4,2]&5 at [0,FROM]\naten::slice(self=%1, dim=1, start=0, end=2, step=1) -> %2:float32[4,2]&1 @ f.py:1\naten::cat(tensors=[%5, %2], dim=1) -> %9:float32[4,4]&9 @ f.py:2\n" => ["0/4 0/4 at 0/2", "0/4 0/4 at 1/2", "one value"]; "the columns of a rank and others")]
    fn one_dimension(lines: &str) -> Vec<String> {
        cells(lines)
    }

    /// Each of 4 ranks has one row of `w`, gets all of them, and joins two. Rows 0 and 1, and 2 and 3, are halves of all, and the others are none.
    #[test]
    fn rows_that_the_ranks_choose() {
        let log = |r: usize| format!("moonlet recording 1\nrank {r} of 4\ninput w %0:float32[1,2]&0 at [{r},0]\nbegin 0 c10d::_allgather_base_(output_tensor=%1:float32[4,2]&1, input_tensor=%0, async_op=false, config=none) group 0 [0,1,2,3] @ f.py:1
began 0 -> [%1, ?Work]\nwaited 0\naten::slice(self=%1, dim=0, start={r}, end={}, step=1) -> %2:float32[1,2]&1 @ f.py:2\naten::slice(self=%1, dim=0, start={}, end={}, step=1) -> %3:float32[1,2]&1 @ f.py:2
aten::neg(self=%2) -> %4:float32[1,2]&4 @ f.py:3\naten::cat(tensors=[%4, %3], dim=0) -> %5:float32[2,2]&5 @ f.py:4\nfinished\n", r + 1, (r + 1) % 4, (r + 1) % 4 + 1);
        let s = crate::seen::seen(&(0..4).map(|r| (format!("rank{r}.rec"), log(r))).collect::<Vec<_>>(), &|_, _, _| None).unwrap();
        let lost: Vec<bool> = s.steps.iter().map(|steps| steps.last().unwrap().makes[0].cells.as_ref().unwrap().unplaced.is_some()).collect();
        assert_eq!(lost, [false, true, false, true]);
    }

    /// How many cells are below a digit, how many numbers it has, and which one it is.
    type Shown = (usize, usize, usize);

    /// The numbers of a digit in each piece, and what is taken out of all of them and what is left.
    #[test_case(&[(8, 4), (8, 5)], &[true, true] => (vec![(2, 4, 2)], vec![vec![(1, 2, 0)], vec![(1, 2, 1)]]); "two of a pair")]
    #[test_case(&[(8, 4), (8, 4)], &[true, true] => (vec![(1, 8, 4)], vec![vec![], vec![]]); "the same")]
    #[test_case(&[(8, 3), (8, 4)], &[true, true] => (vec![], vec![vec![(1, 8, 3)], vec![(1, 8, 4)]]); "of two pairs")]
    #[test_case(&[(8, 4), (0, 0)], &[true, false] => (vec![(1, 8, 4)], vec![vec![], vec![]]); "one does not have the axis")]
    #[test_case(&[(8, 4), (0, 0)], &[true, true] => (vec![], vec![vec![(1, 8, 4)], vec![]]); "one has all cells of it")]
    fn what_is_shared(numbers: &[(usize, usize)], has: &[bool]) -> (Vec<Shown>, Vec<Vec<Shown>>) {
        let mut all: Vec<Fixed> = numbers.iter().map(|(count, k)| (*count > 0).then(|| (Digit::new("a", 1, *count), *k)).into_iter().collect()).collect();
        let axes: Vec<BTreeSet<String>> = has.iter().map(|h| h.then(|| "a".to_string()).into_iter().collect()).collect();
        let shared = split_off_shared(&mut all, &axes.iter().collect::<Vec<_>>());
        let show = |f: &Fixed| f.iter().map(|(d, k)| (d.inner, d.count, *k)).collect::<Vec<_>>();
        (show(&shared), all.iter().map(show).collect())
    }
}
