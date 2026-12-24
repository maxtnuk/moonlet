//! What a run has if it exchanges a value of the system in another way: the parts of a sum side by side, or a piece among zeros.
//!
//! ```text
//! in the system                         in the run
//! y = all_reduce(y.p)                   parts = all_gather(y.p)               Terms, along the first dimension
//!                                       y = parts.view(2, 8, 4).sum(0)        all of them added up: y
//!
//! x = all_gather(x)                     a = zeros(8, 4); a[4:8] = x           Placed, the second half
//!                                       all_reduce(a)                         x, if the ranks have different places
//! ```
//!
//! Neither is a value of the system, so an operation that is not named here makes nothing known of them. Which exchange of the system it is
//! instead of is looked up in [`crate::run`].

use std::collections::BTreeSet;
use crate::cells::Cells;
use crate::compute::{Computer, Known, Made, Step};
use crate::log::{Arg, Tensor};
use crate::log::views::VIEWS;
use crate::piece::Piece;
use crate::piece::digit::{Digit, merged, size};
use crate::system::Program;

/// The parts of a sum that all ranks of a group sent, or some of them.
#[derive(Debug, Clone)]
pub(crate) struct Terms {
    /// The exchange of the system that adds them up. Those of another one can be other parts of the same value.
    pub(crate) exchange: usize,
    /// How many there are.
    n: usize,
    /// The whole value, with a digit that says which part it is.
    all: Vec<Piece>,
    /// The parts that were added up. Then no digit says which one it is.
    added: Option<BTreeSet<usize>>,
    /// The parts do not stand in their order. It does not matter for a sum, but which one is at a place is not known.
    mixed: bool,
}

/// The digit of the parts. No axis has this name.
fn part(n: usize) -> Digit {
    Digit::new("+", 1, n)
}

impl Terms {
    /// The part with this number of each of these values.
    pub(crate) fn one(exchange: usize, n: usize, wholes: &[Piece], k: usize) -> Terms {
        Terms { exchange, n, all: wholes.iter().map(|p| p.with(&part(n), k)).collect(), added: None, mixed: false }
    }

    /// All parts one after the other along the first dimension, or along a new one.
    pub(crate) fn every(exchange: usize, n: usize, wholes: &[Piece], shape: &[usize]) -> Option<Terms> {
        let row = |p: &Piece| {
            let mut p = p.clone();
            p.dims.insert(0, vec![part(n)]);
            p.viewed(shape)
        };
        let all: Vec<Piece> = wholes.iter().filter_map(row).collect();
        (!all.is_empty()).then_some(Terms { exchange, n, all, added: None, mixed: false })
    }

    /// Which parts are added up in this, and what the value is with all of them.
    fn sum(&self) -> Option<(BTreeSet<usize>, Vec<Piece>)> {
        if let Some(added) = &self.added {
            return Some((added.clone(), self.all.clone()));
        }
        let d = part(self.n);
        let k = *self.all[0].fixed.get(&d)?;
        let wholes = self.all.iter().filter(|p| p.fixed.get(&d) == Some(&k)).map(|p| {
            let mut p = p.clone();
            p.fixed.remove(&d);
            p
        });
        Some(([k].into(), wholes.collect()))
    }

    pub(crate) fn what(&self, program: &Program) -> String {
        format!("the parts of {}, which the ranks sent to each other", program.name(&self.all[0]))
    }
}

/// A piece of a value where it belongs in a tensor of zeros.
#[derive(Debug, Clone)]
pub(crate) struct Placed {
    pub(crate) all: Vec<Place>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Place {
    pub(crate) own: Piece,
    /// The digit that says which piece it is, and its number.
    pub(crate) digit: Digit,
    pub(crate) number: usize,
    /// The tensor, if the other pieces were there too.
    pub(crate) whole: Piece,
}

impl Placed {
    /// `start`: the first of the `total` cells along `dim` that are not 0. `new`: the piece is one number of a dimension that it does not have.
    fn of(pieces: &[Piece], dim: usize, start: usize, total: usize, new: bool) -> Option<Placed> {
        let mut all = vec![];
        for own in pieces.iter().filter(|p| p.sums.is_empty()) {
            for (digit, number) in &own.fixed {
                let mut whole = own.clone();
                whole.fixed.remove(digit);
                let n = if new { 1 } else { size(own.dims.get(dim)?) };
                let row = merged([digit.clone()].into_iter().chain(if new { vec![] } else { own.dims[dim].clone() }));
                if new { whole.dims.insert(dim, row) } else { whole.dims[dim] = row }
                if digit.count * n == total && number * n == start {
                    all.push(Place { own: own.clone(), digit: digit.clone(), number: *number, whole });
                }
            }
        }
        (!all.is_empty()).then_some(Placed { all })
    }

    pub(crate) fn what(&self, program: &Program) -> String {
        format!("a piece of {} in a tensor of zeros", program.name(&self.all[0].own))
    }
}

impl Computer<'_> {
    /// What the operation makes of such tensors, or that it makes one.
    pub(super) fn apart(&self, outs: &[&Tensor]) -> Option<Vec<Made>> {
        let op = self.op().trim_end_matches('_');
        let tensors: Vec<&Tensor> = self.call.args.iter().flat_map(|a| a.1.tensors()).map(|t| &**t.0).collect();
        let steps: Vec<Option<Step>> = tensors.iter().map(|t| (self.step)(t)).collect();
        let first = steps.iter().flatten().find_map(|s| if let Step::Terms(t) = s { Some(t.clone()) } else { None });
        if let Some(first) = first {
            return match op {
                "add" => self.terms_added(outs[0]).map(|m| vec![m]),
                "sum" => self.terms_summed(outs[0], &first).map(|m| vec![m]),
                _ => self.terms_moved(outs, &first),
            };
        }
        if let [Some(Step::Placed(x))] = &steps[..]
            && VIEWS.contains(&self.op())
        {
            let view = |p: &Place| {
                let get = |_: &Tensor| Ok(vec![p.whole.clone()]);
                let whole = Computer { get: &get, step: &|_| None, ..*self }.found(outs).ok()?.pop()?.ok()?.pop()?;
                (whole.shape() == outs[0].shape).then(|| Place { whole, ..p.clone() })
            };
            let all: Vec<Place> = x.all.iter().filter_map(view).collect();
            return (!all.is_empty()).then(|| vec![Made::Step(Step::Placed(Placed { all }))]);
        }
        match op {
            "cat" => self.placed_by_cat(outs[0]),
            "constant_pad_nd" => self.placed_by_pad(outs[0]),
            _ => None,
        }.map(|p| vec![Made::Step(Step::Placed(p))])
    }

    fn terms(&self, t: &Tensor) -> Option<Terms> {
        if let Some(Step::Terms(t)) = (self.step)(t) { Some(t) } else { None }
    }

    /// Operations that only move cells do the same with the parts as with the value.
    fn terms_moved(&self, outs: &[&Tensor], first: &Terms) -> Option<Vec<Made>> {
        if let Some(mixed) = self.terms_mixed(outs[0], first) {
            return Some(vec![Made::Step(Step::Terms(mixed))]);
        }
        if !VIEWS.contains(&self.op()) && !matches!(self.op(), "slice" | "select" | "split" | "split_with_sizes" | "unbind" | "narrow" | "cat" | "stack") {
            return None;
        }
        let several = matches!(self.op(), "cat" | "stack");
        if first.mixed && !VIEWS.contains(&self.op()) {
            return None;
        }
        let get = |t: &Tensor| -> Known {
            let fits = |x: &Terms| x.exchange == first.exchange && !(several && x.added.is_some());
            self.terms(t).filter(fits).map(|x| x.all).ok_or_else(|| self.unknown(" of parts of a sum and something else"))
        };
        let found = Computer { get: &get, step: &|_| None, ..*self }.found(outs).ok()?;
        let made = outs.iter().zip(found).map(|(o, all)| {
            let all: Vec<Piece> = self.program.alike(all.ok()?).into_iter().filter(|p| p.shape() == o.shape).collect();
            (!all.is_empty()).then(|| Made::Step(Step::Terms(Terms { all, ..first.clone() })))
        });
        made.collect()
    }

    /// All parts, each once, in another order than that of the ranks: `torch.stack([b, a])`, or `stack.flip(0)`.
    fn terms_mixed(&self, out: &Tensor, first: &Terms) -> Option<Terms> {
        if self.op() == "flip" {
            let Arg::List(dims) = self.call.arg("dims") else { return None };
            let [dim] = &dims[..] else { return None };
            let dim = dim.whole()?.rem_euclid(out.shape.len().max(1) as i64) as usize;
            let all: Vec<Piece> = first.all.iter().filter(|p| p.dims[dim] == [part(first.n)]).cloned().collect();
            return (!all.is_empty()).then(|| Terms { all, mixed: true, ..first.clone() });
        }
        let (true, Arg::List(all)) = (matches!(self.op(), "cat" | "stack"), self.call.arg("tensors")) else { return None };
        let mut each: Vec<(usize, &Arg)> = all.iter().map(|a| {
            let x = self.terms(a.tensor()?).filter(|x| x.exchange == first.exchange && x.added.is_none() && !x.mixed)?;
            Some((*x.all[0].fixed.get(&part(x.n))?, a))
        }).collect::<Option<_>>()?;
        if each.len() != first.n || each.is_sorted_by_key(|e| e.0) {
            return None;
        }
        each.sort_by_key(|e| e.0);
        if each.iter().enumerate().any(|(k, e)| e.0 != k) {
            return None;
        }
        // as if they were in order
        let mut call = self.call.clone();
        call.args.iter_mut().filter(|a| a.0 == "tensors").for_each(|a| a.1 = Arg::List(each.iter().map(|e| e.1.clone()).collect()));
        let Made::Step(Step::Terms(made)) = Computer { call: &call, ..*self }.terms_moved(&[out], first)?.pop()? else { return None };
        Some(Terms { mixed: true, ..made })
    }

    /// Two parts, or a part and 0, with which many programs begin.
    fn terms_added(&self, out: &Tensor) -> Option<Made> {
        let (a, b) = (self.call.arg("self"), self.call.arg("other"));
        if *self.call.arg("alpha") != Arg::Number(1.0) || a.tensor().into_iter().chain(b.tensor()).any(|t| t.dtype != out.dtype) {
            return None;
        }
        // a part keeps its shape, and a 0 can have any that fits
        let zero = |x: &Arg| x.number() == Some(0.0) || x.tensor().is_some_and(|t| self.is_zero(t));
        let terms = |x: &Arg| self.terms(x.tensor().filter(|t| t.shape == out.shape)?);
        let (x, y) = match (terms(a), terms(b)) {
            (Some(x), Some(y)) => (x, y),
            (Some(x), None) if zero(b) => return Some(Made::Step(Step::Terms(x))),
            (None, Some(y)) if zero(a) => return Some(Made::Step(Step::Terms(y))),
            _ => return None,
        };
        let ((mut added, mut all), (more, others)) = (x.sum()?, y.sum()?);
        all.retain(|p| others.contains(p));
        if x.exchange != y.exchange || !added.is_disjoint(&more) || all.is_empty() {
            return None;
        }
        added.extend(more);
        Some(if added.len() == x.n { Made::Value(Ok(all)) } else { Made::Step(Step::Terms(Terms { all, added: Some(added), ..x })) })
    }

    /// All parts at once.
    fn terms_summed(&self, out: &Tensor, x: &Terms) -> Option<Made> {
        let (dim, keep) = self.removed(out).ok()?;
        let sum = |p: &Piece| {
            let mut p = p.clone();
            let row = p.dims.remove(dim);
            if keep {
                p.dims.insert(dim, vec![]);
            }
            (row == [part(x.n)] && p.shape() == out.shape).then_some(p)
        };
        let all: Vec<Piece> = x.all.iter().filter_map(sum).collect();
        (x.added.is_none() && !all.is_empty()).then_some(Made::Value(Ok(all)))
    }

    /// Whether every cell is 0, whatever the inputs are.
    pub(crate) fn is_zero(&self, t: &Tensor) -> bool {
        matches!((self.step)(t), Some(Step::Constant(0.0))) || self.cells(t).is_some_and(|c: Cells| c.cells.iter().all(|c| *c == (0.0, 0.0)))
    }

    /// `cat([zeros, x, zeros])`
    fn placed_by_cat(&self, out: &Tensor) -> Option<Placed> {
        let Arg::List(all) = self.call.arg("tensors") else { return None };
        let all: Vec<&Tensor> = all.iter().map(|a| a.tensor().map(|t| &**t)).collect::<Option<_>>()?;
        let dim = self.call.arg("dim").whole().unwrap_or(0).rem_euclid(out.shape.len().max(1) as i64) as usize;
        let other: Vec<usize> = (0..all.len()).filter(|k| !self.is_zero(all[*k])).collect();
        let [k] = other[..] else { return None };
        if all.iter().any(|t| t.dtype != out.dtype || t.shape.len() != out.shape.len()) {
            return None;
        }
        Placed::of(&self.known(all[k]).ok()?, dim, all[..k].iter().map(|t| t.shape[dim]).sum(), out.shape[dim], false)
    }

    /// `F.pad(x, (0, 0, 4, 0))`, which begins with the last dimension.
    fn placed_by_pad(&self, out: &Tensor) -> Option<Placed> {
        let (x, Arg::List(pad)) = (self.call.arg("self").tensor()?, self.call.arg("pad")) else { return None };
        let pad: Vec<i64> = pad.iter().map(Arg::whole).collect::<Option<_>>()?;
        let long: Vec<usize> = (0..pad.len() / 2).filter(|k| pad[2 * k..2 * k + 2] != [0, 0]).collect();
        let [k] = long[..] else { return None };
        if self.call.arg("value").number().unwrap_or(0.0) != 0.0 || pad.iter().any(|n| *n < 0) || x.dtype != out.dtype {
            return None;
        }
        let dim = x.shape.len().checked_sub(k + 1)?;
        Placed::of(&self.known(x).ok()?, dim, pad[2 * k] as usize, out.shape[dim], false)
    }

    /// What a tensor of zeros is after `x` was written to a view of it, which this call made as its result `which`.
    pub(crate) fn written_to(&self, x: &[Piece], outs: &[&Tensor], which: usize) -> Option<Step> {
        let op = self.op();
        let from = self.call.arg("self").tensor().filter(|_| matches!(op, "slice" | "narrow" | "select" | "split" | "split_with_sizes" | "unbind"))?;
        let ranges = self.ranges(op, outs).ok()?;
        let new = matches!(op, "select" | "unbind");
        // an unbind gives one cell for each result, and a select the one that it names
        Placed::of(x, ranges.dim, ranges.each.get(which)?.0, from.shape[ranges.dim], new).map(Step::Placed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;
    use crate::compute::tests::piece;

    /// The second half of `h`, with 4 of 8 cells, in a tensor of zeros.
    #[test_case(1, 4, 8, false => Some(vec![4, 8]); "where it belongs")]
    #[test_case(1, 0, 8, false => None; "where the first half belongs")]
    #[test_case(1, 4, 12, false => None; "in a larger tensor")]
    #[test_case(0, 4, 8, false => Some(vec![8, 4]); "after the rows of the other half")]
    #[test_case(0, 1, 2, true => Some(vec![2, 4, 4]); "with a dimension for the pieces")]
    #[test_case(0, 0, 2, true => None; "at the wrong number of that dimension")]
    fn a_piece_among_zeros(dim: usize, start: usize, total: usize, new: bool) -> Option<Vec<usize>> {
        let own = piece(&[&["t"], &["h"]], &[("h", 1)]);
        // `t` is cut into halves too, of which nothing is said
        let own = Piece { fixed: own.fixed.into_iter().filter(|(d, _)| d.axis == "h").collect(), ..own };
        Some(Placed::of(&[own], dim, start, total, new)?.all[0].whole.shape())
    }

    /// Of three parts.
    #[test]
    fn parts_side_by_side() {
        let whole = piece(&[&["t"], &["h"]], &[]);
        let shape = whole.shape();
        let every = |s: &[usize]| Terms::every(0, 3, std::slice::from_ref(&whole), s).map(|t| t.all[0].dims[0].len());
        assert_eq!(every(&[3, shape[0], shape[1]]), Some(1));
        assert_eq!(every(&[3 * shape[0], shape[1]]), Some(2));
        assert_eq!(every(&[2, shape[0], shape[1]]), None);
        assert_eq!(Terms::one(0, 3, std::slice::from_ref(&whole), 1).sum(), Some(([1].into(), vec![whole.clone()])));
        assert_eq!(Terms::every(0, 3, &[whole], &[3, shape[0], shape[1]]).unwrap().sum(), None);
    }
}
