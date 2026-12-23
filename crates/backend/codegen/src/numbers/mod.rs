//! Axes with an upper bound, `tok:..4096`: the numbers that depend on their sizes, as formulas in the source.
//!
//! What such a program means is said by the programs with a number in the place of the bound ([`moonlet::sizes`]). So the source is made from
//! several of these programs at once, its *versions*: everything that is a number in the source is worked out for each of them, by
//! the code that the interpreter uses, as a [`Num`]. If all versions agree, the source has that number. Otherwise it has a formula, and the
//! formula gives the right number in every version, or there is no source.
//!
//! # Why these versions are enough
//! Every number is a product: a constant, and for each axis some of n (its size) and ⌈n/k⌉ (its cells in one of k pieces). Let two different
//! products of ⌈n/k⌉ be equal for n = 1, so that their constants are equal, and take the smallest k that they do not have equally often.
//! For n = k + 1, ⌈n/k⌉ is 2 and the factors with a larger k are 1, so there the products differ. The versions have n = 1 and
//! n = k + 1 for every k, so only one product fits, unless k is as large as the bound: then the factor is always 1. Where a device's
//! cells end before the padding is no product, and is written from the place where they start.

mod bounded;
mod formulas;

pub(crate) use bounded::Bounded;
pub(crate) use formulas::{Formulas, Used};

use std::ops::Range;

/// A number of the source: what it is in every version of the program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Num(pub Vec<usize>);

impl Num {
    /// The number, if it is the same in every version.
    pub fn fixed(&self) -> Option<usize> {
        self.0.iter().all(|n| *n == self.0[0]).then_some(self.0[0])
    }

    pub fn times(&self, n: usize) -> Num {
        Num(self.0.iter().map(|m| m * n).collect())
    }

    /// The number of the last version, which has the largest sizes.
    pub fn largest(&self) -> usize {
        self.0[self.0.len() - 1]
    }

    pub fn less(&self, other: &Num) -> Num {
        self.zip(other, |a, b| a - b)
    }

    fn zip(&self, other: &Num, f: impl Fn(usize, usize) -> usize) -> Num {
        Num(self.0.iter().zip(&other.0).map(|(a, b)| f(*a, *b)).collect())
    }
}

/// The first and the last number of every version, as two numbers of the source. The end is not a part of it.
pub(crate) type Span = [Num; 2];

pub(crate) fn span(all: impl Iterator<Item = Range<usize>> + Clone) -> Span {
    [Num(all.clone().map(|r| r.start).collect()), Num(all.map(|r| r.end).collect())]
}

/// Lists of the same length, one per version, as one list of numbers.
pub(crate) fn nums(versions: &[Vec<usize>]) -> Vec<Num> {
    (0..versions[0].len()).map(|k| Num(versions.iter().map(|v| v[k]).collect())).collect()
}

/// The same for the cells of a value.
pub(crate) fn spans(versions: &[Vec<Range<usize>>]) -> Vec<Span> {
    (0..versions[0].len()).map(|k| span(versions.iter().map(|v| v[k].clone()))).collect()
}

/// How a formula writes a class: n for `None`, and ⌈n/k⌉ for k.
type Variable = (usize, Option<usize>);
