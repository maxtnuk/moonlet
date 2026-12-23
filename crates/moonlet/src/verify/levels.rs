//! As much of the topology as verification needs. [`crate::System::levels`] makes it.

use crate::types::{BinaryName, Coord, Digit, Name};
use std::collections::BTreeMap;

/// The levels of a topology, as the verifier sees them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Levels {
    /// The binary that executes compute instructions.
    pub leaf: BinaryName,
    /// Outermost level first.
    pub levels: Vec<Level>,
    /// Elements that can reduce inside a switch.
    pub switches: Vec<Switch>,
}

/// One level.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Level {
    pub name: Name,
    /// How many there are in one group of the next outer level.
    pub count: usize,
    /// The link binary that does the communication of this level.
    pub link: BinaryName,
    /// The links that may execute a stage within this level.
    pub stages: Vec<BinaryName>,
    /// If the level is split into digits, the n of each `⟨n⟩`, most significant first. Empty if not split.
    pub parts: Vec<usize>,
}

/// A switch element that joins `level`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Switch {
    pub element: BinaryName,
    pub level: Name,
}

impl Levels {
    /// The level with this name.
    pub fn level(&self, name: &Name) -> Option<&Level> {
        self.levels.iter().find(|l| l.name == *name)
    }

    /// Count of a digit. `None` if the topology does not have it.
    pub fn count(&self, d: &Digit) -> Option<usize> {
        let l = self.level(&d.level)?;
        match d.part {
            None => Some(l.count),
            Some(n) => l.parts.contains(&n).then_some(n),
        }
    }

    /// How far apart the numbers of two devices are that differ by one in this digit, and its count. `None` as for [`Levels::count`].
    pub fn place(&self, d: &Digit) -> Option<(usize, usize)> {
        let at = self.levels.iter().position(|l| l.name == d.level)?;
        let (l, inside) = (&self.levels[at], self.levels[at + 1..].iter().map(|l| l.count).product::<usize>());
        let Some(n) = d.part else { return Some((inside, l.count)) };
        let k = l.parts.iter().position(|p| *p == n)?;
        Some((inside * l.parts[k + 1..].iter().product::<usize>(), n))
    }

    /// Product of the counts of the digits. `None` if one is unknown or the product overflows.
    pub(crate) fn product<'a>(&self, ds: impl IntoIterator<Item = &'a Digit>) -> Option<usize> {
        ds.into_iter().try_fold(1usize, |n, d| n.checked_mul(self.count(d)?))
    }

    /// Whether `a` is a level inside `b`. `false` if either does not exist.
    pub(crate) fn inside(&self, a: &Name, b: &Name) -> bool {
        let at = |n: &Name| self.levels.iter().position(|l| l.name == *n);
        matches!((at(a), at(b)), (Some(a), Some(b)) if a > b)
    }

    /// How many devices share one memory `of` this level.
    pub(super) fn share(&self, of: &Name) -> usize {
        // the outermost level is only the name of all devices together
        let inside = self.levels.iter().position(|l| l.name == *of).map_or(0, |at| at + 1);
        self.levels[inside..].iter().map(|l| l.count).product()
    }

    /// The memories `of` a level, one for each way in which the devices that share it can have values: for each of the `owners` how many
    /// of them hold such a value, and the number of the first memory where it is so.
    pub(super) fn sharing(&self, of: &Name, owners: &[&[Coord]]) -> Vec<(Vec<usize>, usize)> {
        let (n, share) = (self.levels.iter().map(|l| l.count).product::<usize>(), self.share(of));
        if owners.iter().all(|o| o.is_empty()) {
            return vec![(vec![share; owners.len()], 0)];
        }
        let mut all = BTreeMap::new();
        for k in 0..n / share {
            all.entry(self.having(share, k, owners)).or_insert(k);
        }
        all.into_iter().collect()
    }

    /// How many of the devices that share memory number `k` have the values of each of the `owners`.
    pub(super) fn having(&self, share: usize, k: usize, owners: &[&[Coord]]) -> Vec<usize> {
        let holds = |d: usize, o: &[Coord]| o.iter().all(|c| self.place(&c.digit).is_some_and(|(step, count)| d / step % count == c.index));
        owners.iter().map(|o| (k * share..(k + 1) * share).filter(|d| holds(*d, o)).count()).collect()
    }

    /// The coordinates of memory number `k` of a level.
    pub(super) fn coords(&self, of: &Name, k: usize) -> Vec<Coord> {
        let first = k * self.share(of);
        let inside = self.levels.iter().position(|l| l.name == *of).map_or(0, |at| at + 1);
        let digit = |l: &Level| {
            let digit = Digit::whole(&l.name);
            let (step, count) = self.place(&digit)?;
            Some(Coord { digit, index: first / step % count })
        };
        self.levels[..inside].iter().filter_map(digit).collect()
    }
}
