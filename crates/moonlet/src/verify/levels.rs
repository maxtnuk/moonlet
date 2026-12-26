//! Only as much of the topology as verification needs. [`crate::System::levels`] makes it.

use crate::types::{BinaryName, Coord, Digit, Name, Part};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Levels {
    /// The binary that executes compute instructions.
    pub leaf: BinaryName,
    /// Outermost level first.
    pub levels: Vec<Level>,
    /// The switches that can do a `switch_reduce`.
    pub switches: Vec<Switch>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Level {
    pub name: Name,
    /// How many there are in one group of the next outer level.
    pub count: usize,
    /// Does the communication of this level.
    pub link: BinaryName,
    /// May execute a stage within this level.
    pub stages: Vec<BinaryName>,
    /// If the level is split into digits, the count of each, most significant first. Empty if not split.
    pub parts: Vec<usize>,
}

/// A switch element that joins `level`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Switch {
    pub element: BinaryName,
    pub level: Name,
}

impl Level {
    /// Those of its `split` line, most significant first. None if it is not split.
    pub fn digits(&self) -> impl Iterator<Item = Digit> + '_ {
        (0..self.parts.len()).map_while(Part::new).map(|p| Digit { level: self.name.clone(), part: Some(p) })
    }
}

impl Levels {
    pub fn level(&self, name: &Name) -> Option<&Level> {
        self.levels.iter().find(|l| l.name == *name)
    }

    /// Of all levels, the outermost first: the digits of one that is split, and the others as they are.
    pub fn digits(&self) -> Vec<Digit> {
        self.levels.iter().flat_map(|l| if l.parts.is_empty() { vec![Digit::whole(&l.name)] } else { l.digits().collect() }).collect()
    }

    /// `None` if the topology does not have the digit.
    pub fn count(&self, d: &Digit) -> Option<usize> {
        let l = self.level(&d.level)?;
        match d.part {
            None => Some(l.count),
            Some(p) => l.parts.get(p.place()).copied(),
        }
    }

    /// How far apart the numbers of two devices are that differ by one in this digit, and its count. `None` as for [`Levels::count`].
    pub fn place(&self, d: &Digit) -> Option<(usize, usize)> {
        let at = self.levels.iter().position(|l| l.name == d.level)?;
        let (l, inside) = (&self.levels[at], self.levels[at + 1..].iter().map(|l| l.count).product::<usize>());
        let Some(k) = d.part.map(Part::place) else { return Some((inside, l.count)) };
        Some((inside * l.parts.get(k + 1..)?.iter().product::<usize>(), l.parts[k]))
    }

    /// `None` if a count is unknown or the product overflows.
    pub(crate) fn product<'a>(&self, ds: impl IntoIterator<Item = &'a Digit>) -> Option<usize> {
        ds.into_iter().try_fold(1usize, |n, d| n.checked_mul(self.count(d)?))
    }

    /// `false` if either does not exist.
    pub(crate) fn inside(&self, a: &Name, b: &Name) -> bool {
        let at = |n: &Name| self.levels.iter().position(|l| l.name == *n);
        matches!((at(a), at(b)), (Some(a), Some(b)) if a > b)
    }

    /// The number of devices for one memory `of` this level.
    pub(super) fn share(&self, of: &Name) -> usize {
        // the outermost level is only the name of all devices together
        let inside = self.levels.iter().position(|l| l.name == *of).map_or(0, |at| at + 1);
        self.levels[inside..].iter().map(|l| l.count).product()
    }

    /// The memories `of` a level, one for each way in which the devices that share it can have values: for each of the `owners` how many
    /// of them hold such a value, and the number of the first memory where it is so.
    ///
    /// On 2 nodes of 4 chips, a memory of the node is shared by 4 chips. For a value that all have and one `@node:0 @chip:1`, it is
    /// `[4, 1]` in memory 0 and `[4, 0]` in memory 1.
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

    /// For each of the `owners`, how many of the `share` devices of memory number `k` have a value with these owners.
    pub(super) fn having(&self, share: usize, k: usize, owners: &[&[Coord]]) -> Vec<usize> {
        let holds = |d: usize, o: &[Coord]| o.iter().all(|c| self.place(&c.digit).is_some_and(|(step, count)| d / step % count == c.index));
        owners.iter().map(|o| (k * share..(k + 1) * share).filter(|d| holds(*d, o)).count()).collect()
    }

    /// Where memory number `k` of the level is, as in `node:0 chip:1`.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Topology, Type};
    use test_case::test_case;

    #[test_case("node", &["", " @node:0 @chip:1"] => vec![(vec![4, 0], 1), (vec![4, 1], 0)]; "one chip of one node")]
    #[test_case("node", &["", " @chip:1"] => vec![(vec![4, 1], 0)]; "one chip of every node")]
    #[test_case("node", &["", ""] => vec![(vec![4, 4], 0)]; "all chips")]
    #[test_case("chip", &[" @node:1"] => vec![(vec![0], 0), (vec![1], 4)]; "a memory for each chip")]
    #[test_case("pod", &[" @node:1"] => vec![(vec![4], 0)]; "one memory for all")]
    fn who_shares_a_memory(of: &str, owners: &[&str]) -> Vec<(Vec<usize>, usize)> {
        let levels = Topology::parse("t", "level chip device\nlevel node = chip × 4  nvswitch\nlevel pod = node × 2  ib").unwrap().levels().unwrap();
        let types: Vec<Type> = owners.iter().map(|o| format!("{{}} f32{o}").parse().unwrap()).collect();
        levels.sharing(&Name::new(of).unwrap(), &types.iter().map(|t| &t.owner[..]).collect::<Vec<_>>())
    }
}
