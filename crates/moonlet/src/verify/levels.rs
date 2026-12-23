//! As much of the topology as verification needs. [`crate::System::levels`] makes it.

use crate::types::{BinaryName, Digit, Name};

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
}
