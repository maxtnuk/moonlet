//! Topology: the structure of the text (`.topo`) that describes elements and links.
//!
//! The text is kept line by line ([`Topology`]); [`Topology::graph`] expands it into elements and links.
//! Choosing communication stages from link bandwidth is not done here; that belongs to whatever generates the IR.

mod bandwidth;
mod graph;
mod memory;
pub mod route;
mod text;

pub use bandwidth::Bandwidth;
pub use graph::{ElementId, Graph, GraphEdge, GraphLevel};
pub use memory::{ComputeLine, From, MemoryLine};

use crate::error::TopologyError;
use crate::types::{BinaryName, Name};
use crate::verify::{Level, Levels};

/// Comments (`#`) are not kept. The order of the fields is the order of lines in canonical form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Topology {
    /// `level chip device`: the innermost element, the one that computes.
    pub device: Name,
    /// Innermost first.
    pub levels: Vec<LevelLine>,
    pub overrides: Vec<OverrideLine>,
    pub inserts: Vec<InsertLine>,
    pub elements: Vec<ElementLine>,
    pub edges: Vec<EdgeLine>,
    /// Empty if nothing is said about the memory of the devices.
    pub memories: Vec<MemoryLine>,
    pub computes: Vec<ComputeLine>,
}

/// Kind and bandwidth of a link: `nvswitch bw=900`. The kind is also the name of the binary of that link.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Link {
    pub kind: Name,
    pub bw: Option<Bandwidth>,
}

/// `level node = chip × 8  nvswitch bw=900`: one `name` groups `count` of `sub`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LevelLine {
    pub name: Name,
    pub sub: Name,
    pub count: usize,
    pub link: Link,
    /// How the members are joined.
    pub shape: Shape,
}

/// How the members of a group of a level are joined by the link of the level (SPEC 1.2).
///
/// Without a switch, member k is joined to member k+1. If the members are groups themselves, each device is joined to the
/// device at the same place in the other member, so a grid is a level for each of its directions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum Shape {
    /// All members to one switch element `sw.<level>[…]`. Written as nothing.
    #[default]
    Switch,
    /// `ring`: k to k+1, and the last to the first.
    Ring,
    /// `line`: k to k+1, without the last to the first.
    Line,
    /// `full`: every member to every other one.
    Full,
}

impl Shape {
    /// The word of the level line, `None` for a switch.
    pub fn word(self) -> Option<&'static str> {
        match self {
            Shape::Switch => None,
            Shape::Ring => Some("ring"),
            Shape::Line => Some("line"),
            Shape::Full => Some("full"),
        }
    }

    /// The pairs of members, out of `n`, that are joined directly. Empty for a switch.
    pub fn pairs(self, n: usize) -> Vec<(usize, usize)> {
        match self {
            Shape::Switch => vec![],
            Shape::Line => (1..n).map(|k| (k - 1, k)).collect(),
            // with two members, the way back is the same link
            Shape::Ring => (0..n).map(|k| (k, (k + 1) % n)).filter(|(a, b)| a < b || n > 2 && a > b).collect(),
            Shape::Full => (0..n).flat_map(|a| (a + 1..n).map(move |b| (a, b))).collect(),
        }
    }
}

/// `level node[1] = chip × 4  nvswitch bw=900`: only group number `index` is different.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverrideLine {
    pub name: Name,
    pub index: usize,
    pub sub: Name,
    pub count: usize,
    pub link: Link,
}

/// `insert slice = chip × 2 in node  switch bw=900`: puts a level between `within` and `sub`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InsertLine {
    pub name: Name,
    pub sub: Name,
    pub count: usize,
    pub within: Name,
    /// If `None`, inherits the link of `within` and adds no switch element.
    pub link: Option<Link>,
}

/// `element nic[n, 0..7] nic`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElementLine {
    pub base: BinaryName,
    pub index: Vec<ElementIndex>,
    pub kind: Name,
}

/// One index in the `[…]` of an `element` line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ElementIndex {
    /// `3`: a single number.
    One(usize),
    /// `0..7`: both ends included.
    Range(usize, usize),
    /// `n` (number of the group just above the device) or `c` (device number within it).
    Var(Name),
}

/// `edge chip[n, c] — nic[n, c]  pcie bw=64`. With `  replace cluster` at the end, removes all links of that level.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EdgeLine {
    pub a: Endpoint,
    pub b: Endpoint,
    pub link: Link,
    pub replace: Option<Name>,
}

/// One end of an `edge` line: `nic[n, c/2]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Endpoint {
    pub base: BinaryName,
    pub index: Vec<EndIndex>,
}

/// `c/2`: a number or variable, divided (rounding down) by each divisor in turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EndIndex {
    pub start: IndexStart,
    pub divide: Vec<usize>,
}

/// What an [`EndIndex`] starts from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexStart {
    /// A number.
    Num(usize),
    /// `n`, `c`, or another name that takes the range of the `element` at that position.
    Var(Name),
}

impl Topology {
    /// What the verifier needs.
    ///
    /// Stages within a level are derived from bandwidth, which is not known here. So `stages` gets every link kind of this
    /// topology: that a stage is in some link binary is checked, that it is the right link for the stage is not.
    /// `parts` comes from the placement, so it is empty.
    pub fn levels(&self) -> Result<Levels, TopologyError> {
        let g = self.graph()?;
        let kinds: Vec<BinaryName> = g.link_kinds().into_iter().map(|k| binary(&k)).collect();
        let levels = g.levels.iter().map(|l| Level {
            name: l.sub.clone(),
            count: l.count,
            link: binary(&l.link.kind),
            stages: kinds.clone(),
            parts: vec![],
        });
        Ok(Levels { leaf: binary(&self.device), levels: levels.collect(), switches: g.switches(&self.device) })
    }
}

fn binary(n: &Name) -> BinaryName {
    BinaryName::new(n.as_str()).expect("a name is also a binary name")
}
