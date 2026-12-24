//! Computes **facts** about every instruction of a Moonlet system IR ([`facts`]); a [`CostModel`] that you write turns them into time.
//!
//! Facts exclude everything that depends on the communication algorithm (ring, tree): how many bytes each link carries is up to the model.
//! Only single instructions are timed. [`schedule`] puts them one after the other, or lets computing and communicating overlap.
//! Nothing here has been compared with measured times, so every time is an estimate.

mod error;
mod facts;
mod lines;
pub mod json;
pub mod models;
mod schedule;
pub mod table;

pub use error::Error;
pub use facts::facts;
pub use schedule::{schedule, Exposed, Loaded, Schedule, Span, Times};
pub use moonlet::topology::{Bandwidth, Shape};
pub use moonlet::ReduceOrder;

/// Seconds.
pub type Seconds = f64;

/// Why a model has no time for an instruction. A model has an error type of its own, or only a text: `Err("no such link".into())`.
/// The tables count the instructions with the same text.
pub type NoTime = Box<dyn std::error::Error + Send + Sync>;

/// `Err(reason)` if the time cannot be determined: the bandwidth of a link is unknown, or the model does not cover the instruction. Returning 0 would silently shrink the totals.
pub trait CostModel {
    /// Time of one compute instruction.
    fn compute(&self, f: &ComputeFacts) -> Result<Seconds, NoTime>;
    /// Time of one communication instruction.
    fn comm(&self, f: &CommFacts) -> Result<Seconds, NoTime>;
}

/// The facts of one instruction.
#[derive(Debug, Clone, PartialEq)]
pub struct Fact {
    /// `chip:m1@3`: binary and instruction name. It is the same in every round of a loop over pieces.
    pub at: String,
    pub binary: String,
    pub work: Work,
    /// The rounds that it is done in, if it is in a loop over pieces: that of the outermost loop first. Every round has facts of its own.
    pub rounds: Vec<Round>,
    /// The instructions that have to be done before, by their numbers among all facts.
    pub after: Vec<usize>,
    /// The numbers of the devices that do it. Those that communicate with each other stand together: the first
    /// [`CommFacts::group_size`] are the first group, and so on.
    pub devices: Vec<usize>,
}

/// One round of a loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Round {
    /// The line of the loop: `chip:lp1`.
    pub of: String,
    pub number: usize,
    /// The number of the line in the body of the loop.
    pub line: usize,
}

impl Fact {
    /// `chip:m1`, or `chip:m1 in round 3`. Of loops inside of each other, the outermost comes first: `chip:m1 in round 3, 0`.
    pub fn name(&self) -> String {
        if self.rounds.is_empty() { self.at.clone() } else { format!("{} in round {}", self.at, self.numbers()) }
    }

    /// The numbers of its rounds: `3, 0`.
    pub(crate) fn numbers(&self) -> String {
        moonlet_utils::text::join(self.rounds.iter().map(|r| r.number), ", ")
    }

    /// How many devices begin it together.
    pub(crate) fn together(&self) -> usize {
        if let Work::Comm(c) = &self.work { c.group_size } else { 1 }
    }
}

/// What an instruction does.
#[derive(Debug, Clone, PartialEq)]
pub enum Work {
    Compute(ComputeFacts),
    Comm(CommFacts),
}

/// All sizes are for one device and include padding.
#[derive(Debug, Clone, PartialEq)]
pub struct ComputeFacts {
    /// Instruction name: `matmul`, `load`, `rotate_half`, …
    pub kind: &'static str,
    /// Bytes read from values on the device. 0 for `load`, which reads from outside.
    pub bytes_read: u64,
    pub bytes_written: u64,
    /// `None` for `div`, `sqrt`, `rmsnorm`, `rmsnorm_apply`, `softmax`, `silu`, `exp`, `log`, `cos` and `sin`: they mix in divisions, roots, exponentials and logarithms, so a count of multiplications does not describe them.
    /// Also `None` if the definition of an instruction does not say it ([`moonlet::ops::Muls`]).
    pub muls: Option<u64>,
}

/// Facts of a communication instruction.
#[derive(Debug, Clone, PartialEq)]
pub struct CommFacts {
    /// Instruction name: `all_reduce`, `send`, …
    pub kind: &'static str,
    /// Bytes of the value one device puts in (with padding). For `scatter` and `broadcast` the root device, for `send` the sending one.
    pub bytes_in: u64,
    /// Bytes of the value one device ends up with.
    pub bytes_out: u64,
    /// Number of devices in one group.
    pub group_size: usize,
    /// Number of groups that do this at the same time.
    pub groups: usize,
    /// The links crossed, collected by equal kind, bandwidth and sharing.
    pub links: Vec<LinkUse>,
    /// How the devices of a group are joined, if a group is all devices of one level: by its switch, or as its level line says
    /// (`ring`, `line`, `full`). `None` for a stage, a part of a level, and `send`.
    pub shape: Option<Shape>,
    /// The `order=` of a sum. `None` for an instruction that has none.
    pub order: Option<ReduceOrder>,
}

/// One direction of a link.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct LinkUse {
    pub kind: String,
    /// GB/s in one direction (10⁹ bytes). `None` if the topology does not say.
    pub bw: Option<Bandwidth>,
    /// Number of groups that share this direction of this link.
    pub sharing: usize,
    /// How many such links there are, counting each direction separately.
    pub count: usize,
}

/// Compiles the example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
