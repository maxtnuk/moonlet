//! Computes **facts** about every instruction of a Moonlet system IR ([`facts`]); a [`CostModel`] that you write turns them into time.
//!
//! Facts exclude everything that depends on the communication algorithm (ring, tree): how many bytes each link carries is up to the model.
//! Every time is an estimate; `docs/benchmarks.md` says how far off some were.

mod error;
mod facts;
mod lines;
mod other;
mod programs;
pub mod json;
pub mod models;
mod schedule;
pub mod table;

pub use error::Error;
pub use facts::facts;
pub use other::OtherLinks;
pub use programs::{programs, Program, Programs};
pub use schedule::{schedule, Exposed, Loaded, Schedule, Span, Times};
pub use moonlet::topology::{Bandwidth, Shape};
pub use moonlet::ReduceOrder;

use std::collections::BTreeMap;

pub type Seconds = f64;

/// Any error, or only a text: `Err("no such link".into())`. The tables count the instructions with the same text.
pub type NoTime = Box<dyn std::error::Error + Send + Sync>;

/// `Err` if the time cannot be determined, as over a link of unknown bandwidth: a 0 would silently shrink the totals.
pub trait CostModel {
    fn compute_time(&self, f: &ComputeFacts) -> Result<Seconds, NoTime>;
    fn communication_time(&self, f: &CommFacts) -> Result<Seconds, NoTime>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct Fact {
    /// `chip:m1@3`, the same in every round of a loop over pieces.
    pub at: String,
    pub binary: String,
    pub work: Work,
    /// The rounds that it is in, of the loops over pieces around it, the outermost loop first. Every round has facts of its own.
    pub rounds: Vec<Round>,
    /// The facts that it waits for, by their numbers in the list of all facts.
    pub after: Vec<usize>,
    /// Devices that communicate with each other stand together: the first [`CommFacts::group_size`] are the first group, and so on.
    pub devices: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Round {
    /// The line of the loop: `chip:lp1`.
    pub of: String,
    pub number: usize,
    /// The place of the line in the body of the loop.
    pub line: usize,
}

impl Fact {
    /// `chip:m1`, or in loops `chip:m1 in round 3, 0`, the outermost first.
    pub fn name(&self) -> String {
        if self.rounds.is_empty() { self.at.clone() } else { format!("{} in round {}", self.at, self.numbers()) }
    }

    /// `3, 0`
    pub(crate) fn numbers(&self) -> String {
        moonlet_utils::text::join(self.rounds.iter().map(|r| r.number), ", ")
    }

    /// How many devices begin it together.
    pub(crate) fn together(&self) -> usize {
        if let Work::Comm(c) = &self.work { c.group_size } else { 1 }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Work {
    Compute(ComputeFacts),
    Comm(CommFacts),
}

/// All sizes are for one device and include padding.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ComputeFacts {
    /// `matmul`, `load`, `rotate_half`, …
    pub kind: &'static str,
    /// 0 for `load`, which reads from outside.
    pub bytes_read: u64,
    pub bytes_written: u64,
    /// `None` if the definition does not say it ([`moonlet::ops::Muls`]), as of `div`, `softmax` and `exp`: a count of multiplications does not describe
    /// divisions, roots and exponentials.
    pub muls: Option<u64>,
    /// Cells along the axis of `over=`, if the cells of a line along it are apart in memory: 512 for `softmax x[t, h] over=t` with 512 tokens.
    /// 0 if it is the last axis, or if there is no `over=`.
    pub steps: u64,
    /// The part of `bytes_read` in values that a `matmul` made with an axis of both inputs behind another one, as `head` in `y[tok, head, t]`. Programs
    /// multiply with such axes in front, as the batches, so in memory the cells can have another order than `y` says.
    pub bytes_permuted: u64,
    /// Of the bytes read and written, those in other memories than the default one, by the name of the memory.
    pub elsewhere: BTreeMap<String, u64>,
    /// If it brings a value from one memory into another, as `copy` does.
    pub across: Option<Across>,
}

/// `memory sram of chip  scratchpad size=1MiB  from hbm bw=100`: what goes one way or the other between `sram` and `hbm`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Across {
    /// The memory whose line has the `from`: `sram`.
    pub memory: String,
    pub from: String,
    /// GB/s (10⁹ bytes). `None` if the topology does not say.
    pub bw: Option<Bandwidth>,
    /// Those of one device. That other devices can use the same memory at the same time is not known here.
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CommFacts {
    /// `all_reduce`, `send`, …
    pub kind: &'static str,
    /// What one device puts in, with padding. For `scatter` and `broadcast` that is the root, for `send` the sender.
    pub bytes_in: u64,
    /// What one device ends up with, with padding.
    pub bytes_out: u64,
    pub group_size: usize,
    pub groups: usize,
    /// Links of equal kind, bandwidth and sharing are one entry.
    pub links: Vec<LinkUse>,
    /// How the devices of a group are joined, if a group is all devices of one level: by its switch, or as its level line says
    /// (`ring`, `line`, `full`). `None` for a stage, a part of a level, `send`, and a line over other links than those of the level.
    pub shape: Option<Shape>,
    /// `None` for an instruction that adds nothing.
    pub order: Option<ReduceOrder>,
}

/// Links that are alike, each direction on its own.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct LinkUse {
    pub kind: String,
    /// GB/s in one direction (10⁹ bytes). `None` if the topology does not say.
    pub bw: Option<Bandwidth>,
    /// Groups that share one direction of such a link.
    pub sharing: usize,
    /// A link that is used in both directions counts twice.
    pub count: usize,
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
