//! A pass for `moonlet-compile` that is not a part of it: [`DropUnread`] removes instructions whose results nobody reads.
//!
//! ```
//! let mut passes = moonlet_compile::Pipeline::standard();
//! passes.insert_after("lower", drop_unread::DropUnread).unwrap();
//! ```

use moonlet::{System, ValueName};
use moonlet_compile::{Context, Mistake, Pass, Problem};
use std::collections::HashSet;

/// Removes instructions whose results nobody reads, and then those that only they read.
pub struct DropUnread;

impl Pass for DropUnread {
    type From = System;
    type To = System;

    fn name(&self) -> &str {
        "drop-unread"
    }

    fn run(&self, _: &Context, mut system: System) -> Result<(System, Vec<Problem>), Vec<Mistake>> {
        loop {
            let instrs = &system.program.instrs;
            let read = instrs.iter().flat_map(|p| p.instr.reads());
            let read: HashSet<ValueName> = read.chain([&system.returns]).cloned().collect();
            let before = instrs.len();
            system.program.instrs.retain(|p| p.instr.outs().any(|v| read.contains(&v.name)));
            if system.program.instrs.len() == before {
                return Ok((system, vec![]));
            }
        }
    }
}
