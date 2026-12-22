//! A pass for `moonlet-compile` that is not a part of it: [`DropUnread`] removes instructions whose results nobody reads.
//!
//! ```
//! let mut passes = moonlet_compile::Pipeline::standard();
//! passes.insert_after("lower", drop_unread::DropUnread).unwrap();
//! ```

use moonlet::{Placed, System, ValueName};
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
            // the operand of load is the input itself, which has the same name as the result
            let others = |p: &Placed| !p.instr.op.operands().iter().any(|x| x.value == p.instr.out.name);
            let read = instrs.iter().filter(|p| others(p)).flat_map(|p| p.instr.op.operands()).map(|x| &x.value);
            let read: HashSet<ValueName> = read.chain([&system.returns]).cloned().collect();
            let before = instrs.len();
            system.program.instrs.retain(|p| p.instr.outs().any(|v| read.contains(&v.name)));
            if system.program.instrs.len() == before {
                return Ok((system, vec![]));
            }
        }
    }
}
