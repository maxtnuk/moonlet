//! What [`System`](crate::System) and [`SystemFile`](crate::SystemFile) have in common.

use super::lines::Lines;
use crate::ops::OpDef;
use crate::sections::Head;
use crate::system::Program;
use crate::topology::Topology;
use crate::types::{Name, ValueName};
use std::fmt;
use std::sync::Arc;

/// One program of a file, which a `System` or a `SystemFile` holds.
#[derive(Clone, Copy)]
pub(crate) struct Part<'a> {
    pub(crate) head: Option<&'a Head>,
    pub(crate) program: &'a Program,
    /// Empty if it returns nothing.
    pub(crate) returns: &'a [ValueName],
}

impl<'a> Part<'a> {
    pub(crate) fn name(&self) -> Option<&'a Name> {
        self.head.map(|h| &h.name)
    }
}

pub(crate) struct Parts<'a> {
    pub(crate) topology: &'a Topology,
    pub(crate) ops: &'a [Arc<OpDef>],
    pub(crate) parts: Vec<Part<'a>>,
}

impl Parts<'_> {
    /// The canonical order of the instructions of all programs together, as (program, instruction).
    pub(crate) fn order(&self) -> Vec<(usize, usize)> {
        let parts = &self.parts;
        let all = Lines {
            items: parts.iter().enumerate().flat_map(|(k, p)| p.program.instrs.iter().map(move |i| (k, i))).collect(),
            // an unnamed program is on the devices of the topology
            leaves: parts.iter().map(|p| p.head.map_or(&self.topology.device, |h| &h.on.kind).as_str()).collect(),
            names: parts.iter().map(|p| p.name()).collect(),
        };
        let starts: Vec<usize> = parts.iter().scan(0, |at, p| Some(std::mem::replace(at, *at + p.program.instrs.len()))).collect();
        all.order().into_iter().map(|i| (all.items[i].0, i - starts[all.items[i].0])).collect()
    }

    /// The number of the first line `program`. Before it are the line `topology`, its lines and a blank line, and then the `op` lines and a
    /// blank line, if there are any.
    pub(crate) fn first_program(&self) -> usize {
        let ops = self.ops.len();
        self.topology.to_string().lines().count() + 3 + if ops > 0 { ops + 1 } else { 0 }
    }
}

impl fmt::Display for Parts<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        writeln!(f, "topology")?;
        for l in self.topology.to_string().lines() {
            writeln!(f, "  {l}")?;
        }
        if !self.ops.is_empty() {
            writeln!(f)?;
        }
        self.ops.iter().try_for_each(|d| writeln!(f, "op {d}"))?;
        let order = self.order();
        for (k, p) in self.parts.iter().enumerate() {
            f.write_str("\nprogram")?;
            p.head.iter().try_for_each(|h| write!(f, " {h}"))?;
            f.write_str("\n")?;
            for s in &p.program.splits {
                writeln!(f, "  {s}")?;
            }
            for (_, i) in order.iter().filter(|o| o.0 == k) {
                f.write_str("  ")?;
                p.program.instrs[*i].write(f, 1)?;
                f.write_str("\n")?;
            }
            if !p.returns.is_empty() {
                f.write_str("  return ")?;
                crate::print::list(f, p.returns, ", ")?;
                f.write_str("\n")?;
            }
        }
        Ok(())
    }
}
