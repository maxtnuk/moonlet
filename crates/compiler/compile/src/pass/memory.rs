//! What the memories of the devices do not allow: instructions that are computed only in another memory than the default one, where the compiler
//! leaves all values, and values that do not fit.

use super::Context;
use crate::error::Mistake;
use moonlet::error::TopologyError;
use moonlet::verify::Rule;
use moonlet::System;
use moonlet_logical::{Pos, Problem};

impl Context {
    /// Why the compiler cannot use this instruction, if so.
    pub(crate) fn elsewhere(&self, op: &str) -> Option<String> {
        let (line, all) = (self.topology.compute_line(op)?, self.topology.default_memory()?);
        if line.memories.contains(&all.name) {
            return None;
        }
        Some(format!("{op} is not possible with values in {}, because the topology says: {line}", all.name))
    }
}

pub(crate) const HELP: &str = "a placement cannot bring values into another memory yet. Write copy lines into the plan, or leave out the compute line";

/// That the values do not fit into the memory of the devices (ME4) is a mistake in the placement, not in the compiler.
pub(crate) fn too_much(s: &System) -> Result<Option<Mistake>, TopologyError> {
    if s.topology.memories.is_empty() {
        return Ok(None);
    }
    let f = s.verify()?.violations.into_iter().find(|v| v.rule == Rule::ME4);
    Ok(f.map(|f| {
        let at = f.at.map_or(String::new(), |at| format!("{at}: "));
        Mistake::from(Problem::error(Pos::NONE, format!("{at}{}", f.detail))).help("divide it over more devices, or give the topology more memory")
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::Topology;

    #[test]
    fn only_a_line_without_the_default_memory() {
        let memories = "level core device\nlevel chip = core × 4  noc\nmemory dram of chip  dram size=1GiB\nmemory s of core  scratchpad size=1MiB  from dram\n";
        let t = Topology::parse("t", &format!("{memories}compute matmul in s\ncompute add in s, dram\n")).unwrap();
        let cx = Context::new("place f on G:\n".parse().unwrap(), t);
        assert_eq!(cx.elsewhere("matmul").unwrap(), "matmul is not possible with values in dram, because the topology says: compute matmul in s");
        assert_eq!((cx.elsewhere("add"), cx.elsewhere("mul")), (None, None));
    }
}
