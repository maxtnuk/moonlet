//! The lines `memory` and `compute` of a topology (SPEC 1.2).

use super::{Bandwidth, Graph, Topology};
use crate::error::TopologyError;
use crate::memory::{FilledBy, MemoryKindRef};
use crate::types::Name;

/// `memory scratch of core  scratchpad size=512KiB align=64  from dram bw=32`: each `core` has one. If it is `of` a level, the
/// devices of a group share one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryLine {
    pub name: Name,
    /// The device, or a level.
    pub of: Name,
    pub kind: MemoryKindRef,
    pub kib: u64,
    /// Those of [`MemoryKind::keys`](crate::memory::MemoryKind::keys) that are written, in that order.
    pub keys: Vec<(Name, u64)>,
    /// `None` for the default memory, where every value is whose type does not name another one.
    pub from: Option<From>,
}

/// `from dram bw=32`: the memory that this one exchanges values with, and the bandwidth between them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct From {
    pub memory: Name,
    pub bw: Option<Bandwidth>,
}

/// `compute matmul, mul, add in scratch`: these instructions read and write only values in these memories.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputeLine {
    pub ops: Vec<Name>,
    pub memories: Vec<Name>,
}

impl MemoryLine {
    pub fn key(&self, key: &str) -> Option<u64> {
        self.keys.iter().find(|(k, _)| k.as_str() == key).map(|(_, n)| *n)
    }

    pub fn bytes(&self) -> u64 {
        self.kib.saturating_mul(1024)
    }
}

impl Topology {
    pub fn memory(&self, name: &Name) -> Option<&MemoryLine> {
        self.memories.iter().find(|m| m.name == *name)
    }

    /// The one without `from`, where every value is whose type does not name another one. `None` if there are no `memory` lines.
    pub fn default_memory(&self) -> Option<&MemoryLine> {
        self.memories.iter().find(|m| m.from.is_none())
    }

    /// The line that says where `op` is computed. Without one, it can be computed in any memory.
    pub fn compute_line(&self, op: &str) -> Option<&ComputeLine> {
        self.computes.iter().find(|c| c.ops.iter().any(|o| o.as_str() == op))
    }

    /// Whether the `memory` and `compute` lines fit each other and the levels.
    pub(super) fn memories_fit(&self, g: &Graph) -> Result<(), TopologyError> {
        let Some(first) = self.memories.first() else {
            return self.computes.first().map_or(Ok(()), |c| Err(TopologyError::line("there are no memory lines", c)));
        };
        if let Some(o) = self.overrides.first() {
            return Err(TopologyError::line("memory lines are not supported yet if a group of a level is different from the others", o));
        }
        if let Some((e, _)) = g.elements.iter().find(|(e, kind)| kind.as_str() == "device" && e.base.as_str() != self.device.as_str()) {
            return Err(TopologyError::line(format!("memory lines are not supported yet if there are other devices, such as `{e}`"), first));
        }
        // from the device outwards
        let around: Vec<&Name> = [&self.device].into_iter().chain(g.levels.iter().rev().map(|l| &l.name)).collect();
        for (i, m) in self.memories.iter().enumerate() {
            self.memory_fits(m, &self.memories[..i], &around)?;
        }
        self.all_lead_to_the_default()?;
        self.computes_fit()
    }

    /// `before` are the memory lines before that of `m`; `around` the device and the levels, from the device outwards.
    fn memory_fits(&self, m: &MemoryLine, before: &[MemoryLine], around: &[&Name]) -> Result<(), TopologyError> {
        let depth = |of: &Name| around.iter().position(|n| *n == of);
        if around.contains(&&m.name) {
            return Err(TopologyError::line("a memory cannot have the name of a level", m));
        }
        if before.iter().any(|o| o.name == m.name) {
            return Err(TopologyError::line("there are two memories with this name", m));
        }
        let Some(at) = depth(&m.of) else { return Err(TopologyError::NoLevel { level: m.of.clone(), line: m.to_string() }) };
        let filled = m.kind.filled_by() == FilledBy::Program;
        let Some(from) = &m.from else {
            if let Some(other) = before.iter().find(|o| o.from.is_none()) {
                return Err(TopologyError::line(format!("one memory has no `from`, the one where all other values are, and that is `{}` already", other.name), m));
            }
            if !filled {
                return Err(TopologyError::line("a memory that the hardware fills needs a `from`: no instruction could put a value into it", m));
            }
            return Ok(());
        };
        let up = self.source(m, &from.memory)?;
        if depth(&up.of).is_some_and(|up| up < at) {
            return Err(TopologyError::line(format!("`{}` is of `{}`, so a `{}` would have several of them", up.name, up.of, m.of), m));
        }
        if filled && up.kind.filled_by() == FilledBy::Hardware {
            return Err(TopologyError::line(format!("no instruction could put a value into it, because only the hardware fills `{}`", up.name), m));
        }
        Ok(())
    }

    fn all_lead_to_the_default(&self) -> Result<(), TopologyError> {
        // each has one from, so a memory from which no way leads to the default one is in a cycle
        for m in &self.memories {
            let mut at = m;
            for _ in &self.memories {
                let Some(from) = &at.from else { break };
                at = self.source(at, &from.memory)?;
            }
            if at.from.is_some() {
                return Err(TopologyError::line("`from` leads back to the same memory", m));
            }
        }
        Ok(())
    }

    fn source(&self, m: &MemoryLine, from: &Name) -> Result<&MemoryLine, TopologyError> {
        self.memory(from).ok_or_else(|| TopologyError::line(format!("there is no memory `{from}`"), m))
    }

    fn computes_fit(&self) -> Result<(), TopologyError> {
        let mut seen: Vec<&Name> = vec![];
        for c in &self.computes {
            for op in &c.ops {
                if seen.contains(&op) {
                    return Err(TopologyError::line(format!("`{op}` is there twice; one line can name several memories"), c));
                }
                seen.push(op);
            }
            for (i, name) in c.memories.iter().enumerate() {
                let Some(m) = self.memory(name) else { return Err(TopologyError::line(format!("there is no memory `{name}`"), c)) };
                if c.memories[..i].contains(name) {
                    return Err(TopologyError::line(format!("`{name}` is there twice"), c));
                }
                if m.kind.filled_by() == FilledBy::Hardware {
                    return Err(TopologyError::line(format!("no value can be in `{name}`, because the hardware fills it"), c));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    const LEVELS: &str = "level core device\nlevel chip = core × 4  noc bw=64\nlevel board = chip × 2  pcie bw=32\n";
    const DRAM: &str = "memory dram of chip  dram size=16GiB\n";

    fn read(lines: &str) -> Result<Topology, String> {
        Topology::parse("t", &format!("{LEVELS}{lines}")).map_err(|e| e.to_string())
    }

    #[test]
    fn written_by_hand_and_in_canonical_form() {
        let t = read("compute  matmul,mul in scratch   # the unit\nmemory scratch of core scratchpad size=2048KiB align=64 from dram bw=32\nmemory l2 of core cache size=1536KiB from dram\nmemory dram of chip dram size=16384MiB").unwrap();
        let text = "memory scratch of core  scratchpad size=2MiB align=64  from dram bw=32\nmemory l2 of core  cache size=1536KiB  from dram\n\
                    memory dram of chip  dram size=16GiB\ncompute matmul, mul in scratch\n";
        assert_eq!(t.to_string(), format!("{LEVELS}{text}"));
        assert_eq!(read(text).unwrap(), t);
        let scratch = &t.memories[0];
        assert_eq!((scratch.bytes(), scratch.key("align"), scratch.key("ways")), (2 << 20, Some(64), None));
        assert_eq!(t.default_memory().unwrap().name.as_str(), "dram");
    }

    #[test_case("memory m of core  sram size=1KiB\n", "unknown kind of memory `sram`; there are `cache`, `dram`, `scratchpad`"; "a kind that nobody added")]
    #[test_case("memory m of core  dram size=1KB\n", "expected `KiB`, `MiB` or `GiB`"; "another unit")]
    #[test_case("memory m of core  dram size=0KiB\n", "1 or more"; "no room")]
    #[test_case("memory m of core  dram size=17179869184GiB\n", "too large"; "more bytes than a number can hold")]
    #[test_case("memory m of core  dram size=1KiB ways=4\n", "these keys after its size, each once: `align`; found `ways`"; "a key of another kind")]
    #[test_case("memory m of core  dram size=1KiB align=2 align=4\n", "found `align`"; "a key twice")]
    #[test_case("memory m of core  dram size=1KiB align=0\n", "must be 1 or more"; "a key of 0")]
    #[test_case("memory m of core  dram size=1KiB\nmemory l of core  cache size=1KiB align=4  from m\n", "each once: none; found `align`"; "a kind without keys")]
    #[test_case(&format!("{DRAM}memory m of core  scratchpad size=1KiB  from dram bw=0\n"), "above 0"; "a bandwidth of 0")]
    #[test_case("memory m of rack  dram size=1KiB\n", "no level `rack`"; "a level that is not there")]
    #[test_case("memory chip of core  dram size=1KiB\n", "the name of a level"; "the name of a level")]
    #[test_case("memory core of chip  dram size=1KiB\n", "the name of a level"; "the name of the device")]
    #[test_case(&format!("{DRAM}{DRAM}"), "two memories with this name"; "a name twice")]
    #[test_case(&format!("{DRAM}memory m of core  dram size=1KiB\n"), "that is `dram` already"; "two default memories")]
    #[test_case("memory l of core  cache size=1KiB\n", "needs a `from`"; "a cache of nothing")]
    #[test_case(&format!("{DRAM}memory m of core  scratchpad size=1KiB  from ram\n"), "there is no memory `ram`"; "from nowhere")]
    #[test_case("memory d of core  dram size=1KiB\nmemory m of chip  scratchpad size=1KiB  from d\n", "a `chip` would have several"; "from a memory further in")]
    #[test_case(&format!("{DRAM}memory l of core  cache size=1KiB  from dram\nmemory m of core  scratchpad size=1KiB  from l\n"), "only the hardware fills `l`"; "from a cache")]
    #[test_case("memory a of core  dram size=1KiB  from b\nmemory b of core  dram size=1KiB  from a\n", "leads back"; "a cycle")]
    #[test_case(&format!("{DRAM}memory a of core  dram size=1KiB  from a\n"), "leads back"; "from itself")]
    #[test_case("compute matmul in m\n", "no memory lines"; "compute without memory")]
    #[test_case(&format!("{DRAM}compute matmul in m\n"), "there is no memory `m`"; "compute in a memory that is not there")]
    #[test_case(&format!("{DRAM}compute matmul in dram, dram\n"), "`dram` is there twice"; "a memory twice in a line")]
    #[test_case(&format!("{DRAM}compute matmul in dram\ncompute add, matmul in dram\n"), "`matmul` is there twice"; "an instruction in two lines")]
    #[test_case(&format!("{DRAM}memory l of core  cache size=1KiB  from dram\ncompute matmul in l\n"), "the hardware fills it"; "compute in a cache")]
    #[test_case(&format!("{DRAM}element cpu[0] device\n"), "other devices, such as `cpu[0]`"; "another kind of device")]
    #[test_case(&format!("{DRAM}level chip[1] = core × 2  noc bw=64\n"), "different from the others"; "a group that is different")]
    fn refused(lines: &str, why: &str) {
        let e = read(lines).unwrap_err();
        assert!(e.contains(why), "{e}");
    }

    #[test]
    fn a_memory_of_every_level() {
        let t = read("memory ram of board  dram size=1GiB\nmemory hbm of chip  dram size=1GiB  from ram\nmemory l2 of core  cache size=1MiB  from hbm\nmemory l1 of core  cache size=1MiB  from l2\n");
        assert_eq!(t.unwrap().memories.len(), 4);
    }

    #[test]
    fn named_programs_are_not_supported_yet() {
        let t = read(DRAM).unwrap();
        let on = crate::Group { kind: Name::new("core").unwrap(), index: vec![crate::Span::One(0); 2] };
        assert!(on.devices(&t).unwrap_err().to_string().contains("if the topology has memory lines: `memory dram of chip"));
    }
}
