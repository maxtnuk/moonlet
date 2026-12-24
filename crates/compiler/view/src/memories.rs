//! What is in the memories of the devices during every line. It is only passed on: [`moonlet::verify::Filled`] counts it, as for `moonlet check --memory`.
//!
//! ```text
//! core:cp1: copy x[t/i] → x.s : {t:8/i} f32 in scratch      step  3     4     5     6     7     8
//! core:e1: silu x.s[t/i] → y.s : {t:8/i} f32 in scratch     line  cp1₀  e1₀   cp2₀  cp1₁  e1₁   cp2₁
//! core:cp2: copy y.s[t/i] → y.i : {t:8/i} f32               x.s₀  from 3 to 4, and x.s₁ from 6 to 7
//! ```

use super::rounds::Rounds;
use moonlet::error::FilledError;
use moonlet::verify::Use;
use moonlet::SystemFile;
use serde::Serialize;
use std::collections::HashMap;

#[derive(Debug, PartialEq, Serialize)]
pub struct Memories {
    /// Those that the program fills, in the order of the topology.
    pub all: Vec<Memory>,
    /// For every line that is no loop, the step in which it is done.
    pub steps: Vec<usize>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Memory {
    pub name: String,
    pub size: u64,
    /// How many devices have one together.
    pub devices: usize,
    /// The memory that it exchanges values with, and between them the GB/s as they are written in the topology. `None` for the default memory.
    pub from: Option<(String, Option<String>)>,
    /// One for each of the memories with this name.
    pub each: Vec<Filling>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Filling {
    /// During every step.
    pub bytes: Vec<u64>,
    pub stays: Vec<Stay>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Stay {
    pub value: usize,
    /// It is only the part that a line reads, which counts besides the value.
    pub cut: bool,
    /// The first step and the last one.
    pub steps: (usize, usize),
    /// On all devices that share the memory.
    pub bytes: u64,
}

impl Memories {
    /// `None` if all values are in the default memory. `file` has one program without loops over layers, and `all` are its rounds.
    pub fn new(file: &SystemFile, all: &Rounds) -> Result<Option<Memories>, FilledError> {
        if all.values.iter().all(|v| v.value.ty.memory.is_none()) {
            return Ok(None);
        }
        let (filled, devices) = (file.filled(0)?, file.levels(0)?.levels.iter().map(|l| l.count).product::<usize>());
        let lines: HashMap<_, _> = filled.lines().iter().map(|l| (&l.id, l)).collect();
        let steps: Vec<usize> = all.lines.iter().filter(|l| l.rounds.is_none()).map(|l| {
            let rounds: Vec<usize> = l.around.iter().map(|(_, n)| *n).collect();
            lines[&l.placed.at()].step(&rounds)
        }).collect();
        let done: HashMap<usize, usize> = steps.iter().enumerate().map(|(line, step)| (*step, line)).collect();
        let filling = |used: Use, stays: Vec<moonlet::verify::Stay>| Filling {
            bytes: used.bytes,
            // the same name is another value in every round, so the line that makes it says which one it is
            stays: stays.iter().filter_map(|s| Some(Stay { value: all.find(&all.lines[done[&s.by]].around, &s.held.value)?, cut: s.held.cut, steps: s.steps, bytes: s.held.bytes() })).collect(),
        };
        let mut memories: Vec<Memory> = vec![];
        for device in 0..devices {
            for (k, (used, stays)) in filled.of(device).into_iter().zip(filled.stays(device)).enumerate() {
                let Some(line) = used.memory else { continue };
                if k == memories.len() {
                    let from = line.from.as_ref().map(|f| (f.memory.to_string(), f.bw.as_ref().map(|b| b.to_string())));
                    memories.push(Memory { name: line.name.to_string(), size: line.bytes(), devices: used.devices, from, each: vec![] });
                }
                if device % used.devices == 0 {
                    memories[k].each.push(filling(used, stays));
                }
            }
        }
        Ok(Some(Memories { all: memories, steps }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::System;

    const TOP: &str = "topology
  level core device
  level chip = core × 2  noc bw=64
  memory dram of chip  dram size=1MiB
  memory scratch of core  scratchpad size=1KiB  from dram bw=32

program
";

    fn memories(program: &str) -> (Option<Memories>, Vec<String>) {
        let system = System::parse("x", &format!("{TOP}{program}")).unwrap_or_else(|e| panic!("{e}"));
        let facts = moonlet_cost::facts_in_memories(&system).unwrap_or_else(|e| panic!("{e}"));
        let file = SystemFile::from(system.clone());
        let all = Rounds::new(&system.program.instrs, &facts);
        let names = all.values.iter().map(|v| v.value.name.to_string() + &v.around.iter().map(|(_, n)| ["₀", "₁", "₂"][*n]).collect::<String>()).collect();
        (Memories::new(&file, &all).unwrap(), names)
    }

    #[test]
    fn only_the_default_memory() {
        assert_eq!(memories("  core:ld1: load x ← ext → x : {t:8} f32 ^\n  return x\n").0, None);
    }

    #[test]
    fn each_round_has_values_of_its_own() {
        let (all, names) = memories("  core:ld1: load x ← ext → x : {t:6, h:16} f32 ^
  core:lp1: loop i:3 → y : {t:6, h:16} f32 ^  after(core:ld1)
    core:cp1: copy x[t/i, h] → x.s : {t:6/i, h:16} f32 ^core in scratch
    core:cp2: copy x.s[t/i, h] → x.i : {t:6/i, h:16} f32 ^core  after(core:cp1)
    yield x.i
  return y
");
        let all = all.unwrap();
        let [dram, scratch] = &all.all[..] else { panic!("{all:?}") };
        assert_eq!((dram.devices, dram.each.len(), scratch.devices, scratch.each.len()), (2, 1, 1, 2));
        assert_eq!(scratch.from, Some(("dram".to_string(), Some("32".to_string()))));
        let there = |f: &Filling| f.stays.iter().map(|s| (names[s.value].clone() + if s.cut { " cut" } else { "" }, s.steps)).collect::<Vec<_>>();
        assert_eq!(there(&scratch.each[1]), [("x.s₀", (1, 2)), ("x.s₁", (3, 4)), ("x.s₂", (5, 6))].map(|(n, s)| (n.to_string(), s)));
        assert!(there(&dram.each[0]).contains(&("x cut".to_string(), (3, 3))));
    }

    /// A message of round 1 can be there while round 0 is computed, before the step in which it is made here.
    #[test]
    fn a_value_that_comes_early_is_that_of_its_own_round() {
        let (all, names) = memories("  core:ld1: load x ← ext → x : {t:6, h:16/core} f32
  core:lp1: loop i:3 ahead=2 → y : {t:6, h:16} f32 ^  after(core:ld1)
    core:cp1: copy x[t/i, h/core] → x.s : {t:6/i, h:16/core} f32 in scratch
    core:cp2: copy x.s[t/i, h/core] → p : {t:6/i, h:16/core} f32  after(core:cp1)
    noc:g1: all_gather p group=core axis=h order=[0 1] → q : {t:6/i, h:16} f32 ^core  after(core:cp2)
    noc:b1: broadcast q group=core root=0 → r : {t:6/i, h:16} f32 ^core  after(noc:g1)
    core:e1: silu r[t/i, h] → s : {t:6/i, h:16} f32 ^core  after(noc:b1)
    yield s
  return y
");
        let all = all.unwrap();
        let first = |name: &str| all.all[0].each[0].stays.iter().filter(|s| names[s.value] == name).map(|s| s.steps.0).min().unwrap();
        let lines = ["r₀", "r₁", "r₂"].map(first);
        assert!(lines.is_sorted() && lines[0] < lines[1], "{lines:?}");
    }
}
