//! [`busiest`]: what a device needs of its memories if it computes while it communicates.

use super::walk::{Queued, Walk};
use super::{highest, Held};
use crate::error::FilledError;
use crate::memory::FilledBy;
use crate::topology::MemoryLine;
use crate::types::{Digit, InstrRef, ValueName};

/// The first moment at which one device has most in a memory. Made by [`busiest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Busiest<'a> {
    pub memory: &'a MemoryLine,
    pub bytes: u64,
    /// The line that it does then, which can be one in a loop.
    pub at: InstrRef,
    /// What is there, the largest first.
    pub values: Vec<Held>,
}

/// The most that one device can have in each memory that the program fills, if it does its `lines` as `moonlet run --overlap` does: each begins as soon as those
/// before it have ended. It is counted as for a loop with `ahead` (SPEC 3.10): however long the communication takes, there is never more.
///
/// The rule ME4 is about lines that are done one after the other. So a program can keep it and still need more here.
///
/// `count` says how many numbers a digit has, and nothing for that of a loop. `returns` are the values that the device returns.
pub fn busiest<'a>(memories: &'a [MemoryLine], count: &dyn Fn(&Digit) -> Option<usize>, lines: &[Queued<'a>], returns: &[ValueName]) -> Result<Vec<Busiest<'a>>, FilledError> {
    let mut walk = Walk::new(memories, count, 0);
    let mut done = || walk.queues(lines, returns);
    done().map_err(|f| FilledError::Line { at: Box::new(f.at.expect("a line is named")), reason: f.detail })?;
    let (steps, spans) = walk.end(&[]);
    let one = vec![1; spans.owners.len()];
    let filled = memories.iter().enumerate().filter(|(_, m)| m.kind.filled_by() == FilledBy::Program);
    Ok(filled.filter_map(|(m, memory)| {
        let (i, bytes) = highest(&spans.during(m, &one));
        Some(Busiest { memory, bytes, at: steps.get(i)?.round.at(), values: spans.at(m, &one, i) })
    }).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Placed, SystemFile};
    use std::collections::HashMap;
    use test_case::test_case;

    const TOP: &str = "topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level rack = node × 1  ib bw=50
  memory hbm of chip  dram size=1MiB
  memory l1 of chip  scratchpad size=1KiB  from hbm

program
";

    /// The lines before every line, as the queues of `moonlet run --overlap` have them.
    fn before(lines: &[Placed]) -> Vec<Vec<usize>> {
        let (mut last, mut named) = (HashMap::new(), HashMap::new());
        lines.iter().enumerate().map(|(k, p)| {
            let mut all: Vec<usize> = p.lanes().into_iter().filter_map(|l| last.insert(l, k)).collect();
            all.extend(p.instr.after.iter().map(|a| named[&a.to_string()]));
            named.insert(p.at().to_string(), k);
            all
        }).collect()
    }

    fn most(program: &str) -> Vec<(u64, String)> {
        let file = SystemFile::parse("x", &format!("{TOP}{program}")).unwrap_or_else(|e| panic!("{e}"));
        let report = file.verify().unwrap();
        assert_eq!(report.violations, []);
        let (lines, levels) = (&file.sections[0].program.instrs, file.levels(0).unwrap());
        let before = before(lines);
        let queued: Vec<Queued> = lines.iter().zip(&before).map(|(line, before)| Queued { line, before, makes: true }).collect();
        let found = busiest(&file.topology.memories, &|d| levels.count(d), &queued, &file.sections[0].returns).unwrap();
        // the lines can also be done one after the other
        assert!(found.iter().zip(&report.peaks).all(|(b, p)| b.memory.name == p.memory && b.bytes >= p.bytes));
        found.into_iter().map(|b| (b.bytes, b.at.to_string())).collect()
    }

    /// x and q have 256 bytes, and y, z and w too, and p has 128. While the message is on its way, p and the place for q are there with whatever is computed.
    ///
    /// ```text
    /// chip      ld1 e1 e2 e3 e4 e5
    /// nvswitch         g1             e5 reads q
    /// ```
    #[test]
    fn a_message_on_its_way() {
        let program = "  chip:ld1: load x ← ext → x : {h:64} f32 ^
  chip:e1: silu x[h/chip] → p : {h:64/chip} f32  after(chip:ld1)
  nvswitch:g1: all_gather p group=chip axis=h order=[0 1] → q : {h:64} f32 ^  after(chip:e1)
  chip:e2: silu x[h] → y : {h:64} f32 ^  after(chip:ld1)
  chip:e3: silu y[h] → z : {h:64} f32 ^  after(chip:e2)
  chip:e4: silu z[h] → w : {h:64} f32 ^  after(chip:e3)
  chip:e5: mul q[h], w[h] → r : {h:64} f32 ^  after(chip:e4, nvswitch:g1)
  return r
";
        // one after the other: q, x and y, or q, w and r
        assert_eq!(most(program), [(256 * 3 + 128, "chip:e2".to_string()), (0, "chip:ld1".to_string())]);
    }

    /// A returned value is there until all lines are over, and that of a line that nobody waits for too.
    #[test_case("y, q" => 256 * 4 + 128; "both are returned")]
    #[test_case("q" => 256 * 3 + 128; "one is")]
    fn values_that_are_returned(returns: &str) -> u64 {
        let program = format!("  chip:ld1: load x ← ext → x : {{h:64}} f32 ^
  chip:e1: silu x[h/chip] → p : {{h:64/chip}} f32  after(chip:ld1)
  nvswitch:g1: all_gather p group=chip axis=h order=[0 1] → q : {{h:64}} f32 ^  after(chip:e1)
  chip:e2: silu x[h] → y : {{h:64}} f32 ^  after(chip:ld1)
  chip:e3: silu y[h] → z : {{h:64}} f32 ^  after(chip:e2)
  chip:e4: silu z[h] → w : {{h:64}} f32 ^  after(chip:e3)
  return {returns}
");
        most(&program)[0].0
    }
}
