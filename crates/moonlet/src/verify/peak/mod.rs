//! Whether the values that exist at one moment fit into every memory (ME4). SPEC-PROVISIONAL 5 says what is counted.
//!
//! [`Filled`] is the same count for whoever wants to see every line, and not only the fullest one. [`busiest`] counts what a device needs if its lines
//! overlap, which ME4 does not ask.
//!
//! The files here show what they do with this program. On a device, y has 256 bytes and the others 128:
//!
//! ```text
//! # program
//! chip:ld1: load x ← ext → x : {h:64/chip} f32
//! nvswitch:g1: all_gather x group=chip axis=h order=[0 1] → y : {h:64} f32 ^  after(chip:ld1)
//! chip:e1: silu x[h/chip] → u : {h:64/chip} f32  after(chip:ld1)
//! chip:e2: silu u[h/chip] → w : {h:64/chip} f32  after(chip:e1)
//! return w, y
//! ```

mod beside;
mod busy;
mod filled;
mod moments;
#[cfg(test)]
mod tables;
mod walk;

pub use busy::{busiest, Busiest};
pub use filled::{Filled, FilledLine, FilledLoop, Stay, Use};

use crate::text::code::code;
use super::{Levels, Rule, SystemFinding};
use crate::memory::FilledBy;
use crate::program::lines::Lines;
use crate::program::parts::Part;
use crate::topology::{MemoryLine, Topology};
use crate::types::{Coord, Digit, InstrRef, Name, ValueName};
use crate::unroll::{Flat, Origin};
use std::fmt;
pub use walk::Queued;
use walk::{Spans, Step, Walk};

/// The first moment at which most of a memory is used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Peak {
    pub memory: Name,
    /// The bytes that the memory has.
    pub size: u64,
    /// The bytes that are used at that moment. `u64::MAX` if they are too many to count.
    pub bytes: u64,
    /// The line of the text during which it is used.
    pub line: usize,
    pub at: InstrRef,
    /// The same with the number of the round in its name, if it is in a loop: `core:e1@0` for `core:e1@l`.
    pub round: InstrRef,
    /// Which of the memories with this name it is, if they do not all need the same.
    pub of: Vec<Coord>,
    /// What is there, the largest first.
    pub values: Vec<Held>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Held {
    pub value: ValueName,
    /// `true` if this is not the value itself, but a copy of the part of it that the line reads.
    pub cut: bool,
    /// The bytes on one device.
    pub each: u64,
    /// How many of the devices that share the memory have one.
    pub devices: usize,
}

impl Held {
    fn sorted(all: impl Iterator<Item = Held>) -> Vec<Held> {
        let mut all: Vec<Held> = all.collect();
        all.sort_by_key(|h| std::cmp::Reverse(h.bytes()));
        all
    }

    /// The bytes on all devices that share the memory.
    pub fn bytes(&self) -> u64 {
        self.each.saturating_mul(self.devices as u64)
    }
}

impl fmt::Display for Held {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}`{}` ", if self.cut { "the part read of " } else { "" }, self.value)?;
        if self.devices > 1 {
            write!(f, "{} × ", self.devices)?;
        }
        f.write_str(&bytes(self.each))
    }
}

/// So many bytes, as messages name them: exact, and in KiB where that needs no fraction.
pub fn bytes(n: u64) -> String {
    if n > 0 && n.is_multiple_of(1024) { format!("{} KiB", n / 1024) } else { format!("{n} bytes") }
}

impl Peak {
    /// ME4.
    pub(super) fn too_much(&self) -> Option<SystemFinding> {
        if self.bytes <= self.size {
            return None;
        }
        let of: String = self.of.iter().map(|c| format!(" {c}")).collect();
        let (line, there) = (self.during(), self.named());
        Some(self.finding(format!("`{}{of}` holds {}, but {line} needs {} there: {there}; only values are counted", self.memory, bytes(self.size), bytes(self.bytes))))
    }

    /// The same for what one of the `sharing` devices has, if `size` is its part of the memory and `of` says which device it is.
    fn more_than_its_part(&self, device: usize, sharing: usize) -> Option<SystemFinding> {
        if self.bytes <= self.size {
            return None;
        }
        let of: Vec<String> = self.of.iter().map(Coord::to_string).collect();
        let (line, there) = (self.during(), self.named());
        let part = format!("each of the {sharing} devices that share it has a part of {}", bytes(self.size));
        Some(self.finding(format!("{line} needs {} of `{}` on device {device} (`{}`), but {part}: {there}; all values together fit", bytes(self.bytes), self.memory, of.join(" "))))
    }

    fn finding(&self, detail: String) -> SystemFinding {
        SystemFinding { rule: Rule::ME4, line: self.line, at: Some(self.at.clone()), detail, help: None }
    }

    /// The line as a message names it: with the round if there is one.
    fn during(&self) -> String {
        if self.round == self.at { "this line".to_string() } else { code(&self.round) }
    }

    /// The largest values, and how much the others are.
    fn named(&self) -> String {
        /// How many values a message names.
        const NAMED: usize = 4;
        let named: Vec<String> = self.values.iter().take(NAMED).map(Held::to_string).collect();
        let more = self.values.len().checked_sub(NAMED + 1).map_or(String::new(), |n| {
            let rest = self.values[NAMED..].iter().fold(0u64, |a, v| a.saturating_add(v.bytes()));
            format!(", and {} more with {}", n + 1, bytes(rest))
        });
        named.join(", ") + &more
    }
}

fn at_most_u64(n: u128) -> u64 {
    n.min(u64::MAX as u128) as u64
}

/// The first line during which most is there, and how many bytes.
fn highest(during: &[u128]) -> (usize, u64) {
    let (i, most) = during.iter().enumerate().fold((0, 0), |most, (i, now)| if *now > most.1 { (i, *now) } else { most });
    (i, at_most_u64(most))
}

impl Part<'_> {
    /// The peak of every memory that the program fills, and for every memory with room for all its values the device that has most of it, if
    /// that is more than an equal part. The program has no other violations, and its first line is `first`.
    pub(in crate::verify) fn peaks(&self, t: &Topology, levels: &Levels, first: usize) -> Result<(Vec<Peak>, Vec<SystemFinding>), Box<SystemFinding>> {
        let leaf = levels.leaf.as_str();
        let flat = self.written_out(leaf);
        let start = first + self.program.splits.len();
        let count = |d: &Digit| levels.count(d);
        let mut w = Walk::new(&t.memories, &count, start);
        flat.lines.iter().try_for_each(|(at, p)| w.line(Step { line: at.line, text: at.of, round: p }))?;
        let (steps, spans) = w.end(&flat.returns);
        let walked = Walked { levels, start, steps, spans };

        let (mut all, mut uneven) = (vec![], vec![]);
        if walked.steps.is_empty() {
            return Ok((all, uneven));
        }
        for (m, memory) in t.memories.iter().enumerate().filter(|(_, m)| m.kind.filled_by() == FilledBy::Program) {
            let Some((peak, _)) = walked.fullest(m, memory, &memory.of, memory.bytes()) else { continue };
            let share = levels.share(&memory.of);
            if peak.bytes <= peak.size && let Some((one, device)) = walked.fullest(m, memory, &t.device, memory.bytes() / share as u64) {
                uneven.extend(one.more_than_its_part(device, share));
            }
            all.push(peak);
        }
        Ok((all, uneven))
    }

    /// Loops over layers that cannot be written out stay as they are.
    fn written_out(&self, leaf: &str) -> Flat<'_> {
        self.program.flat(leaf, self.returns).unwrap_or_else(|_| {
            let all = &self.program.instrs;
            let mut line = 0;
            let lines = Lines::in_block(leaf, all).into_iter().map(|k| {
                let at = Origin { line, of: &all[k] };
                line += all[k].instr.height();
                (at, all[k].clone())
            });
            Flat { lines: lines.collect(), returns: self.returns.to_vec() }
        })
    }
}

/// All lines of a program, and what is there during them.
struct Walked<'a> {
    levels: &'a Levels,
    /// The line of the first instruction.
    start: usize,
    steps: Vec<Step<'a>>,
    spans: Spans<'a>,
}

impl Walked<'_> {
    /// The peak among the groups of devices that share a memory `of` a level, or among single devices, and which of them has it. `m` is the place of the memory
    /// among the lines of the topology.
    fn fullest(&self, m: usize, memory: &MemoryLine, of: &Name, size: u64) -> Option<(Peak, usize)> {
        let sharing = self.levels.sharing(of, &self.spans.owners);
        let alike = sharing.len() == 1;
        // the first of those that need most, at the first line
        let mut most: Option<(u64, usize, Vec<usize>, usize)> = None;
        for (devices, k) in sharing {
            let (i, bytes) = highest(&self.spans.during(m, &devices));
            if most.as_ref().is_none_or(|(b, _, _, o)| (bytes, *o) > (*b, k)) {
                most = Some((bytes, i, devices, k));
            }
        }
        let (bytes, i, devices, k) = most?;
        let of = if alike { vec![] } else { self.levels.coords(of, k) };
        let peak = Peak { memory: memory.name.clone(), size, bytes, line: self.start + self.steps[i].line, at: self.steps[i].text.at(), round: self.steps[i].round.at(), of, values: self.spans.at(m, &devices, i) };
        Some((peak, k))
    }
}

#[cfg(test)]
mod tests {
    use super::walk::Span;
    use super::*;
    use crate::verify::SystemReport;
    use crate::SystemFile;
    use test_case::test_case;

    const TOP: &str = "topology
  level core device
  level chip = core × 2  noc bw=64
  level node = chip × 2  ib bw=50
  memory dram of node  dram size=8KiB
  memory l2 of chip  scratchpad size=2KiB  from dram
  memory l1 of core  scratchpad size=1KiB align=100  from l2

program
";

    fn checked(program: &str) -> SystemReport {
        SystemFile::parse("x", &format!("{TOP}{program}")).unwrap_or_else(|e| panic!("{e}")).verify().unwrap()
    }

    /// Device 1 has `x` alone, and its part is a quarter of `dram` and half of `l2`.
    #[test_case("h:256" => Vec::<String>::new(); "just its part")]
    #[test_case("h:260" => vec!["ME4  core:cp3 (line 14): this line needs 2080 bytes of `dram` on device 1 (`chip:0 core:1`), but each of the 4 devices that share it has a part of 2 KiB: `x` 1040 bytes, `y` 1040 bytes; all values together fit".to_string(), "ME4  core:cp1 (line 12): this line needs 1040 bytes of `l2` on device 1 (`chip:0 core:1`), but each of the 2 devices that share it has a part of 1 KiB: `x.l2` 1040 bytes; all values together fit".to_string()]; "a little more of two memories")]
    #[test_case("h:520" => vec!["ME4  core:cp3 (line 14): this line needs 4160 bytes of `dram` on device 1 (`chip:0 core:1`), but each of the 4 devices that share it has a part of 2 KiB: `x` 2080 bytes, `y` 2080 bytes; all values together fit".to_string()]; "too much of l2 for all, which is a violation instead")]
    fn a_device_with_more_than_its_part(h: &str) -> Vec<String> {
        let r = checked(&format!("  core:ld1: load x ← ext → x : {{{h}}} f32 @chip:0 @core:1
  core:ld2: load z ← ext → z : {{o:4}} f32 @chip:0 @core:0
  core:cp1: copy x[h] → x.l2 : {{{h}}} f32 @chip:0 @core:1 in l2  after(core:ld1)
  core:cp2: copy z[o] → z.l2 : {{o:4}} f32 @chip:0 @core:0 in l2  after(core:ld2)
  core:cp3: copy x.l2[h] → y : {{{h}}} f32 @chip:0 @core:1  after(core:cp1)
  core:cp4: copy z.l2[o] → w : {{o:4}} f32 @chip:0 @core:0  after(core:cp2)
  return x, y, w
"));
        assert_eq!(r.violations.len(), usize::from(h == "h:520"), "{:?}", r.violations);
        assert!(r.notes.iter().all(|n| n.rule != Rule::ME4), "only who asks about memory hears of it");
        r.uneven.iter().map(SystemFinding::to_string).collect()
    }

    fn shown(program: &str) -> Vec<String> {
        let r = checked(program);
        assert_eq!(r.violations, []);
        r.peaks.iter().map(|p| format!("{}{} {} {}", p.memory, p.of.iter().map(|c| format!(" {c}")).collect::<String>(), p.bytes, p.values.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", "))).collect()
    }

    /// Only the owners have it, and each memory is counted by itself.
    #[test]
    fn a_value_with_owners() {
        let program = "  core:ld1: load x ← ext → x : {h:64} f32 ^core @chip:1
  core:cp1: copy x[h] → x.l2 : {h:64} f32 ^core @chip:1 in l2  after(core:ld1)
  core:cp2: copy x.l2[h] → x.l1 : {h:64} f32 ^core @chip:1 in l1  after(core:cp1)
  core:cp3: copy x.l1[h] → y.l2 : {h:64} f32 ^core @chip:1 in l2  after(core:cp2)
  core:cp4: copy y.l2[h] → y : {h:64} f32 ^core @chip:1  after(core:cp3)
  return y
";
        assert_eq!(shown(program), ["dram 512 `x` 2 × 256 bytes", "l2 chip:1 512 `x.l2` 2 × 256 bytes", "l1 chip:1 core:0 300 `x.l1` 300 bytes"]);
    }

    #[test]
    fn without_owners_all_memories_are_alike() {
        let program = "  core:ld1: load x ← ext → x : {h:64} f32 ^\n  core:cp1: copy x[h/core] → x.l2 : {h:64/core} f32 ^chip in l2  after(core:ld1)\n  return x\n";
        // the part that the copy reads is counted once more
        assert_eq!(shown(program), ["dram 1536 `x` 4 × 256 bytes, the part read of `x` 4 × 128 bytes", "l2 256 `x.l2` 2 × 128 bytes", "l1 0 "]);
    }

    #[test_case("h:256" => Vec::<String>::new(); "just as much as there is")]
    #[test_case("h:260" => vec!["`l2` holds 2 KiB, but this line needs 2080 bytes there: `x.l2` 2 × 1040 bytes; only values are counted".to_string()]; "a little more")]
    #[test_case("h:..300" => vec!["`l2` holds 2 KiB, but this line needs 2400 bytes there: `x.l2` 2 × 1200 bytes; only values are counted".to_string()]; "a bound counts as the size")]
    #[test_case("h" => vec!["the bytes of `x : {h} f32 ^` cannot be counted: axis `h` has no size, or too large a one".to_string()]; "no size")]
    fn the_size_of_a_memory(axis: &str) -> Vec<String> {
        let r = checked(&format!("  core:ld1: load x ← ext → x : {{{axis}}} f32 ^\n  core:cp1: copy x[h] → x.l2 : {{{axis}}} f32 ^ in l2  after(core:ld1)\n  return x\n"));
        assert!(r.violations.iter().all(|v| v.rule == Rule::ME4));
        r.violations.into_iter().map(|v| v.detail).collect()
    }

    /// On each core x has 4096 bytes and y 8192, and in a round u and p have 1024, and q and r 2048.
    ///
    /// ```text
    /// core  cp1₀ cp2₀ cp1₁ cp2₁ e1₀ cp1₂ …
    /// noc            g₀        g₁          with q₀ and r₀, there can be p₁ and q₁
    /// ```
    ///
    /// Only one round at a time has something in l1, because only lines that compute have values there.
    #[test_case("" => (12288 + 2048 + 2048, 1024); "one round after the other")]
    #[test_case(" ahead=1" => (12288 + 2048 + 2048 + 1024 + 2048, 1024); "the next round is on its way")]
    #[test_case(" ahead=2" => (12288 + 2048 + 2048 + 1024 + 2048 + 2048, 1024); "and what an older one yields has not become a part of y")]
    fn rounds_that_overlap(ahead: &str) -> (u64, u64) {
        overlapped(ahead, &[])
    }

    /// In `e2`, p is also read by a line that computes, which can be over before the communication is: s has 1024 bytes in a round, and 4096 in all. With q and r of a
    /// round and its s, there are p, q and s of the next one.
    #[test]
    fn a_value_with_two_readers() {
        let more = [("    core:e1:", "    core:e2: silu p[h/i, a/core] → s : {h:256/i, a:8/core} f32  after(core:cp2)\n    core:e1:"), ("yield r", "yield r, s"), ("→ y : {h:256, a:8} f32 ^", "→ y : {h:256, a:8} f32 ^, z : {h:256, a:8/core} f32")];
        assert_eq!(overlapped(" ahead=1", &more).0, 12288 + 4096 + (2048 + 2048 + 1024) + (1024 + 2048 + 1024));
    }

    /// Most can be there while the device computes nothing: after e2₁ and before e3₀, which waits for g₀.
    ///
    /// ```text
    /// core  e1₀ e5₀ e2₀ e1₁ e5₁ e2₁    e3₀ e4₀ e3₁ e4₁
    /// noc        g₀         g₁                            reads p, as e5 does. It can still need p when e5 is over
    /// ib                a₀          a₁                    begins after e2, so t₁ is not there during e2₁. But then r₁ is not there any more
    /// ```
    ///
    /// x and z have 2048 bytes, and y has 1024. In a round p, r and s have 1024, and q and t 2048. During e3₀ v is there, but p₀ is not, and it is larger.
    #[test]
    fn a_value_that_a_slow_communication_reads() {
        let text = "topology
  level core device
  level chip = core × 2  noc bw=64
  level board = chip × 2  ib bw=8
  memory dram of core  dram size=1MiB

program
  core:ld1: load x ← ext → x : {h:256, a:4/core, b:2/chip} f32
  core:lp1: loop i:2 ahead=1 → y : {h:256, b:2/chip} f32 ^core, z : {h:256, a:4/core} f32 ^chip  after(core:ld1)
    core:e1: silu x[h/i, a/core, b/chip] → p : {h:256/i, a:4/core, b:2/chip} f32
    noc:g1: all_gather p group=core axis=a order=[0 1] → q : {h:256/i, a:4, b:2/chip} f32 ^core  after(core:e1)
    core:e5: silu p[h/i, a/core, b/chip] → r : {h:256/i, a:4/core, b:2/chip} f32  after(core:e1)
    core:e2: silu r[h/i, a/core, b/chip] → s : {h:256/i, a:4/core, b:2/chip} f32  after(core:e5)
    ib:a1: all_gather s group=chip axis=b order=[0 1] → t : {h:256/i, a:4/core, b:2} f32 ^chip  after(core:e2)
    core:e3: matmul q[h/i, a, b/chip], q[h/i, a, b/chip] contract=a → v : {h:256/i, b:2/chip} f32 ^core  after(noc:g1)
    core:e4: matmul t[h/i, a/core, b], t[h/i, a/core, b] contract=b → w : {h:256/i, a:4/core} f32 ^chip  after(ib:a1)
    yield v, w
  return y, z
";
        let r = SystemFile::parse("x", text).unwrap_or_else(|e| panic!("{e}")).verify().unwrap();
        assert_eq!(r.violations, []);
        assert_eq!((r.peaks[0].bytes, r.peaks[0].round.to_string().as_str()), (2 * 2048 + 1024 + 2 * (1024 + 2048 + 1024 + 2048), "ib:a1"));
    }

    /// A round that ends with a message. While e₂ is computed, that of round 1 can still be on its way, with p₁ and q₁.
    #[test_case("" => 2048 + 4096 + 512 + 1024; "one round after the other")]
    #[test_case(" ahead=1" => 2048 + 4096 + 2 * (512 + 1024); "two at a time")]
    #[test_case(" ahead=2" => 2048 + 4096 + 3 * (512 + 1024); "three")]
    fn rounds_that_end_with_a_message(ahead: &str) -> u64 {
        let text = format!("topology
  level core device
  level chip = core × 2  noc bw=64
  memory dram of core  dram size=1MiB

program
  core:ld1: load x ← ext → x : {{h:256, a:4/core}} f32
  core:lp1: loop i:4{ahead} → y : {{h:256, a:4}} f32 ^  after(core:ld1)
    core:e1: silu x[h/i, a/core] → p : {{h:256/i, a:4/core}} f32
    noc:g1: all_gather p group=core axis=a order=[0 1] → q : {{h:256/i, a:4}} f32 ^  after(core:e1)
    yield q
  return y
");
        let r = SystemFile::parse("x", &text).unwrap_or_else(|e| panic!("{e}")).verify().unwrap();
        assert_eq!(r.violations, []);
        r.peaks[0].bytes
    }

    /// Two messages, one after the other, are not held up by what the device computes. So during e3₀, those of the two next rounds can be there already.
    ///
    /// x has 2048 bytes and y 1024. In a round p has 512, q 1024, and t and r 2048.
    #[test]
    fn messages_that_come_early() {
        let text = "topology
  level core device
  level chip = core × 2  noc bw=64
  level board = chip × 2  ib bw=8
  memory dram of core  dram size=1MiB

program
  core:ld1: load x ← ext → x : {h:256, a:4/core, b:2/chip} f32
  core:lp1: loop i:4 ahead=2 → y : {h:256} f32 ^  after(core:ld1)
    core:e1: silu x[h/i, a/core, b/chip] → p : {h:256/i, a:4/core, b:2/chip} f32
    noc:g1: all_gather p group=core axis=a order=[0 1] → q : {h:256/i, a:4, b:2/chip} f32 ^core  after(core:e1)
    ib:a1: all_gather q group=chip axis=b order=[0 1] → t : {h:256/i, a:4, b:2} f32 ^  after(noc:g1)
    core:e3: silu t[h/i, a, b] → r : {h:256/i, a:4, b:2} f32 ^  after(ib:a1)
    core:e4: matmul r[h/i, a, b], r[h/i, a, b] contract=a,b → v : {h:256/i} f32 ^  after(core:e3)
    yield v
  return y
";
        let r = SystemFile::parse("x", text).unwrap_or_else(|e| panic!("{e}")).verify().unwrap();
        assert_eq!(r.violations, []);
        assert_eq!((r.peaks[0].bytes, r.peaks[0].round.to_string().as_str()), (2048 + 1024 + (2048 + 2048) + 2 * (512 + 1024 + 2048), "core:e3"));
    }

    /// The peaks of both memories.
    fn overlapped(ahead: &str, changes: &[(&str, &str)]) -> (u64, u64) {
        let text = format!("topology
  level core device
  level chip = core × 2  noc bw=64
  memory dram of core  dram size=1MiB
  memory l1 of core  scratchpad size=1KiB  from dram

program
  core:ld1: load x ← ext → x : {{h:256, a:8/core}} f32
  core:lp1: loop i:4{ahead} → y : {{h:256, a:8}} f32 ^  after(core:ld1)
    core:cp1: copy x[h/i, a/core] → u : {{h:256/i, a:8/core}} f32 in l1
    core:cp2: copy u[h/i, a/core] → p : {{h:256/i, a:8/core}} f32  after(core:cp1)
    noc:g1: all_gather p group=core axis=a order=[0 1] → q : {{h:256/i, a:8}} f32 ^  after(core:cp2)
    core:e1: silu q[h/i, a] → r : {{h:256/i, a:8}} f32 ^  after(noc:g1)
    yield r
  return y
");
        let text = changes.iter().fold(text, |t, (old, new)| t.replacen(old, new, 1));
        let r = SystemFile::parse("x", &text).unwrap_or_else(|e| panic!("{e}")).verify().unwrap();
        assert_eq!(r.violations, []);
        (r.peaks[0].bytes, r.peaks[1].bytes)
    }

    /// The names in the body are the same in every round, so there is no text without the loops.
    #[test]
    fn loops_that_cannot_be_written_out() {
        let program = "  core:ld1: load x ← ext → x : {h:64} f32 ^
  core:lp1: loop l:2 carry a=x → y : {h:64} f32 ^  after(core:ld1)
    core:lp2: loop m:3 carry b=a → c : {h:64} f32 ^
      core:e1: silu b[h] → d : {h:64} f32 ^
      core:e2: silu d[h] → e : {h:64} f32 ^  after(core:e1)
      yield e
    core:e3: add a[h], c[h] → f : {h:64} f32 ^  after(core:lp2)
    yield f
  return y
";
        let r = checked(program);
        assert_eq!(r.violations, []);
        // a stays for e3, and in the first round b is the same value: with d and e that is 3, first at e2
        let dram = &r.peaks[0];
        assert_eq!((dram.bytes, dram.line, dram.at.to_string()), (3 * 1024, 14, "core:e2".to_string()));
    }

    /// The names of a loop over pieces are those of the text, also inside of a loop over layers, whose number the first round has.
    #[test]
    fn the_line_of_a_piece() {
        let program = "  core:ld1: load x ← ext → x : {h:64} f32 ^
  core:lp1: loop l:2 carry a=x → y : {h:64} f32 ^  after(core:ld1)
    core:lp2@l: loop i:2 → b@l : {h:64} f32 ^
      core:cp1@l: copy a[h/i] → p : {h:64/i} f32 ^ in l2
      core:cp2: copy p[h/i] → q : {h:64/i} f32 ^  after(core:cp1@l)
      yield q
    yield b@l
  return y
";
        let r = checked(program);
        assert_eq!(r.violations, []);
        let l2 = &r.peaks[1];
        assert_eq!((l2.bytes, l2.line, l2.at.to_string(), l2.round.to_string()), (256, 13, "core:cp1@l".to_string(), "core:cp1@0".to_string()));
        assert_eq!((r.peaks[0].bytes, r.peaks[0].line), (2560, 13));
    }

    /// A line after a loop, in a body and in the program, and a second loop with the name of the first and other rounds.
    #[test]
    fn lines_after_a_loop() {
        let program = "  core:ld1: load x ← ext → x : {h:64} f32 ^
  core:lp1: loop i:2 → y : {h:64} f32 ^  after(core:ld1)
    core:lp2: loop j:2 → p : {h:64/i} f32 ^
      core:e1: silu x[h/(i·j)] → q : {h:64/(i·j)} f32 ^
      yield q
    core:cp1: copy p[h/i] → r : {h:64/i} f32 ^ in l2  after(core:lp2)
    core:cp2: copy r[h/i] → s : {h:64/i} f32 ^  after(core:cp1)
    yield s
  core:lp3: loop i:4 → z : {h:64} f32 ^  after(core:lp1)
    core:cp3: copy y[h/i] → t : {h:64/i} f32 ^ in l2
    core:cp4: copy t[h/i] → u : {h:64/i} f32 ^ in l1  after(core:cp3)
    core:cp5: copy u[h/i] → w : {h:64/i} f32 ^ in l2  after(core:cp4)
    core:cp6: copy w[h/i] → v : {h:64/i} f32 ^  after(core:cp5)
    yield v
  return z
";
        let r = checked(program);
        assert_eq!(r.violations, []);
        assert_eq!(r.peaks.iter().map(|p| (p.bytes, p.line, p.at.to_string())).skip(1).collect::<Vec<_>>(), [(256, 15, "core:cp1".to_string()), (100, 20, "core:cp4".to_string())]);
        // the same where the layers cannot be written out, because b is made in every round
        let layers = "  core:ld1: load x ← ext → x : {h:64} f32 ^
  core:lp1: loop l:2 carry a=x → y : {h:64} f32 ^  after(core:ld1)
    core:e1: silu a[h] → b : {h:64} f32 ^
    yield b
  core:cp1: copy y[h] → z : {h:64} f32 ^ in l2  after(core:lp1)
  return x
";
        assert_eq!(checked(layers).peaks[1].line, 14);
    }

    #[test_case(999_999, None; "as many as are counted")]
    #[test_case(1_000_000, Some("what the memories need cannot be counted: with all rounds of its loops, the program does more than 1000000 lines"); "one more")]
    fn many_rounds(rounds: usize, why: Option<&str>) {
        let r = checked(&format!("  core:ld1: load x ← ext → x : {{h:4}} f32 ^\n  core:lp1: loop l:{rounds} carry a=x → y : {{h:4}} f32 ^  after(core:ld1)\n    core:e1: silu a[h] → b : {{h:4}} f32 ^\n    yield b\n  return y\n"));
        assert_eq!(r.violations.iter().map(|v| (v.line, v.detail.as_str())).collect::<Vec<_>>(), why.map(|w| (12, w)).into_iter().collect::<Vec<_>>());
    }

    /// The memory is named that needs most, and the first one of several. Only what it has is listed.
    #[test]
    fn values_with_other_owners_are_not_there() {
        let send = "  core:ld1: load x ← ext → x : {h:64} f32 ^core @chip:0
  ib:s1: send x group=chip from=0 to=1 → y : {h:64} f32 ^core @chip:1  after(core:ld1)
  core:cp1: copy y[h/core] → y.l2 : {h:64/core} f32 @chip:1 in l2  after(ib:s1)
  core:cp2: copy y.l2[h/core] → y.l1 : {h:64/core} f32 @chip:1 in l1  after(core:cp1)
  return y
";
        // the dram is of the node, so it has both, and the part that cp1 reads is on the two cores of chip 1
        assert_eq!(shown(send), ["dram 1024 `x` 2 × 256 bytes, `y` 2 × 256 bytes", "l2 chip:1 256 `y.l2` 2 × 128 bytes", "l1 chip:1 core:0 200 `y.l1` 200 bytes"]);
        let of_chip = |text: &str| SystemFile::parse("x", &format!("{TOP}{text}").replace("dram of node", "dram of chip")).unwrap().verify().unwrap().peaks[0].clone();
        let most = of_chip(send);
        assert_eq!((most.bytes, most.of[0].to_string()), (768, "chip:1".to_string()));
        assert_eq!(most.values.iter().map(|v| v.to_string()).collect::<Vec<_>>(), ["`y` 2 × 256 bytes", "the part read of `y` 2 × 128 bytes"]);
        // x is there until the end, but not on chip 1
        let both = send.replace("  core:cp1: copy y[h/core] → y.l2 : {h:64/core} f32 @chip:1 in l2  after(ib:s1)\n  core:cp2: copy y.l2[h/core] → y.l1 : {h:64/core} f32 @chip:1 in l1  after(core:cp1)\n  return y",
            "  core:e1: silu y[h] → z : {h:64} f32 ^core @chip:1  after(ib:s1)\n  return x");
        assert_eq!(of_chip(&both).values.iter().map(|v| v.value.to_string()).collect::<Vec<_>>(), ["y", "z"]);
        let alike = of_chip(&format!("{}  return y\n", &send[..send.find("  core:cp1").unwrap()]));
        assert_eq!((alike.bytes, alike.of[0].to_string(), alike.values.len()), (512, "chip:0".to_string(), 1));
    }

    /// The line is that of the text, also after `split` lines. The hardware decides what is in a cache, so nothing is counted there.
    #[test]
    fn a_digit_of_a_level_and_a_cache() {
        let text = "topology
  level core device
  level chip = core × 6  noc
  memory dram of core  dram size=1KiB
  memory l1 of core  cache size=1KiB  from dram

program
  split core = core.a:3 × core.b:2
  core:ld1: load x ← ext → x : {h:64} f32 ^core.b @core.a:2
  return x
";
        let r = SystemFile::parse("x", text).unwrap().verify().unwrap();
        assert_eq!(r.violations, []);
        assert_eq!(r.peaks.iter().map(|p| (p.memory.as_str(), p.bytes, p.line, p.of[0].to_string())).collect::<Vec<_>>(), [("dram", 256, 9, "core:4".to_string())]);
    }

    #[test]
    fn a_message_names_the_largest() {
        let held = |n: u64| Held { value: format!("v{n}").parse().unwrap(), cut: false, each: n * 1024, devices: 1 };
        let at = checked("  core:ld1: load x ← ext → x : {h:4} f32 ^\n  return x\n").peaks[0].at.clone();
        let peak = |n: u64| Peak {
            memory: Name::new("s").unwrap(), size: 1024, bytes: 4096, line: 7, at: at.clone(), round: at.clone(), of: vec![], values: (1..=n).rev().map(held).collect(),
        };
        assert!(peak(4).too_much().unwrap().detail.ends_with("there: `v4` 4 KiB, `v3` 3 KiB, `v2` 2 KiB, `v1` 1 KiB; only values are counted"));
        assert!(peak(6).too_much().unwrap().detail.ends_with("`v3` 3 KiB, and 2 more with 3 KiB; only values are counted"));
        assert_eq!(Peak { bytes: 1024, ..peak(4) }.too_much(), None);
    }

    #[test]
    fn too_much_to_count_is_not_little() {
        let name = "x".parse().unwrap();
        let span = |from, to| Span { value: &name, cut: false, by: from, from, to, each: u64::MAX, memory: 0, owner: 0 };
        let (a, b) = (span(0, 1), span(1, 2));
        let spans = Spans { steps: 3, owners: vec![&[]], all: vec![a, b] };
        assert_eq!(highest(&spans.during(0, &[2])), (1, u64::MAX));
        assert_eq!(highest(&spans.during(0, &[0])), (0, 0));
    }

    /// Every line, for one device: what `peaks` gives is the most of it, on the device that needs most.
    #[test]
    fn every_line_of_a_device() {
        let send = "  core:ld1: load x ← ext → x : {h:64} f32 ^core @chip:0
  ib:s1: send x group=chip from=0 to=1 → y : {h:64} f32 ^core @chip:1  after(core:ld1)
  core:cp1: copy y[h/core] → y.l2 : {h:64/core} f32 @chip:1 in l2  after(ib:s1)
  core:cp2: copy y.l2[h/core] → y.l1 : {h:64/core} f32 @chip:1 in l1  after(core:cp1)
  return y
";
        let file = SystemFile::parse("x", &format!("{TOP}{send}")).unwrap();
        let filled = file.filled(0).unwrap();
        assert_eq!(filled.lines().iter().map(|l| l.id.to_string()).collect::<Vec<_>>(), ["core:ld1", "ib:s1", "core:cp1", "core:cp2"]);
        let of = |device| filled.of(device).into_iter().map(|u| (u.memory.unwrap().name.to_string(), u.devices, u.bytes, u.most)).collect::<Vec<_>>();
        // the part that cp1 reads is there once more, on two cores
        let dram = ("dram".to_string(), 4, vec![512, 1024, 768, 512], 1);
        assert_eq!(of(0), [dram.clone(), ("l2".to_string(), 2, vec![0; 4], 0), ("l1".to_string(), 1, vec![0; 4], 0)]);
        assert_eq!(of(3), [dram, ("l2".to_string(), 2, vec![0, 0, 256, 256], 2), ("l1".to_string(), 1, vec![0, 0, 0, 200], 3)]);
        for p in file.verify().unwrap().peaks {
            let most = (0..4).flat_map(|d| filled.of(d)).filter(|u| u.memory.unwrap().name == p.memory).max_by_key(|u| u.bytes[u.most]).unwrap();
            assert_eq!((most.bytes[most.most], most.values), (p.bytes, p.values));
        }
    }

    /// Every returned value is there until the end, and not only the first.
    #[test_case("y" => vec![256, 512, 512]; "one")]
    #[test_case("y, x" => vec![256, 512, 768]; "two")]
    #[test_case("x, y" => vec![256, 512, 768]; "in another order")]
    fn returned_values_stay(all: &str) -> Vec<u64> {
        let lines = "  core:ld1: load x ← ext → x : {h:64} f32 ^\n  core:e1: silu x[h] → y.1 : {h:64} f32 ^  after(core:ld1)\n  core:e2: silu y.1[h] → y : {h:64} f32 ^  after(core:e1)\n";
        let file = SystemFile::parse("x", &format!("topology\n  level core device\n  level chip = core × 1  wire\n\nprogram\n{lines}  return {all}\n")).unwrap();
        file.filled(0).unwrap().of(0)[0].bytes.clone()
    }

    /// Without `memory` lines the values of each device are counted, and what another program gets is there until it has it.
    #[test]
    fn programs_with_names() {
        let file = SystemFile::parse("x", include_str!("../../../tests/corpus/sections/prep-train.system.moonlet")).unwrap();
        let of = |section: usize| {
            let filled = file.filled(section).unwrap();
            let [u] = &filled.of(0)[..] else { panic!("one place for all values") };
            (filled.lines().iter().map(|l| l.id.to_string()).collect::<Vec<_>>().join(" "), u.memory.is_none(), u.bytes.clone())
        };
        assert_eq!(of(0), ("prep/cpu:ld1 prep/cpu:ld2 prep/cpu:m1 train/pcie:mv1".to_string(), true, vec![384, 576, 832, 256]));
        assert_eq!(of(1).2, [128, 384, 1408, 2048]);
    }

    /// Every step of the rounds, and the most is what the check of the memories finds.
    #[test_case(include_str!("../../../tests/corpus/memory/two-memories.system.moonlet"), "core:cp3" => (4 + 4 * 26 + 2, 4 + 26 + 1 + 2 * 3, vec![1, 2]); "a loop in a loop")]
    #[test_case(include_str!("../../../tests/corpus/memory/rounds.system.moonlet"), "core:m1" => (3 + 4 * 3 + 1, 3 + 3 + 1, vec![1]); "a loop")]
    fn rounds_over_pieces(text: &str, id: &str) -> (usize, usize, Vec<usize>) {
        let file = SystemFile::parse("x", text).unwrap();
        let filled = file.filled(0).unwrap();
        for p in file.verify().unwrap().peaks {
            let u = filled.of(0).into_iter().find(|u| u.memory.unwrap().name == p.memory).unwrap();
            assert_eq!((u.bytes[u.most], &u.values, filled.at(u.most).unwrap().0.id.to_string()), (p.bytes, &p.values, p.round.to_string()));
        }
        let line = filled.lines().iter().find(|l| l.id.to_string() == id).unwrap();
        let rounds: Vec<usize> = (1..=line.loops.len()).collect();
        let step = line.step(&rounds);
        let (found, at) = filled.at(step).unwrap();
        assert_eq!(found.id, line.id);
        assert_eq!(filled.at(filled.of(0)[0].bytes.len()), None);
        (filled.of(0)[0].bytes.len(), step, at)
    }

    /// Every step belongs to one line in one round, in the order of the turns, and the most is what the check of the memories finds. The loop `lp2` has
    /// two steps in each of its two rounds.
    #[test_case("" => "e1₀ ag1₀ e2₀₀ e3₀₀ e2₀₁ e3₀₁ e1₁ ag1₁ e2₁₀ e3₁₀ e2₁₁ e3₁₁ e1₂ ag1₂ e2₂₀ e3₂₀ e2₂₁ e3₂₁"; "one after the other")]
    #[test_case(" ahead=1" => "e1₀ ag1₀ e1₁ ag1₁ e2₀₀ e3₀₀ e2₀₁ e3₀₁ e1₂ ag1₂ e2₁₀ e3₁₀ e2₁₁ e3₁₁ e2₂₀ e3₂₀ e2₂₁ e3₂₁"; "overlapped")]
    fn the_steps_of_rounds(ahead: &str) -> String {
        let program = format!("  core:ld1: load x ← ext → x : {{t:12, h:64}} f32 ^
  core:lp1: loop i:3{ahead} → y : {{t:12, h:64}} f32 ^  after(core:ld1)
    core:e1: silu x[t/i, h/core] → a : {{t:12/i, h:64/core}} f32 ^chip
    noc:ag1: all_gather a group=core axis=h order=[0 1] → b : {{t:12/i, h:64}} f32 ^  after(core:e1)
    core:lp2: loop j:2 → c : {{t:12/i, h:64}} f32 ^  after(noc:ag1)
      core:e2: silu b[t/i, h/j] → d : {{t:12/i, h:64/j}} f32 ^
      core:e3: silu d[t/i, h/j] → e : {{t:12/i, h:64/j}} f32 ^  after(core:e2)
      yield e
    yield c
  core:e4: silu y[t, h] → z : {{t:12, h:64}} f32 ^  after(core:lp1)
  return z
");
        let text = format!("{}{program}", TOP.replace("8KiB", "80KiB").replace("2KiB", "16KiB"));
        let file = SystemFile::parse("x", &text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        let peaks = file.verify().unwrap_or_else(|e| panic!("{e}\n{text}")).peaks;
        let filled = file.filled(0).unwrap();
        for p in &peaks {
            let u = filled.of(0).into_iter().find(|u| u.memory.unwrap().name == p.memory).unwrap();
            assert_eq!((u.bytes[u.most], &u.values), (p.bytes, &p.values));
        }
        let steps = filled.of(0)[0].bytes.len();
        let done: Vec<_> = (0..steps).map(|k| filled.at(k).unwrap()).collect();
        assert!(done.iter().enumerate().all(|(k, (l, rounds))| l.step(rounds) == k) && filled.at(steps).is_none());
        let name = |(l, rounds): &(&FilledLine, Vec<usize>)| l.id.id.to_string() + &rounds.iter().map(|r| ["₀", "₁", "₂"][*r]).collect::<String>();
        let names: Vec<String> = done.iter().map(name).collect();
        assert_eq!((&names[0][..], &names[steps - 1][..]), ("ld1", "e4"));
        names[1..steps - 1].join(" ")
    }

    /// What goes from round to round is there twice, but not in the first one, whose value somebody else reads too.
    #[test]
    fn rounds_that_differ() {
        let program = "  core:ld1: load x ← ext → x : {h:4} f32 ^\n  core:lp1: loop l:3 carry a=x → y : {h:4} f32 ^  after(core:ld1)\n    core:e1: silu a[h] → b : {h:4} f32 ^\n    yield b\n  core:e2: silu x[h] → z : {h:4} f32 ^  after(core:ld1)\n  return y\n";
        let file = SystemFile::parse("x", &format!("{TOP}{program}")).unwrap();
        // on four cores, 16 bytes each
        assert_eq!(file.filled(0).unwrap().of(0)[0].bytes, [64, 128, 192, 192, 192]);
    }

    #[test_case("  core:ld1: load x ← ext → x : {h} f32 ^\n  return x\n" => "core:ld1: the bytes of `x : {h} f32 ^` cannot be counted: axis `h` has no size, or too large a one"; "no size")]
    fn what_cannot_be_counted(program: &str) -> String {
        let file = SystemFile::parse("x", &format!("{TOP}{program}")).unwrap();
        file.filled(0).err().unwrap().to_string()
    }
}
