//! [`Filled`]: what is in the memories during every line.
//!
//! The rounds of a loop with `ahead` are not one after the other, so a line has a step of its own in each of them:
//!
//! ```text
//! # lines
//! chip:ld1: load x ← ext → x : {t:6, h:64} f32 ^
//! chip:lp1: loop i:3 ahead=1 → y : {t:6, h:64} f32 ^  after(chip:ld1)
//!   chip:e1: silu x[t/i, h/chip] → a : {t:6/i, h:64/chip} f32
//!   nvswitch:g1: all_gather a group=chip axis=h order=[0 1] → b : {t:6/i, h:64} f32 ^chip  after(chip:e1)
//!   chip:e2: silu b[t/i, h] → c : {t:6/i, h:64} f32 ^chip  after(nvswitch:g1)
//!   yield c
//! return y
//! ```
//!
//! ```text
//! # steps
//! line  first  later
//! ld1   0
//! e1    1      0 2 5
//! g1    2      0 2 5
//! e2    5      0 3 4
//! ```
//!
//! On a device x has 1536 bytes, and so has the place for y, which is there from the first round on. In a round a and the part of x that e1 reads have 256, and
//! b and c 512:
//!
//! ```text
//! # bytes
//! step   0     1     2     3     4     5     6     7     8     9
//! line   ld1   e1₀   g1₀   e1₁   g1₁   e2₀   e1₂   g1₂   e2₁   e2₂
//! bytes  1536  3584  3840  4352  4608  4864  4352  4608  4864  4608
//! ```

use super::{at_most_u64, highest, Held};
use super::walk::{Spans, Step, Walk};
use crate::error::FilledError;
use crate::memory::FilledBy;
use crate::ops::Kind;
use crate::sections::SystemFile;
use crate::program::lines::Lines;
use crate::system::Placed;
use crate::topology::{MemoryLine, Topology};
use crate::types::{Digit, InstrRef, Rounds};
use crate::verify::Levels;

/// What the devices of one program have in their memories during every line. Made by [`SystemFile::filled`].
///
/// It is counted as for the rule ME4 (SPEC 3.10), and also if the topology has no `memory` lines. Then nobody says how large the
/// memories are or who shares them, and the values of each device are counted without gaps.
///
/// ```
/// let text = "\
/// topology
///   level chip device
///   level node = chip × 2  nvswitch bw=900
///
/// program
///   chip:ld1: load x ← ext → x : {h:4} f32 ^
///   chip:e1: silu x[h] → y : {h:4} f32 ^  after(chip:ld1)
///   chip:e2: silu y[h] → z : {h:4} f32 ^  after(chip:e1)
///   return z
/// ";
/// let system = moonlet::SystemFile::parse("x", text).unwrap();
/// let filled = system.filled(0).unwrap();
/// let [all] = &filled.of(1)[..] else { panic!() };
/// assert_eq!((all.memory, &all.bytes[..], all.most), (None, &[16, 32, 32][..], 1));
/// ```
///
/// Every round of a loop has its own bytes. [`FilledLine::step`] says where they are:
///
/// ```
/// # let text = "\
/// # topology
/// #   level chip device
/// #   level node = chip × 2  nvswitch bw=900
/// #
/// # program
/// #   chip:ld1: load x ← ext → x : {h:4} f32 ^
/// #   chip:lp1: loop i:2 → y : {h:4} f32 ^  after(chip:ld1)
/// #     chip:e1: silu x[h/i] → y.i : {h:4/i} f32 ^chip
/// #     yield y.i
/// #   return y
/// # ";
/// // chip:lp1: loop i:2 → y : {h:4} f32 ^
/// //   chip:e1: silu x[h/i] → y.i : {h:4/i} f32 ^chip
/// # let system = moonlet::SystemFile::parse("x", text).unwrap();
/// let filled = system.filled(0).unwrap();
/// let e1 = &filled.lines()[1];
/// assert_eq!((e1.id.to_string(), e1.loops[0].rounds.count), ("chip:e1".to_string(), 2));
/// assert_eq!((e1.step(&[0]), e1.step(&[1])), (1, 2));
/// ```
///
/// The steps of rounds that overlap are in the order of their [turns](crate::Turns). A step then has everything that can be there while its line is done, and
/// a device that does the rounds one by one has less.
pub struct Filled<'a> {
    topology: &'a Topology,
    levels: Levels,
    lines: Vec<FilledLine>,
    spans: Spans<'a>,
}

/// A line of a [`Filled`] program that is not a loop, and when it is done.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilledLine {
    pub id: InstrRef,
    /// The step at which it is done for the first time.
    pub first: usize,
    /// The loops that it is in, the outermost first.
    pub loops: Vec<FilledLoop>,
}

/// A loop around a [`FilledLine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilledLoop {
    pub id: InstrRef,
    pub rounds: Rounds,
    /// How many steps one round has.
    pub steps: usize,
    /// How many steps after round 0 the line, or the loop with it, begins in each round. With `ahead`, steps of other rounds are between those of one.
    pub later: Vec<usize>,
}

impl FilledLine {
    /// The step at which it is done in these rounds of [`FilledLine::loops`], each counted from 0.
    pub fn step(&self, rounds: &[usize]) -> usize {
        self.first + self.loops.iter().zip(rounds).map(|(l, k)| l.later[*k]).sum::<usize>()
    }

    /// The rounds in which it is done at a step, or `None` if another line is.
    fn rounds(&self, step: usize) -> Option<Vec<usize>> {
        let mut left = step.checked_sub(self.first)?;
        let rounds = self.loops.iter().map(|l| {
            // the last round that has begun
            let k = l.later.partition_point(|n| *n <= left) - 1;
            left -= l.later[k];
            k
        }).collect::<Vec<_>>();
        (left == 0).then_some(rounds)
    }
}

/// One memory of a [`Filled`] program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Use<'a> {
    /// `None` if the topology has no `memory` lines.
    pub memory: Option<&'a MemoryLine>,
    /// How many devices share it. All that they have is counted.
    pub devices: usize,
    /// What is in it during every step: a line of [`Filled::lines`], once for every round of the loops that it is in.
    pub bytes: Vec<u64>,
    /// The first step during which that is most.
    pub most: usize,
    /// What is there then, the largest first.
    pub values: Vec<Held>,
}

/// A value, or the part of one that a line reads, for as long as it is in a memory. If lines overlap, it can be there several times.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stay {
    pub held: Held,
    /// The step with the line that makes it, or that reads the part.
    pub by: usize,
    /// The first step and the last one.
    pub steps: (usize, usize),
}

impl Placed {
    /// The lines in this one, where `first` is the step at which it begins and `full` makes the full name of a line. Returns the step after it.
    fn lay(&self, first: usize, loops: &mut Vec<FilledLoop>, full: &impl Fn(&Placed) -> InstrRef, out: &mut Vec<FilledLine>) -> usize {
        let (Kind::Loop { rounds, .. }, Some(body)) = (self.instr.op.kind(), self.instr.bodies.first()) else {
            out.push(FilledLine { id: full(self), first, loops: loops.clone() });
            return first + 1;
        };
        let (start, depth) = (out.len(), loops.len());
        loops.push(FilledLoop { id: full(self), rounds: rounds.clone(), steps: 0, later: vec![] });
        // each line at its place in a round, and which part of `out` it is
        let mut end = first;
        let lines: Vec<_> = Lines::in_block(self.binary.as_str(), &body.lines).into_iter().map(|k| {
            let (at, from) = (end, out.len());
            end = body.lines[k].lay(at, loops, full, out);
            (k, at, end - at, from..out.len())
        }).collect();
        loops.pop();
        let steps = end - first;
        out[start..].iter_mut().for_each(|l| l.loops[depth].steps = steps);
        let begins = self.begins(first, rounds, &lines.iter().map(|(k, at, steps, _)| (*k, at - first, *steps)).collect::<Vec<_>>());
        for ((_, at, _, part), begins) in lines.into_iter().zip(begins) {
            for l in &mut out[part] {
                l.first = l.first - at + begins[0];
                l.loops[depth].later = begins.iter().map(|b| b - begins[0]).collect();
            }
        }
        first + steps * rounds.count
    }

    /// The step at which each of the `lines` of this loop begins in every round. A line is given by its number in the body, its place in a round and how
    /// many steps it has.
    fn begins(&self, first: usize, rounds: &Rounds, lines: &[(usize, usize, usize)]) -> Vec<Vec<usize>> {
        let steps: usize = lines.iter().map(|l| l.2).sum();
        let Some(turns) = self.turns().filter(|_| rounds.ahead > 0) else {
            return lines.iter().map(|(_, at, _)| (0..rounds.count).map(|k| first + k * steps + at).collect()).collect();
        };
        let (mut at, mut all) = (first, vec![vec![]; lines.len()]);
        for n in turns.all.iter().filter_map(|t| t.line).filter_map(|k| lines.iter().position(|l| l.0 == k)) {
            // the rounds of a line come one after the other
            all[n].push(at);
            at += lines[n].2;
        }
        all
    }
}

impl SystemFile {
    /// Counts what is in the memories while program number `section` runs. The file must have no violations.
    pub fn filled(&self, section: usize) -> Result<Filled<'_>, FilledError> {
        let s = &self.sections[section];
        let levels = self.levels(section)?;
        let reads = |p: &Placed| matches!(p.instr.op.kind(), Kind::Move { from, .. } if Some(from) == s.name());
        let order = self.order().into_iter().map(|(k, i)| (k, &self.sections[k].program.instrs[i]));
        let here: Vec<(usize, &Placed)> = order.filter(|(k, p)| *k == section || reads(p)).collect();
        let full = |k: usize, at: InstrRef| InstrRef { section: self.sections[k].name().cloned(), ..at };
        let count = |d: &Digit| levels.count(d);
        let mut w = Walk::new(&self.topology.memories, &count, 0);
        for (line, (k, p)) in here.iter().copied().enumerate() {
            let s = Step { line, text: p, round: p };
            match p.instr.op.kind() {
                Kind::Move { x, .. } if k != section => w.taken(s, x),
                _ => w.line(s).map_err(|f| FilledError::Line { at: Box::new(full(k, p.at())), reason: f.detail })?,
            }
        }
        let (_, spans) = w.end(&s.returns);
        // counted before, so the number of steps is not too large
        let mut lines = vec![];
        here.into_iter().fold(0, |at, (k, p)| p.lay(at, &mut vec![], &|p| full(k, p.at()), &mut lines));
        Ok(Filled { topology: &self.topology, levels, lines, spans })
    }
}

impl Filled<'_> {
    /// The lines of the program, of all its devices, and every `move` that takes a value from it, in canonical order. The lines of a
    /// loop are in the place of the loop.
    pub fn lines(&self) -> &[FilledLine] {
        &self.lines
    }

    /// What is done at a step: the line, and the round of each of its loops, counted from 0.
    pub fn at(&self, step: usize) -> Option<(&FilledLine, Vec<usize>)> {
        self.lines.iter().find_map(|l| Some((l, l.rounds(step)?)))
    }

    /// The memories that a device uses and the program fills, in the order of the `memory` lines. `device` is its number within
    /// the program.
    pub fn of(&self, device: usize) -> Vec<Use<'_>> {
        self.shared(device).into_iter().map(|s| {
            let bytes = self.spans.during(s.number, &s.having);
            let (most, _) = highest(&bytes);
            Use { memory: s.memory, devices: s.devices, most, values: self.spans.at(s.number, &s.having, most), bytes: bytes.into_iter().map(at_most_u64).collect() }
        }).collect()
    }

    /// What is in each memory of [`Filled::of`], and when. During every step, its bytes are [`Use::bytes`].
    pub fn stays(&self, device: usize) -> Vec<Vec<Stay>> {
        self.shared(device).into_iter().map(|m| {
            let there = self.spans.all.iter().filter(|s| s.memory == m.number && m.having[s.owner] > 0);
            there.map(|s| Stay { held: s.held(m.having[s.owner]), by: s.by, steps: (s.from, s.to) }).collect()
        }).collect()
    }

    fn shared(&self, device: usize) -> Vec<Shared<'_>> {
        let all = &self.topology.memories;
        let lines = all.iter().enumerate().filter(|(_, m)| m.kind.filled_by() == FilledBy::Program).map(|(k, m)| (k, Some(m)));
        lines.chain(all.is_empty().then_some((0, None))).map(|(number, memory)| {
            let devices = memory.map_or(1, |m| self.levels.share(&m.of));
            Shared { number, memory, devices, having: self.levels.having(devices, device / devices, &self.spans.owners) }
        }).collect()
    }
}

/// A memory, and the devices that share it.
struct Shared<'a> {
    /// Its place among the `memory` lines.
    number: usize,
    memory: Option<&'a MemoryLine>,
    devices: usize,
    /// For each of the owners of [`Spans`], how many of them have such a value.
    having: Vec<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// The messages of a round can come while an older round is computed.
    fn filled(ahead: &str, see: impl Fn(&Filled)) {
        let text = format!("topology
  level core device
  level chip = core × 2  noc bw=64
  level board = chip × 2  ib bw=8
  memory dram of chip  dram size=1MiB
  memory l1 of core  scratchpad size=8KiB  from dram

program
  core:ld1: load x ← ext → x : {{h:256, a:4/core, b:2/chip}} f32
  core:ld2: load z ← ext → z : {{h:256}} f32 @chip:0 @core:1
  core:lp1: loop i:4{ahead} → y : {{h:256, a:4, b:2}} f32 ^  after(core:ld1)
    core:cp1: copy x[h/i, a/core, b/chip] → p.s : {{h:256/i, a:4/core, b:2/chip}} f32 in l1
    core:cp2: copy p.s[h/i, a/core, b/chip] → p : {{h:256/i, a:4/core, b:2/chip}} f32  after(core:cp1)
    noc:g1: all_gather p group=core axis=a order=[0 1] → q : {{h:256/i, a:4, b:2/chip}} f32 ^core  after(core:cp2)
    ib:a1: all_gather q group=chip axis=b order=[0 1] → t : {{h:256/i, a:4, b:2}} f32 ^core ^chip  after(noc:g1)
    core:e3: silu t[h/i, a, b] → r : {{h:256/i, a:4, b:2}} f32 ^core ^chip  after(ib:a1)
    yield r
  return y, z
");
        let file = SystemFile::parse("x", &text).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(file.verify().unwrap().violations, []);
        see(&file.filled(0).unwrap());
    }

    #[test_case(""; "one round after the other")]
    #[test_case(" ahead=2"; "rounds that overlap")]
    fn what_stays_adds_up_to_the_bytes(ahead: &str) {
        filled(ahead, |f| for device in 0..4 {
            for (used, stays) in f.of(device).iter().zip(f.stays(device)) {
                let at = |k: usize| stays.iter().filter(|s| s.steps.0 <= k && k <= s.steps.1).map(|s| s.held.bytes()).sum::<u64>();
                assert_eq!((0..used.bytes.len()).map(at).collect::<Vec<_>>(), used.bytes);
            }
        });
    }

    #[test]
    fn a_value_can_be_there_before_the_step_that_makes_it() {
        filled(" ahead=2", |f| {
            let dram = f.stays(0).swap_remove(0);
            let early: Vec<_> = dram.iter().filter(|s| s.steps.1 < s.by && s.held.value.to_string() == "t").collect();
            assert!(!early.is_empty());
            assert!(early.iter().all(|s| f.at(s.by).unwrap().0.id.id.to_string() == "a1"));
        });
    }
}
