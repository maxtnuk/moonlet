//! What is in the memories of the devices, and when. How much each value takes is only passed on: [`moonlet::verify::Filled`] counts it, as for
//! `moonlet check --memory`. If only the order of the lines is known, it also says from when to when a value is there:
//!
//! ```text
//! core:cp1: copy x[t/i] → x.s : {t:8/i} f32 ^ in scratch      step  3     4     5     6     7     8
//! core:e1: silu x.s[t/i] → y.s : {t:8/i} f32 ^ in scratch     line  cp1₀  e1₀   cp2₀  cp1₁  e1₁   cp2₁
//! core:cp2: copy y.s[t/i] → y.i : {t:8/i} f32 ^               x.s₀  from 3 to 5, and x.s₁ from 6 to 8
//! ```
//!
//! With times, a value is there from the beginning of the line that makes it to the end of the last one that needs it, on each device by itself. So what a slow
//! message reads stays while later lines are computed.

use super::rounds::Rounds;
use moonlet::error::FilledError;
use moonlet::verify::Levels;
use moonlet::{SystemFile, Type};
use moonlet_cost::{Seconds, Times};
use serde::Serialize;
use std::collections::HashMap;

pub struct Memories {
    /// Those that the program fills, in the order of the topology.
    pub all: Vec<Memory>,
    /// For every line that is no loop, the step in which it is done.
    pub steps: Vec<usize>,
    /// For each of `all`, and each of the memories with this name.
    held: Vec<Vec<Vec<Held>>>,
    needs: Vec<Needs>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Memory {
    pub name: String,
    pub size: u64,
    /// How many devices have one together.
    pub devices: usize,
    /// The memory that it exchanges values with, and between them the GB/s as they are written in the topology. `None` for the default memory.
    pub from: Option<(String, Option<String>)>,
}

/// What is in all memories by one clock.
#[derive(Debug, PartialEq, Serialize)]
pub struct Fillings {
    /// For each of the memories, and each one with this name, a place in `each`.
    pub of: Vec<Vec<usize>>,
    /// Without those that are the same as another one.
    pub each: Vec<Filling>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Filling {
    /// When it changes, but for the end.
    pub at: Vec<f64>,
    /// From each of these times on.
    pub bytes: Vec<u64>,
    pub stays: Vec<Stay>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Stay {
    pub value: usize,
    /// It is only the part that a line reads, which counts besides the value.
    pub cut: bool,
    pub from: f64,
    pub to: f64,
    /// On all devices that share the memory and have it at this time.
    pub bytes: u64,
}

/// A value, or the part of one that a line reads.
struct Held {
    value: usize,
    cut: bool,
    /// The line that makes the value, or that reads the part.
    by: usize,
    /// The first step and the last one.
    steps: (usize, usize),
    /// The line `by` is in these steps. If lines overlap, the same value also has others, before and after them.
    whole: bool,
    /// Of the devices that share the memory, those that have it.
    devices: Vec<usize>,
    /// On one device.
    bytes: u64,
}

/// Until when a value is needed.
#[derive(Default)]
struct Needs {
    /// Also loops, which need what they read until they end.
    readers: Vec<usize>,
    /// The line of a loop and the round that yields it, which needs it until it ends.
    yielded: Vec<(usize, usize)>,
    returned: bool,
}

impl Memories {
    /// `None` if all values are in the default memory. `file` has one program without loops over layers, and `all` are its rounds.
    pub fn new(file: &SystemFile, all: &Rounds) -> Result<Option<Memories>, FilledError> {
        if all.values.iter().all(|v| v.value.ty.memory.is_none()) {
            return Ok(None);
        }
        let (filled, levels) = (file.filled(0)?, file.levels(0)?);
        let devices = levels.levels.iter().map(|l| l.count).product::<usize>();
        let lines: HashMap<_, _> = filled.lines().iter().map(|l| (&l.id, l)).collect();
        let steps: Vec<usize> = all.lines.iter().filter(|l| l.rounds.is_none()).map(|l| {
            let rounds: Vec<usize> = l.around.iter().map(|(_, n)| *n).collect();
            lines[&l.placed.at()].step(&rounds)
        }).collect();
        let done: HashMap<usize, usize> = steps.iter().enumerate().map(|(line, step)| (*step, line)).collect();
        let makers: HashMap<usize, usize> = all.lines.iter().enumerate().flat_map(|(k, l)| l.makes.iter().map(move |v| (*v, k))).collect();
        let held = |s: moonlet::verify::Stay, share: std::ops::Range<usize>| {
            let line = done[&s.by];
            // the same name is another value in every round, so the line that makes it says which one it is
            let value = all.find(&all.lines[line].around, &s.held.value)?;
            let by = if s.held.cut { line } else { makers[&value] };
            let ty = if s.held.cut { &all.lines[line].placed.instr.out.ty } else { &all.values[value].value.ty };
            Some(Held { value, cut: s.held.cut, by, steps: s.steps, whole: s.steps.0 <= s.by && s.by <= s.steps.1, devices: share.filter(|d| has(&levels, ty, *d)).collect(), bytes: s.held.each })
        };
        let (mut memories, mut each): (Vec<Memory>, Vec<Vec<Vec<Held>>>) = (vec![], vec![]);
        for device in 0..devices {
            for (k, (used, stays)) in filled.of(device).into_iter().zip(filled.stays(device)).enumerate() {
                let Some(line) = used.memory else { continue };
                if k == memories.len() {
                    let from = line.from.as_ref().map(|f| (f.memory.to_string(), f.bw.as_ref().map(|b| b.to_string())));
                    memories.push(Memory { name: line.name.to_string(), size: line.bytes(), devices: used.devices, from });
                    each.push(vec![]);
                }
                if device % used.devices == 0 {
                    each[k].push(stays.into_iter().filter_map(|s| held(s, device..device + used.devices)).collect());
                }
            }
        }
        Ok(Some(Memories { all: memories, steps, held: each, needs: Needs::of(file, all) }))
    }

    /// If only the order is known: every step takes the time 1.
    pub fn by_steps(&self) -> Fillings {
        self.fillings(self.steps.len() as f64, |h| vec![Stay { value: h.value, cut: h.cut, from: h.steps.0 as f64, to: h.steps.1 as f64 + 1.0, bytes: h.bytes.saturating_mul(h.devices.len() as u64) }])
    }

    pub fn by_times(&self, times: &Times, all: &Rounds) -> Fillings {
        let (spans, last) = (Spans::new(times, all), times.last());
        self.fillings(last, |h| {
            let mut stays: Vec<Stay> = vec![];
            for d in h.devices.iter().filter(|_| h.whole) {
                let (from, made) = spans.lines[h.by][*d];
                let to = if h.cut { made } else { self.needs[h.value].until(&spans, *d, last).fold(made, f64::max) };
                match stays.iter_mut().find(|s| (s.from, s.to) == (from, to)) {
                    Some(s) => s.bytes = s.bytes.saturating_add(h.bytes),
                    None => stays.push(Stay { value: h.value, cut: h.cut, from, to, bytes: h.bytes }),
                }
            }
            stays
        })
    }

    fn fillings(&self, end: f64, stays: impl Fn(&Held) -> Vec<Stay>) -> Fillings {
        let mut each: Vec<Filling> = vec![];
        let of = self.held.iter().map(|memory| memory.iter().map(|held| {
            let new = Filling::new(held.iter().flat_map(&stays).filter(|s| s.to > s.from).collect(), end);
            each.iter().position(|f| *f == new).unwrap_or_else(|| {
                each.push(new);
                each.len() - 1
            })
        }).collect()).collect();
        Fillings { of, each }
    }
}

impl Filling {
    /// `end`: when all is done.
    fn new(stays: Vec<Stay>, end: f64) -> Filling {
        let mut at: Vec<f64> = stays.iter().flat_map(|s| [s.from, s.to]).collect();
        at.sort_by(f64::total_cmp);
        at.dedup();
        let place = |t: f64| at.partition_point(|x| *x < t);
        let (mut comes, mut goes) = (vec![0u64; at.len()], vec![0u64; at.len()]);
        for s in &stays {
            let (from, to) = (place(s.from), place(s.to));
            comes[from] = comes[from].saturating_add(s.bytes);
            goes[to] = goes[to].saturating_add(s.bytes);
        }
        let mut now = 0u64;
        let bytes = comes.into_iter().zip(goes).map(|(comes, goes)| {
            now = now.saturating_sub(goes).saturating_add(comes);
            now
        });
        let mut bytes: Vec<u64> = bytes.collect();
        // a memory can be empty before all is done, but after the end it stays as it was
        if at.last().is_some_and(|t| *t >= end) {
            at.pop();
            bytes.pop();
        }
        Filling { at, bytes, stays }
    }
}

impl Needs {
    fn of(file: &SystemFile, all: &Rounds) -> Vec<Needs> {
        let mut needs: Vec<Needs> = all.values.iter().map(|_| Needs::default()).collect();
        for (k, l) in all.lines.iter().enumerate() {
            l.reads.iter().for_each(|v| needs[*v].readers.push(k));
            for (round, yielded) in l.rounds.iter().flat_map(|r| r.yields.iter().enumerate()) {
                yielded.iter().for_each(|v| needs[*v].yielded.push((k, round)));
            }
        }
        file.sections[0].returns.iter().filter_map(|v| all.find(&[], v)).for_each(|v| needs[v].returned = true);
        needs
    }

    /// `last`: when all is done.
    fn until(&self, spans: &Spans, device: usize, last: Seconds) -> impl Iterator<Item = Seconds> {
        let read = self.readers.iter().map(move |k| spans.lines[*k][device].1);
        read.chain(self.yielded.iter().map(move |r| spans.rounds[r][device])).chain(self.returned.then_some(last))
    }
}

/// When a device does a line, NaN if it does not.
struct Spans {
    /// Also of loops: from the first of their lines to the last.
    lines: Vec<Vec<(Seconds, Seconds)>>,
    /// When a round of a loop is over, which is not before those that began earlier (SPEC-PROVISIONAL 5).
    rounds: HashMap<(usize, usize), Vec<Seconds>>,
}

impl Spans {
    fn new(times: &Times, all: &Rounds) -> Spans {
        let mut lines: Vec<Vec<(Seconds, Seconds)>> = times.start.iter().zip(&times.end).map(|(a, b)| a.iter().copied().zip(b.iter().copied()).collect()).collect();
        let nobody = vec![(f64::NAN, f64::NAN); lines.first().map_or(0, Vec::len)];
        lines.resize(all.lines.len(), nobody);
        let mut rounds: HashMap<(usize, usize), Vec<Seconds>> = HashMap::new();
        for (k, l) in all.lines.iter().enumerate().filter(|(_, l)| l.rounds.is_none()) {
            let own = lines[k].clone();
            for (at, n) in &l.around {
                // `min` and `max` leave out NaN
                lines[*at].iter_mut().zip(&own).for_each(|(s, x)| *s = (s.0.min(x.0), s.1.max(x.1)));
                let round = rounds.entry((*at, *n)).or_insert_with(|| vec![f64::NAN; own.len()]);
                round.iter_mut().zip(&own).for_each(|(end, x)| *end = end.max(x.1));
            }
        }
        for (k, l) in all.lines.iter().enumerate() {
            for n in 1..l.rounds.as_ref().map_or(0, |r| r.numbers.count) {
                let before = rounds[&(k, n - 1)].clone();
                rounds.get_mut(&(k, n)).into_iter().flatten().zip(before).for_each(|(end, x)| *end = end.max(x));
            }
        }
        Spans { lines, rounds }
    }
}

fn has(levels: &Levels, ty: &Type, device: usize) -> bool {
    ty.owner.iter().all(|c| levels.place(&c.digit).is_some_and(|(step, count)| device / step % count == c.index))
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::System;
    use test_case::test_case;

    const TOP: &str = "topology
  level core device
  level chip = core × 2  noc bw=64
  memory dram of chip  dram size=1MiB
  memory scratch of core  scratchpad size=1KiB  from dram bw=32

program
";

    struct Seen {
        system: System,
        facts: Vec<moonlet_cost::Fact>,
    }

    impl Seen {
        fn of(text: &str) -> Seen {
            let system = System::parse("x", text).unwrap_or_else(|e| panic!("{e}"));
            let flat = SystemFile::from(system).unroll_layers().unwrap();
            let system = System::new(flat.topology.clone(), flat.sections[0].program.clone(), flat.sections[0].returns.clone());
            let facts = moonlet_cost::facts(&system).unwrap_or_else(|e| panic!("{e}"));
            Seen { system, facts }
        }

        fn rounds(&self) -> Rounds<'_> {
            Rounds::new(&self.system.program.instrs, &self.facts)
        }

        fn memories(&self) -> Option<Memories> {
            Memories::new(&SystemFile::from(self.system.clone()), &self.rounds()).unwrap()
        }

        /// `x.s₀`, or `x cut`: from when to when, in memory number `m`, the first or another one with its name.
        fn there(&self, f: &Fillings, m: usize, which: usize) -> Vec<(String, f64, f64)> {
            let all = self.rounds();
            let name = |v: usize| all.values[v].value.name.to_string() + &all.values[v].around.iter().map(|(_, n)| ["₀", "₁", "₂"][*n]).collect::<String>();
            f.each[f.of[m][which]].stays.iter().map(|s| (name(s.value) + if s.cut { " cut" } else { "" }, s.from, s.to)).collect()
        }

        /// By the names of the lines.
        fn times(&self, overlap: bool, seconds: impl Fn(&str) -> f64) -> Fillings {
            let seconds: Vec<_> = self.facts.iter().map(|f| seconds(&f.at)).collect();
            self.memories().unwrap().by_times(&Times::new(&self.facts, &seconds, overlap), &self.rounds())
        }
    }

    fn seen(program: &str) -> Seen {
        Seen::of(&format!("{TOP}{program}"))
    }

    #[test]
    fn only_the_default_memory() {
        assert!(seen("  core:ld1: load x ← ext → x : {t:8} f32 ^\n  return x\n").memories().is_none());
    }

    #[test]
    fn each_round_has_values_of_its_own() {
        let seen = seen("  core:ld1: load x ← ext → x : {t:6, h:16} f32 ^
  core:lp1: loop i:3 → y : {t:6, h:16} f32 ^  after(core:ld1)
    core:cp1: copy x[t/i, h] → x.s : {t:6/i, h:16} f32 ^ in scratch
    core:cp2: copy x.s[t/i, h] → x.i : {t:6/i, h:16} f32 ^  after(core:cp1)
    yield x.i
  return y
");
        let all = seen.memories().unwrap();
        let [dram, scratch] = &all.all[..] else { panic!("{:?}", all.all) };
        assert_eq!((dram.devices, scratch.devices, &scratch.from), (2, 1, &Some(("dram".to_string(), Some("32".to_string())))));
        let filled = all.by_steps();
        // both cores do the same
        assert_eq!(filled.of, [vec![0], vec![1, 1]]);
        assert_eq!(seen.there(&filled, 1, 1), [("x.s₀", 1.0, 3.0), ("x.s₁", 3.0, 5.0), ("x.s₂", 5.0, 7.0)].map(|(n, a, b)| (n.to_string(), a, b)));
        assert!(seen.there(&filled, 0, 0).contains(&("x cut".to_string(), 3.0, 4.0)));
    }

    /// A message of round 1 can be there while round 0 is computed, before the step in which it is made here.
    #[test]
    fn a_value_that_comes_early_is_that_of_its_own_round() {
        let seen = seen("  core:ld1: load x ← ext → x : {t:6, h:16/core} f32
  core:lp1: loop i:3 ahead=2 → y : {t:6, h:16} f32 ^  after(core:ld1)
    core:cp1: copy x[t/i, h/core] → x.s : {t:6/i, h:16/core} f32 in scratch
    core:cp2: copy x.s[t/i, h/core] → p : {t:6/i, h:16/core} f32  after(core:cp1)
    noc:g1: all_gather p group=core axis=h order=[0 1] → q : {t:6/i, h:16} f32 ^  after(core:cp2)
    noc:b1: broadcast q group=core root=0 → r : {t:6/i, h:16} f32 ^  after(noc:g1)
    core:e1: silu r[t/i, h] → s : {t:6/i, h:16} f32 ^  after(noc:b1)
    yield s
  return y
");
        let there = seen.there(&seen.memories().unwrap().by_steps(), 0, 0);
        let first = |name: &str| there.iter().filter(|s| s.0 == name).map(|s| s.1).fold(f64::INFINITY, f64::min);
        let lines = ["r₀", "r₁", "r₂"].map(first);
        assert!(lines.is_sorted() && lines[0] < lines[1], "{lines:?}");
    }

    const EARLY: &str = "  core:ld1: load x ← ext → x : {t:6, h:16} f32 ^
  core:lp1: loop i:3 → y : {t:6, h:16} f32 ^  after(core:ld1)
    core:e1: silu x[t/i, h] → a : {t:6/i, h:16} f32 ^
    core:e2: silu x[t/i, h] → b : {t:6/i, h:16} f32 ^  after(core:e1)
    yield a
  core:cp1: copy y[t, h] → y.s : {t:6, h:16} f32 ^ in scratch  after(core:lp1)
  return y
";

    /// If every line takes one second, one after the other, the seconds are the steps.
    #[test_case(include_str!("../../../moonlet/tests/corpus/memory/product.system.moonlet"); "a product")]
    #[test_case(include_str!("../../../moonlet/tests/corpus/memory/rounds.system.moonlet"); "rounds")]
    #[test_case(include_str!("../../../moonlet/tests/corpus/memory/two-memories.system.moonlet"); "three memories, and a loop in a loop")]
    #[test_case(include_str!("../../../moonlet/tests/corpus/memory/layers.system.moonlet"); "layers")]
    #[test_case(&format!("{TOP}{EARLY}"); "a round goes on after its result is made")]
    fn times_that_are_steps(text: &str) {
        let seen = Seen::of(text);
        let (steps, times) = (seen.memories().unwrap().by_steps(), seen.times(false, |_| 1.0));
        let filled = |f: &Fillings| f.each.iter().map(|f| (f.at.clone(), f.bytes.clone())).collect::<Vec<_>>();
        assert_eq!((&steps.of, filled(&steps)), (&times.of, filled(&times)));
    }

    /// Both cores have 64 of the 128 bytes of `x`. `y.s` is made and copied while `z` is on its way.
    const BESIDE: &str = "  core:ld1: load x ← ext → x : {t:4, h:8/core} f32
  noc:g1: all_gather x group=core axis=h order=[0 1] → z : {t:4, h:8} f32 ^  after(core:ld1)
  core:cp1: copy x[t, h/core] → x.s : {t:4, h:8/core} f32 in scratch  after(core:ld1)
  core:e1: silu x.s[t, h/core] → y.s : {t:4, h:8/core} f32 in scratch  after(core:cp1)
  core:cp2: copy y.s[t, h/core] → y : {t:4, h:8/core} f32  after(core:e1)
  core:e2: silu z[t, h] → w : {t:4, h:8} f32 ^  after(noc:g1)
  return y, w
";

    /// When, and how many bytes from then on.
    type Changes = Vec<(f64, u64)>;

    /// The message takes 10 seconds: `x` stays for so long, although its last line in the text is the copy.
    #[test_case(true => (vec![(0.0, 256 + 128), (4.0, 256 + 128 + 128), (10.0, 256 + 128 + 256)], vec![(0.0, 64), (1.0, 128), (4.0, 64), (6.0, 0)]); "overlapped")]
    #[test_case(false => (vec![(0.0, 256 + 128), (11.0, 256), (14.0, 256 + 128), (16.0, 256 + 128 + 256)], vec![(10.0, 64), (11.0, 128), (14.0, 64), (16.0, 0)]); "one line after the other")]
    fn while_a_message_is_on_its_way(overlap: bool) -> (Changes, Changes) {
        let f = seen(BESIDE).times(overlap, |at| match at { "core:ld1" => 0.0, "noc:g1" => 10.0, "core:cp1" => 1.0, "core:e1" => 3.0, "core:cp2" => 2.0, _ => 1.0 });
        let at = |m: usize| { let f = &f.each[f.of[m][0]]; f.at.iter().copied().zip(f.bytes.iter().copied()).collect() };
        (at(0), at(1))
    }

    /// Only core 0 computes `a`, so core 1 is done with its copy before. In the memory that they share, each has its part for its own time.
    #[test]
    fn devices_that_are_not_alike() {
        let seen = seen("  core:ld1: load x ← ext → x : {t:8} f32 ^
  core:e1: silu x[t] → a : {t:8} f32 @core:0  after(core:ld1)
  core:cp1: copy x[t] → x.s : {t:8} f32 ^ in scratch  after(core:ld1)
  core:cp2: copy x.s[t] → y : {t:8} f32 ^  after(core:cp1)
  return a, y
");
        let f = seen.times(true, |at| if at == "core:ld1" { 0.0 } else { 1.0 });
        let y = |f: &Filling| f.at.iter().copied().zip(f.bytes.iter().copied()).collect::<Vec<_>>();
        // x of both; a and x of both; then core 1 makes y, and needs x no more
        assert_eq!(y(&f.each[f.of[0][0]]), [(0.0, 96), (1.0, 96), (2.0, 96)]);
        assert_eq!([0, 1].map(|core| seen.there(&f, 1, core)), [vec![("x.s".to_string(), 1.0, 3.0)], vec![("x.s".to_string(), 0.0, 2.0)]]);
    }
}
