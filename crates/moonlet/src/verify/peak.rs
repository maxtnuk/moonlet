//! Whether the values that exist at one moment fit into every memory (ME4).
//!
//! The lines are followed as they are done: loops over layers are written out before ([`crate::unroll`]), and the rounds of every other
//! loop are gone through one after the other. SPEC 3.10 says what is counted.

use super::{Levels, Rule, SystemFinding};
use crate::memory::{FilledBy, Piece};
use crate::ops::Kind;
use crate::system::{in_block, Part, Placed};
use crate::topology::{MemoryLine, Topology};
use crate::types::{Axis, Body, Carry, Coord, Digit, InstrRef, Name, Rounds, Type, Value, ValueName};
use crate::unroll::{self, Flat, Origin};
use std::collections::{BTreeMap, HashMap};
use std::fmt;

/// The first moment at which most of a memory is used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Peak {
    pub memory: Name,
    /// The size of the memory in bytes.
    pub size: u64,
    /// What is used of it. `u64::MAX` if that is too much to count.
    pub bytes: u64,
    /// The line of the text during which it is used.
    pub line: usize,
    /// The instruction on that line.
    pub at: InstrRef,
    /// The same with the number of the round in its name, if it is in a loop: `core:e1@0` for `core:e1@l`.
    pub round: InstrRef,
    /// Which of the memories with this name it is, if they do not all need the same.
    pub of: Vec<Coord>,
    /// What is there, the largest first.
    pub values: Vec<Held>,
}

/// Something in a memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Held {
    pub value: ValueName,
    /// It is not the value, but the part of it that the line reads.
    pub cut: bool,
    /// The bytes on one device.
    pub each: u64,
    /// How many of the devices that share the memory have one.
    pub devices: usize,
}

impl Held {
    /// The bytes on all devices that share the memory.
    pub fn bytes(&self) -> u64 {
        self.each.saturating_mul(self.devices as u64)
    }
}

impl fmt::Display for Held {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}{} ", if self.cut { "the part read of " } else { "" }, self.value)?;
        if self.devices > 1 {
            write!(f, "{} × ", self.devices)?;
        }
        f.write_str(&bytes(self.each))
    }
}

/// Exact, and in KiB where that needs no fraction.
fn bytes(n: u64) -> String {
    if n > 0 && n.is_multiple_of(1024) { format!("{} KiB", n / 1024) } else { format!("{n} bytes") }
}

impl Peak {
    /// ME4.
    pub(super) fn too_much(&self) -> Option<SystemFinding> {
        /// How many values a message names.
        const NAMED: usize = 4;
        if self.bytes <= self.size {
            return None;
        }
        let of: String = self.of.iter().map(|c| format!(" {c}")).collect();
        let named: Vec<String> = self.values.iter().take(NAMED).map(Held::to_string).collect();
        let more = self.values.len().checked_sub(NAMED + 1).map_or(String::new(), |n| {
            let rest = self.values[NAMED..].iter().fold(0u64, |a, v| a.saturating_add(v.bytes()));
            format!(", and {} more with {}", n + 1, bytes(rest))
        });
        let line = if self.round == self.at { "this line".to_string() } else { self.round.to_string() };
        let detail = format!("{}{of} holds {}, but {line} needs {} there: {}{more}; only values are counted", self.memory, bytes(self.size), bytes(self.bytes), named.join(", "));
        Some(SystemFinding { rule: Rule::ME4, line: self.line, at: Some(self.at.clone()), detail })
    }
}

/// A value, or a part of one, from the line that makes it to the last one that needs it.
struct Span<'a> {
    value: &'a ValueName,
    cut: bool,
    from: usize,
    to: usize,
    /// The bytes on one device.
    each: u64,
    /// The memory, as its place among the lines of the topology.
    memory: usize,
    /// The devices that have it, as a place in the list of all owners.
    owner: usize,
}

/// A line that is done, once for every round.
#[derive(Clone, Copy)]
struct Step<'a> {
    /// The line of the text, counted from 0 at the first instruction, and what stands there.
    line: usize,
    text: &'a Placed,
    /// The same with the number of the round in its name.
    round: &'a Placed,
}

/// More steps than this are not counted, so that a check does not take long.
const MOST: usize = 1_000_000;

/// Goes through the lines as they are done, and keeps what is there from when to when.
struct Walk<'a> {
    topology: &'a Topology,
    levels: &'a Levels,
    /// The line of the first instruction.
    start: usize,
    /// The loops around the lines.
    loops: Vec<&'a Rounds>,
    steps: Vec<Step<'a>>,
    owners: Vec<&'a [Coord]>,
    spans: Vec<Span<'a>>,
    /// What the names mean now: the place in `spans`, and the type.
    made: HashMap<&'a ValueName, (usize, &'a Type)>,
}

type Failed = Box<SystemFinding>;

impl<'a> Walk<'a> {
    fn bad(&self, s: Step, detail: String) -> Failed {
        Box::new(SystemFinding { rule: Rule::ME4, line: self.start + s.line, at: Some(named(s.text)), detail })
    }

    /// The memory of a value and its bytes there, with these splits of its axes.
    fn room(&self, s: Step, v: &ValueName, ty: &Type, axes: &[(&Axis, &[Digit])]) -> Result<(usize, u64), Failed> {
        let count = |d: &Digit| match self.loops.iter().find(|r| r.name == d.level) {
            Some(r) => Some(r.count),
            None => self.levels.count(d),
        };
        let memory = self.topology.memories.iter().position(|m| ty.memory.as_ref().map_or(m.from.is_none(), |n| *n == m.name));
        let fits = memory.ok_or("there is no such memory".to_string()).and_then(|m| Ok((m, room(&self.topology.memories[m], ty, axes, &count)?)));
        fits.map_err(|why| self.bad(s, format!("the bytes of {v} : {ty} cannot be counted: {why}")))
    }

    fn owner(&mut self, of: &'a [Coord]) -> usize {
        self.owners.iter().position(|o| *o == of).unwrap_or_else(|| {
            self.owners.push(of);
            self.owners.len() - 1
        })
    }

    /// A value is there from step `i` on.
    fn make(&mut self, s: Step, i: usize, o: &'a Value) -> Result<usize, Failed> {
        let axes: Vec<_> = o.ty.axes.iter().map(|a| (a, &a.split[..])).collect();
        let (memory, each) = self.room(s, &o.name, &o.ty, &axes)?;
        let owner = self.owner(&o.ty.owner);
        self.spans.push(Span { value: &o.name, cut: false, from: i, to: i, each, memory, owner });
        Ok(self.spans.len() - 1)
    }

    /// These values are still there at the last step so far.
    fn keep(&mut self, all: impl IntoIterator<Item = usize>) {
        let now = self.steps.len() - 1;
        all.into_iter().for_each(|k| self.spans[k].to = now);
    }

    fn line(&mut self, s: Step<'a>) -> Result<(), Failed> {
        let ins = &s.round.instr;
        if let (Kind::Loop { rounds, carry }, Some(body)) = (ins.op.kind(), ins.bodies.first()) {
            return self.rounds(s, rounds, carry, body);
        }
        if self.steps.len() == MOST {
            return Err(self.bad(s, format!("what the memories need cannot be counted: with all rounds of its loops, the program does more than {MOST} lines")));
        }
        let i = self.steps.len();
        self.steps.push(s);
        let read: Vec<usize> = ins.op.inputs().into_iter().filter_map(|v| self.made.get(v)).map(|(k, _)| *k).collect();
        self.keep(read);
        for x in ins.op.written_axes() {
            let Some((_, ty)) = self.made.get(&x.value).copied() else { continue };
            let read = |a: &Axis| x.axes.iter().find(|r| r.name == a.name).map(|r| &r.split[..]);
            let axes: Vec<_> = ty.axes.iter().map(|a| (a, read(a).unwrap_or(&a.split))).collect();
            if axes.iter().any(|(a, split)| a.split != *split) {
                let (memory, each) = self.room(s, &x.value, ty, &axes)?;
                let owner = self.owner(&ins.out.ty.owner);
                self.spans.push(Span { value: &x.value, cut: true, from: i, to: i, each, memory, owner });
            }
        }
        for o in ins.outs() {
            let k = self.make(s, i, o)?;
            self.made.insert(&o.name, (k, &o.ty));
        }
        Ok(())
    }

    /// All rounds of the loop on the line `s`.
    fn rounds(&mut self, s: Step<'a>, rounds: &'a Rounds, carry: &'a [Carry], body: &'a Body) -> Result<(), Failed> {
        // what is put together out of the rounds has its place from the first line on
        let first = self.steps.len();
        let joined: Vec<&'a Value> = s.round.instr.outs().skip(carry.len()).collect();
        let places = joined.iter().map(|o| self.make(s, first, o)).collect::<Result<Vec<_>, _>>()?;
        let around: Vec<usize> = body.reads(carry).into_iter().filter_map(|v| self.made.get(v)).map(|(k, _)| *k).collect();

        let texts = s.text.instr.bodies.first().map_or(&[][..], |b| &b.lines);
        let mut at = s.line + 1;
        let lines: Vec<Step> = in_block(s.text.binary.as_str(), texts).into_iter().map(|k| {
            let step = Step { line: at, text: &texts[k], round: &body.lines[k] };
            at += texts[k].instr.height();
            step
        }).collect();

        self.loops.push(rounds);
        let mut now: Vec<_> = carry.iter().filter_map(|c| self.made.get(&c.first).copied()).collect();
        for _ in 0..rounds.count {
            self.made.extend(carry.iter().map(|c| &c.name).zip(now));
            lines.iter().try_for_each(|l| self.line(*l))?;
            now = body.yields.iter().filter_map(|v| self.made.get(v).copied()).collect();
            // what is yielded is read at the end of the round
            self.keep(now.iter().map(|(k, _)| *k).collect::<Vec<_>>());
        }
        self.loops.pop();
        self.keep(around.into_iter().chain(places.iter().copied()));
        let carried = s.round.instr.outs().take(carry.len()).zip(now).map(|(o, (k, _))| (&o.name, (k, &o.ty)));
        self.made.extend(carried.chain(joined.into_iter().zip(places).map(|(o, k)| (&o.name, (k, &o.ty)))));
        Ok(())
    }
}

fn named(p: &Placed) -> InstrRef {
    InstrRef { section: None, binary: p.binary.clone(), id: p.instr.id.clone() }
}

/// The peak of every memory that the program fills. The program has no other violations, and its first line is `first`.
pub(super) fn peaks(t: &Topology, part: Part, levels: &Levels, first: usize) -> Result<Vec<Peak>, Failed> {
    let leaf = levels.leaf.as_str();
    // loops over layers that cannot be written out are gone through as they are
    let flat = unroll::flat(leaf, part.program, part.returns).unwrap_or_else(|_| {
        let all = &part.program.instrs;
        let mut line = 0;
        let lines = in_block(leaf, all).into_iter().map(|k| {
            let at = Origin { line, of: &all[k] };
            line += all[k].instr.height();
            (at, all[k].clone())
        });
        Flat { lines: lines.collect(), returns: part.returns.cloned() }
    });
    let start = first + part.program.splits.len();
    let mut w = Walk { topology: t, levels, start, loops: vec![], steps: vec![], owners: vec![], spans: vec![], made: HashMap::new() };
    flat.lines.iter().try_for_each(|(at, p)| w.line(Step { line: at.line, text: at.of, round: p }))?;
    if let Some((k, _)) = flat.returns.as_ref().and_then(|r| w.made.get(r)).copied() {
        w.keep([k]);
    }
    let Walk { steps, owners, spans, .. } = w;

    let mut all = vec![];
    for (m, memory) in t.memories.iter().enumerate().filter(|(_, m)| m.kind.filled_by() == FilledBy::Program) {
        let here: Vec<&Span> = spans.iter().filter(|s| s.memory == m).collect();
        let sharing = sharing(levels, &memory.of, &owners);
        let alike = sharing.len() == 1;
        // the first of the memories that need most, at the first line
        let mut most: Option<(u64, usize, Vec<usize>, usize)> = None;
        for (devices, k) in sharing {
            let (i, bytes) = highest(&here, &devices, steps.len());
            if most.as_ref().is_none_or(|(b, _, _, o)| (bytes, *o) > (*b, k)) {
                most = Some((bytes, i, devices, k));
            }
        }
        let Some((bytes, i, devices, k)) = most.filter(|_| !steps.is_empty()) else { continue };
        let held = here.iter().filter(|s| s.from <= i && i <= s.to && devices[s.owner] > 0);
        let mut values: Vec<Held> = held.map(|s| Held { value: s.value.clone(), cut: s.cut, each: s.each, devices: devices[s.owner] }).collect();
        values.sort_by_key(|h| std::cmp::Reverse(h.bytes()));
        let of = if alike { vec![] } else { coords(levels, &memory.of, k) };
        all.push(Peak { memory: memory.name.clone(), size: memory.bytes(), bytes, line: start + steps[i].line, at: named(steps[i].text), round: named(steps[i].round), of, values });
    }
    Ok(all)
}

/// The bytes that one device needs for the cells that these splits of the axes leave to it.
fn room(m: &MemoryLine, ty: &Type, axes: &[(&Axis, &[Digit])], count: &dyn Fn(&Digit) -> Option<usize>) -> Result<u64, String> {
    let mut piece = Piece { axes: vec![], elem: &ty.elem };
    for (a, split) in axes {
        let cells = a.size.most().ok_or_else(|| format!("axis {} has no size, or too large a one", a.name))?;
        let parts = split.iter().try_fold(1usize, |n, d| n.checked_mul(count(d)?)).ok_or_else(|| format!("axis {} is split over what the topology does not have", a.name))?;
        piece.axes.push((&a.name, cells.div_ceil(parts) as u64));
    }
    m.kind.room(m, &piece).map_err(|e| e.to_string())
}

/// The first line during which most is there, and how many bytes. `devices` says how many devices with these owners share the memory.
fn highest(all: &[&Span], devices: &[usize], lines: usize) -> (usize, u64) {
    // no sum of u64 is too large for it
    let (mut comes, mut goes) = (vec![0u128; lines], vec![0u128; lines]);
    for s in all {
        let bytes = s.each as u128 * devices[s.owner] as u128;
        comes[s.from] += bytes;
        goes[s.to] += bytes;
    }
    let (mut now, mut most) = (0, (0, 0));
    for i in 0..lines {
        now += comes[i];
        if now > most.1 {
            most = (i, now);
        }
        now -= goes[i];
    }
    (most.0, most.1.min(u64::MAX as u128) as u64)
}

/// How many devices share one memory `of` this level.
fn share(levels: &Levels, of: &Name) -> usize {
    // the outermost level is only the name of all devices together
    let inside = levels.levels.iter().position(|l| l.name == *of).map_or(0, |at| at + 1);
    levels.levels[inside..].iter().map(|l| l.count).product()
}

/// The memories `of` a level, one for each way in which the devices that share it can have values: for each of the `owners` how many
/// of them hold such a value, and the number of the first memory where it is so.
fn sharing(levels: &Levels, of: &Name, owners: &[&[Coord]]) -> Vec<(Vec<usize>, usize)> {
    let (n, share) = (levels.levels.iter().map(|l| l.count).product::<usize>(), share(levels, of));
    if owners.iter().all(|o| o.is_empty()) {
        return vec![(vec![share; owners.len()], 0)];
    }
    let holds = |d: usize, o: &[Coord]| o.iter().all(|c| levels.place(&c.digit).is_some_and(|(step, count)| d / step % count == c.index));
    let mut all = BTreeMap::new();
    for k in 0..n / share {
        let devices: Vec<usize> = owners.iter().map(|o| (k * share..(k + 1) * share).filter(|d| holds(*d, o)).count()).collect();
        all.entry(devices).or_insert(k);
    }
    all.into_iter().collect()
}

/// The coordinates of memory number `k` of a level.
fn coords(levels: &Levels, of: &Name, k: usize) -> Vec<Coord> {
    let first = k * share(levels, of);
    let inside = levels.levels.iter().position(|l| l.name == *of).map_or(0, |at| at + 1);
    let digit = |l: &super::Level| {
        let digit = Digit { level: l.name.clone(), part: None };
        let (step, count) = levels.place(&digit)?;
        Some(Coord { digit, index: first / step % count })
    };
    levels.levels[..inside].iter().filter_map(digit).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::{verify_file, SystemReport};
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
        verify_file(&SystemFile::parse("x", &format!("{TOP}{program}")).unwrap_or_else(|e| panic!("{e}"))).unwrap()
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
        assert_eq!(shown(program), ["dram 512 x 2 × 256 bytes", "l2 chip:1 512 x.l2 2 × 256 bytes", "l1 chip:1 core:0 300 x.l1 300 bytes"]);
    }

    #[test]
    fn without_owners_all_memories_are_alike() {
        let program = "  core:ld1: load x ← ext → x : {h:64} f32 ^\n  core:cp1: copy x[h/core] → x.l2 : {h:64/core} f32 ^chip in l2  after(core:ld1)\n  return x\n";
        // the part that the copy reads is counted once more
        assert_eq!(shown(program), ["dram 1536 x 4 × 256 bytes, the part read of x 4 × 128 bytes", "l2 256 x.l2 2 × 128 bytes", "l1 0 "]);
    }

    #[test_case("h:256" => Vec::<String>::new(); "just as much as there is")]
    #[test_case("h:260" => vec!["l2 holds 2 KiB, but this line needs 2080 bytes there: x.l2 2 × 1040 bytes; only values are counted".to_string()]; "a little more")]
    #[test_case("h:..300" => vec!["l2 holds 2 KiB, but this line needs 2400 bytes there: x.l2 2 × 1200 bytes; only values are counted".to_string()]; "a bound counts as the size")]
    #[test_case("h" => vec!["the bytes of x : {h} f32 ^ cannot be counted: axis h has no size, or too large a one".to_string()]; "no size")]
    fn the_size_of_a_memory(axis: &str) -> Vec<String> {
        let r = checked(&format!("  core:ld1: load x ← ext → x : {{{axis}}} f32 ^\n  core:cp1: copy x[h] → x.l2 : {{{axis}}} f32 ^ in l2  after(core:ld1)\n  return x\n"));
        assert!(r.violations.iter().all(|v| v.rule == Rule::ME4));
        r.violations.into_iter().map(|v| v.detail).collect()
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
      core:cp1@l: copy a[h/i] → p : {h:64/i} f32 ^core ^chip in l2
      core:cp2: copy p[h/i] → q : {h:64/i} f32 ^core ^chip  after(core:cp1@l)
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
    core:lp2: loop j:2 → p : {h:64/i} f32 ^core ^chip
      core:e1: silu x[h/(i·j)] → q : {h:64/(i·j)} f32 ^core ^chip
      yield q
    core:cp1: copy p[h/i] → r : {h:64/i} f32 ^core ^chip in l2  after(core:lp2)
    core:cp2: copy r[h/i] → s : {h:64/i} f32 ^core ^chip  after(core:cp1)
    yield s
  core:lp3: loop i:4 → z : {h:64} f32 ^  after(core:lp1)
    core:cp3: copy y[h/i] → t : {h:64/i} f32 ^core ^chip in l2
    core:cp4: copy t[h/i] → u : {h:64/i} f32 ^core ^chip in l1  after(core:cp3)
    core:cp5: copy u[h/i] → w : {h:64/i} f32 ^core ^chip in l2  after(core:cp4)
    core:cp6: copy w[h/i] → v : {h:64/i} f32 ^core ^chip  after(core:cp5)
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
        assert_eq!(shown(send), ["dram 1024 x 2 × 256 bytes, y 2 × 256 bytes", "l2 chip:1 256 y.l2 2 × 128 bytes", "l1 chip:1 core:0 200 y.l1 200 bytes"]);
        let of_chip = |text: &str| verify_file(&SystemFile::parse("x", &format!("{TOP}{text}").replace("dram of node", "dram of chip")).unwrap()).unwrap().peaks[0].clone();
        let most = of_chip(send);
        assert_eq!((most.bytes, most.of[0].to_string()), (768, "chip:1".to_string()));
        assert_eq!(most.values.iter().map(|v| v.to_string()).collect::<Vec<_>>(), ["y 2 × 256 bytes", "the part read of y 2 × 128 bytes"]);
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
  split core = core⟨3⟩ × core⟨2⟩
  core:ld1: load x ← ext → x : {h:64} f32 ^core⟨2⟩ @core⟨3⟩:2
  return x
";
        let r = verify_file(&SystemFile::parse("x", text).unwrap()).unwrap();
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
        assert!(peak(4).too_much().unwrap().detail.ends_with("there: v4 4 KiB, v3 3 KiB, v2 2 KiB, v1 1 KiB; only values are counted"));
        assert!(peak(6).too_much().unwrap().detail.ends_with("v3 3 KiB, and 2 more with 3 KiB; only values are counted"));
        assert_eq!(Peak { bytes: 1024, ..peak(4) }.too_much(), None);
    }

    #[test]
    fn too_much_to_count_is_not_little() {
        let name = "x".parse().unwrap();
        let span = |from, to| Span { value: &name, cut: false, from, to, each: u64::MAX, memory: 0, owner: 0 };
        let (a, b) = (span(0, 1), span(1, 2));
        assert_eq!(highest(&[&a, &b], &[2], 3), (1, u64::MAX));
        assert_eq!(highest(&[&a, &b], &[0], 3), (0, 0));
    }
}
