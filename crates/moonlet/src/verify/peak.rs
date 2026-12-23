//! Whether the values that exist at one moment fit into every memory (ME4).
//!
//! The lines are followed in the order of the text, without loops: what a program with loops needs is by definition what the same
//! program needs when they are written out ([`crate::unroll`]). SPEC 3.10 says what is counted.

use super::{Levels, Rule, SystemFinding};
use crate::memory::{FilledBy, Piece};
use crate::system::Part;
use crate::topology::{MemoryLine, Topology};
use crate::types::{Axis, Coord, Digit, InstrId, InstrRef, Name, Type, ValueName};
use crate::unroll;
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

/// The peak of every memory that the program fills. The program has no other violations, and its first line is `first`.
pub(super) fn peaks(t: &Topology, part: Part, levels: &Levels, first: usize) -> Result<Vec<Peak>, Box<SystemFinding>> {
    let bad = |line, at, detail| Box::new(SystemFinding { rule: Rule::ME4, line, at, detail });
    let start = first + part.program.splits.len();
    let flat = unroll::flat(levels.leaf.as_str(), part.program, part.returns);
    let flat = flat.map_err(|e| bad(first - 1, None, format!("what the memories need cannot be counted: {e}")))?;
    let (at, lines): (Vec<_>, Vec<_>) = flat.lines.into_iter().unzip();
    let named = |i: usize, id: &InstrId| InstrRef { section: None, binary: lines[i].binary.clone(), id: id.clone() };
    let there = |i: usize| (start + at[i].line, named(i, &at[i].id));

    let mut owners: Vec<&[Coord]> = vec![];
    let mut spans: Vec<Span> = vec![];
    let mut made: HashMap<&ValueName, (usize, &Type)> = HashMap::new();
    for (i, ins) in lines.iter().map(|p| &p.instr).enumerate() {
        let room = |v: &ValueName, ty: &Type, axes: &[(&Axis, &[Digit])]| {
            let memory = t.memories.iter().position(|m| ty.memory.as_ref().map_or(m.from.is_none(), |n| *n == m.name));
            let fits = memory.ok_or("there is no such memory".to_string()).and_then(|m| Ok((m, room(&t.memories[m], ty, axes, levels)?)));
            fits.map_err(|why| {
                let (line, at) = there(i);
                bad(line, Some(at), format!("the bytes of {v} : {ty} cannot be counted: {why}"))
            })
        };
        let owner = owners.iter().position(|o| *o == ins.out.ty.owner).unwrap_or(owners.len());
        if owner == owners.len() {
            owners.push(&ins.out.ty.owner);
        }
        for v in ins.op.inputs() {
            if let Some((k, _)) = made.get(v) {
                spans[*k].to = i;
            }
        }
        for x in ins.op.written_axes() {
            let Some((_, ty)) = made.get(&x.value) else { continue };
            let read = |a: &Axis| x.axes.iter().find(|r| r.name == a.name).map(|r| &r.split[..]);
            let axes: Vec<_> = ty.axes.iter().map(|a| (a, read(a).unwrap_or(&a.split))).collect();
            if axes.iter().any(|(a, split)| a.split != *split) {
                let (memory, each) = room(&x.value, ty, &axes)?;
                spans.push(Span { value: &x.value, cut: true, from: i, to: i, each, memory, owner });
            }
        }
        for o in ins.outs() {
            let axes: Vec<_> = o.ty.axes.iter().map(|a| (a, &a.split[..])).collect();
            let (memory, each) = room(&o.name, &o.ty, &axes)?;
            made.insert(&o.name, (spans.len(), &o.ty));
            spans.push(Span { value: &o.name, cut: false, from: i, to: i, each, memory, owner });
        }
    }
    if let Some((k, _)) = flat.returns.as_ref().and_then(|r| made.get(r)) {
        spans[*k].to = lines.len() - 1;
    }

    let mut all = vec![];
    for (m, memory) in t.memories.iter().enumerate().filter(|(_, m)| m.kind.filled_by() == FilledBy::Program) {
        let here: Vec<&Span> = spans.iter().filter(|s| s.memory == m).collect();
        let sharing = sharing(levels, &memory.of, &owners);
        let alike = sharing.len() == 1;
        // the first of the memories that need most, at the first line
        let mut most: Option<(u64, usize, Vec<usize>, usize)> = None;
        for (devices, k) in sharing {
            let (i, bytes) = highest(&here, &devices, lines.len());
            if most.as_ref().is_none_or(|(b, _, _, o)| (bytes, *o) > (*b, k)) {
                most = Some((bytes, i, devices, k));
            }
        }
        let Some((bytes, i, devices, k)) = most.filter(|_| !lines.is_empty()) else { continue };
        let held = here.iter().filter(|s| s.from <= i && i <= s.to && devices[s.owner] > 0);
        let mut values: Vec<Held> = held.map(|s| Held { value: s.value.clone(), cut: s.cut, each: s.each, devices: devices[s.owner] }).collect();
        values.sort_by_key(|h| std::cmp::Reverse(h.bytes()));
        let (line, at) = there(i);
        let of = if alike { vec![] } else { coords(levels, &memory.of, k) };
        all.push(Peak { memory: memory.name.clone(), size: memory.bytes(), bytes, line, at, round: named(i, &lines[i].instr.id), of, values });
    }
    Ok(all)
}

/// The bytes that one device needs for the cells that these splits of the axes leave to it.
fn room(m: &MemoryLine, ty: &Type, axes: &[(&Axis, &[Digit])], levels: &Levels) -> Result<u64, String> {
    let mut piece = Piece { axes: vec![], elem: &ty.elem };
    for (a, split) in axes {
        let cells = a.size.most().ok_or_else(|| format!("axis {} has no size, or too large a one", a.name))?;
        let parts = levels.product(*split).ok_or_else(|| format!("axis {} is split over what the topology does not have", a.name))?;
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

    #[test]
    fn a_loop_that_cannot_be_written_out() {
        let r = checked("  core:ld1: load x ← ext → x : {h:4} f32 ^\n  core:lp1: loop l:2 carry a=x → y : {h:4} f32 ^  after(core:ld1)\n    core:e1: silu a[h] → b@l : {h:4} f32 ^\n    yield b@l\n  return y\n");
        let [f] = &r.violations[..] else { panic!("{:?}", r.violations) };
        assert_eq!((f.rule, f.line, r.peaks.len()), (Rule::ME4, 9, 0));
        assert!(f.detail.starts_with("what the memories need cannot be counted: without loops, several instructions would have the name core:e1;"), "{}", f.detail);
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
