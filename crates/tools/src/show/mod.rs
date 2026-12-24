//! `moonlet show`: what the devices do, as tables for people. Nothing is computed.
//!
//! What a device does, and with whom, is from `moonlet split`. What is in the memories is from
//! [`Filled`](moonlet::verify::Filled), which counts as `moonlet check --memory` does.

mod all;
mod device;
mod fold;
mod row;

use crate::error::Error;
use moonlet::verify::{Filled, FilledLine, FilledLoop, Use};
use moonlet::{InstrRef, Layer, Name, SystemFile, ValueName};
use moonlet_split::{DeviceProgram, Files, DeviceLine, DeviceList, DEVICES, PROGRAM, SYSTEM};
use std::collections::{BTreeMap, HashMap};
use crate::text::{at, listed, named, size, spans, wrap};

/// How wide the tables are if nothing else is asked for.
pub const WIDTH: usize = 80;
/// So many values are named that are in a memory when it is fullest.
const NAMED: usize = 5;

/// A system and its device programs.
struct Shown {
    /// The file that was given.
    file: String,
    system: SystemFile,
    devices: Vec<DeviceLine>,
    programs: BTreeMap<Name, DeviceProgram>,
}

/// The tables for a system with its device programs: of one device, or of all together. At most `w` wide, if the names allow it. `file` is
/// for errors and the title.
pub fn run(file: &str, files: &Files, device: Option<usize>, w: usize) -> Result<String, Error> {
    let devices = DeviceList::parse(DEVICES, &files[DEVICES])?.devices;
    let mut programs = BTreeMap::new();
    for d in &devices {
        if !programs.contains_key(&d.program) {
            let file = format!("{}{PROGRAM}", d.program);
            programs.insert(d.program.clone(), DeviceProgram::parse(&file, &files[&file])?);
        }
    }
    let shown = Shown { file: file.to_string(), system: SystemFile::parse(SYSTEM, &files[SYSTEM])?, devices, programs };
    let lines = match device {
        Some(d) => shown.device(d, w),
        None => shown.all(w),
    };
    Ok(lines.map_err(|e| Error::file(file)(e))?.into_iter().map(|l| l + "\n").collect())
}

impl Shown {
    fn filled(&self, p: &DeviceProgram) -> Result<Filled<'_>, Error> {
        let section = p.section.as_ref().and_then(|n| self.system.section(n)).unwrap_or(0);
        Ok(self.system.filled(section)?)
    }
}

/// When the lines of a program are done. The key is the loops that a line is in and the line itself, the outermost first. That of a loop has all
/// lines in it.
struct Moments(HashMap<Vec<InstrRef>, Vec<FilledLine>>);

impl Moments {
    fn new(filled: &Filled) -> Moments {
        let mut all: HashMap<_, Vec<FilledLine>> = HashMap::new();
        for l in filled.lines() {
            let path: Vec<InstrRef> = l.loops.iter().map(|a| &a.id).chain([&l.id]).cloned().collect();
            for n in 1..=path.len() {
                all.entry(path[..n].to_vec()).or_default().push(l.clone());
            }
        }
        Moments(all)
    }

    /// The first step of a line, or of the lines in a loop.
    fn first(&self, path: &[InstrRef]) -> usize {
        self.0[path].iter().map(|l| l.first).min().expect("a loop has lines")
    }

    /// How many steps one round of a loop has.
    fn steps(&self, path: &[InstrRef]) -> usize {
        self.0[path][0].loops[path.len() - 1].steps
    }

    /// The steps with the bytes that are shown for a line, or for round `round` of a loop. They are in round 0 of the loops around it. If the rounds
    /// of one overlap, they are in all of them, because nothing overlaps yet when round 0 begins.
    fn shown(&self, path: &[InstrRef], round: Option<usize>) -> Vec<usize> {
        self.0[path].iter().flat_map(|l| {
            l.loops.iter().enumerate().fold(vec![l.first], |steps, (n, a)| {
                let rounds = match round {
                    Some(k) if n + 1 == path.len() => k..k + 1,
                    _ if n >= path.len() || a.rounds.ahead > 0 => 0..a.rounds.count,
                    _ => 0..1,
                };
                steps.iter().flat_map(|s| a.later[rounds.clone()].iter().map(move |n| s + n)).collect()
            })
        }).collect()
    }
}

/// `m1`, or `m1 in round 0 of i`. If two loops have a line `m1`, the loop is named too.
fn moment(filled: &Filled, step: usize) -> Option<String> {
    let (line, rounds) = filled.at(step)?;
    let several = filled.lines().iter().filter(|l| l.id == line.id).count() > 1;
    let of = |l: &FilledLoop| if several { format!("{} ({})", l.rounds.name, l.id.id) } else { l.rounds.name.to_string() };
    let rounds: Vec<String> = line.loops.iter().zip(rounds).map(|(l, k)| format!("{} of {}", l.rounds.first + k, of(l))).collect();
    Some(if rounds.is_empty() { line.id.id.to_string() } else { format!("{} in round {}", line.id.id, rounds.join(" and ")) })
}

/// `train  chip:1`: the program of the system, if it has a name, and where the device is.
fn name(d: &DeviceLine, p: &DeviceProgram) -> String {
    let program = p.section.iter().map(|n| n.to_string());
    program.chain(d.coords.iter().map(|c| c.to_string())).collect::<Vec<_>>().join(" ")
}

/// When most of a memory is used, and what is there.
fn fullest(u: &Use, filled: &Filled, w: usize) -> Vec<String> {
    let bytes = size(u.bytes.get(u.most).copied().unwrap_or(0));
    let at = moment(filled, u.most).filter(|_| !u.values.is_empty()).map_or(String::new(), |l| format!(", at {l}"));
    let head = match u.memory {
        None => format!("most held: {bytes}{at}"),
        Some(m) => {
            let of = if u.devices > 1 { format!(" for {} devices", u.devices) } else { String::new() };
            format!("most in {}: {bytes} of {}{of}{at}", m.name, size(m.bytes()))
        }
    };
    let all = alike(u);
    let mut words: Vec<String> = all.iter().take(NAMED).map(|(name, n, each)| if *n > 1 { format!("{name} {n}×{}", size(*each)) } else { format!("{name} {}", size(*each)) }).collect();
    if all.len() > NAMED {
        words.push(format!("and {} more", all[NAMED..].iter().map(|a| a.1).sum::<usize>()));
    }
    let head = if words.is_empty() { head } else { head + ":" };
    wrap("", head.split(' ').map(String::from).chain(listed(words)), 4, w)
}

/// The values in a memory, with those that differ only in their layer or their round as one: (name, how many, bytes of each).
fn alike(u: &Use) -> Vec<(String, usize, u64)> {
    type Key = (bool, ValueName, u64);
    // each with how many there are, and their layers
    let mut all: Vec<(Key, usize, Vec<usize>)> = vec![];
    let mut places: HashMap<Key, usize> = HashMap::new();
    for h in &u.values {
        let number = if let Some(Layer::Number(n)) = h.value.layer { Some(n) } else { None };
        let layer = h.value.layer.clone().filter(|_| number.is_none());
        let key = (h.cut, ValueName { layer, ..h.value.clone() }, h.bytes());
        let k = *places.entry(key.clone()).or_insert_with(|| {
            all.push((key, 0, vec![]));
            all.len() - 1
        });
        all[k].1 += 1;
        all[k].2.extend(number);
    }
    let mut out: Vec<_> = all.into_iter().map(|((cut, name, bytes), n, mut layers)| {
        layers.sort_unstable();
        layers.dedup();
        let numbers = spans(&layers).into_iter().map(|(a, b)| if a == b { a.to_string() } else { format!("{a}..{b}") }).collect::<Vec<_>>().join(",");
        let name = named(&name, &if layers.is_empty() { at(&name.layer, None) } else { format!("@{numbers}") });
        (if cut { format!("the part read of {name}") } else { name }, n, bytes)
    }).collect();
    out.sort_by_key(|(_, n, bytes)| std::cmp::Reverse(bytes.saturating_mul(*n as u64)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::verify::Held;

    /// Two loops can have lines with the same name, and the second begins after all rounds of the first.
    #[test]
    fn when_the_lines_of_loops_are_done() {
        let round = |lp: &str, x: &str, y: &str| format!("  chip:{lp}: loop i:3 → {y} : {{a:6}} f32 ^  after({x})\n    chip:e1: silu {}[a/i] → p : {{a:6/i}} f32 ^chip\n    chip:e2: silu p[a/i] → q : {{a:6/i}} f32 ^chip  after(chip:e1)\n    yield q\n", if lp == "lp1" { "x" } else { "y" });
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{a:6}} f32 ^\n{}{}  return z\n", round("lp1", "chip:ld1", "y"), round("lp2", "chip:lp1", "z"));
        let system = SystemFile::parse("x", &text).unwrap();
        let filled = system.filled(0).unwrap();
        let all = Moments::new(&filled);
        let path = |path: &[&str]| path.iter().map(|p| filled.lines().iter().flat_map(|l| l.loops.iter().map(|a| &a.id).chain([&l.id])).find(|r| r.to_string() == *p).unwrap().clone()).collect::<Vec<_>>();
        let of = |ids: &[&str]| all.first(&path(ids));
        assert_eq!((of(&["chip:ld1"]), of(&["chip:lp1"]), of(&["chip:lp2"]), of(&["chip:lp2", "chip:e2"])), (0, 1, 7, 8));
        assert_eq!((all.steps(&path(&["chip:lp2"])), all.shown(&path(&["chip:lp2"]), Some(2)), all.shown(&path(&["chip:lp2", "chip:e2"]), None)), (2, vec![11, 12], vec![8]));
        assert_eq!([0, 6, 8].map(|k| moment(&filled, k).unwrap()), ["ld1", "e2 in round 2 of i (lp1)", "e2 in round 0 of i (lp2)"]);
    }

    /// The order is e1₀ ag1₀ e1₁ ag1₁ e2₀ e1₂ ag1₂ e2₁ e2₂, after one load. A line shows the most of all its rounds.
    #[test]
    fn when_the_lines_of_rounds_that_overlap_are_done() {
        let text = "topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {a:6, h:2} f32 ^
  chip:lp1: loop i:3 ahead=1 → y : {a:6, h:2} f32 ^  after(chip:ld1)
    chip:e1: silu x[a/i, h/chip] → p : {a:6/i, h:2/chip} f32
    nvswitch:ag1: all_gather p group=chip axis=h order=[0 1] → q : {a:6/i, h:2} f32 ^chip  after(chip:e1)
    chip:e2: silu q[a/i, h] → r : {a:6/i, h:2} f32 ^chip  after(nvswitch:ag1)
    yield r
  return y
";
        let system = SystemFile::parse("x", text).unwrap();
        let filled = system.filled(0).unwrap();
        let all = Moments::new(&filled);
        let path = |id: usize| [filled.lines()[1].loops[0].id.clone(), filled.lines()[id].id.clone()];
        assert_eq!([1, 2, 3].map(|id| all.shown(&path(id), None)), [[1, 3, 6], [2, 4, 7], [5, 8, 9]]);
        assert_eq!([0, 1, 2].map(|k| all.shown(&path(1)[..1], Some(k))), [[1, 2, 5], [3, 4, 8], [6, 7, 9]]);
        assert_eq!([5, 6].map(|k| moment(&filled, k).unwrap()), ["e2 in round 0 of i", "e1 in round 2 of i"]);
    }

    /// All steps of the inner loop are in the round of the outer one.
    #[test]
    fn the_rounds_of_a_loop_with_a_loop_inside() {
        let system = SystemFile::parse("x", include_str!("../../../moonlet/tests/corpus/pieces/nested.system.moonlet")).unwrap();
        let filled = system.filled(0).unwrap();
        let m1 = filled.lines().iter().find(|l| l.id.to_string() == "core:m1").unwrap();
        let [outer, inner] = [0, 1].map(|n| m1.loops[..=n].iter().map(|l| l.id.clone()).collect::<Vec<_>>());
        let all = Moments::new(&filled);
        assert_eq!(all.shown(&outer, Some(1)), (3 + 11..3 + 22).collect::<Vec<_>>());
        assert_eq!(all.shown(&inner, Some(1)), [4]);
    }

    /// One layer can have a value of two rounds.
    #[test]
    fn values_with_one_name() {
        let held = |name: &str, layer: usize| Held { value: ValueName { layer: Some(Layer::Number(layer)), base: Name::new(name).unwrap(), suffix: vec![] }, cut: false, each: 8, devices: 1 };
        let u = Use { memory: None, devices: 1, bytes: vec![32], most: 0, values: vec![held("q", 3), held("q", 4), held("q", 3), held("r", 1)] };
        assert_eq!(alike(&u), [("q@3..4".to_string(), 3, 8), ("r@1".to_string(), 1, 8)]);
    }
}
