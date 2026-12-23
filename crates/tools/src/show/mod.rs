//! `moonlet show`: what the devices do, as tables for people. Nothing is computed.
//!
//! What a device does, and with whom, is from `moonlet split`. What is in the memories is from
//! [`Filled`](moonlet::verify::Filled), which counts as `moonlet check --memory` does.

mod all;
mod device;
mod fold;
mod row;
pub mod text;

use crate::error::Error;
use moonlet::verify::{Filled, FilledLoop, Use};
use moonlet::{InstrRef, Layer, Name, SystemFile, ValueName};
use moonlet_device::read_folder;
use moonlet_split::{DeviceProgram, PlanLine, RunPlan, PLAN, PROGRAM, SYSTEM};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use text::{at, listed, named, size, spans, wrap};

/// How wide the tables are if nothing else is asked for.
pub const WIDTH: usize = 80;
/// So many values are named that are in a memory when it is fullest.
const NAMED: usize = 5;

/// A system and its device programs.
struct Plan {
    /// The file that was given.
    file: String,
    system: SystemFile,
    devices: Vec<PlanLine>,
    programs: BTreeMap<Name, DeviceProgram>,
}

/// The tables for a system file, or a folder of `moonlet split`: of one device, or of all together. At most `w` wide, if the names allow it.
pub fn run(file: &str, device: Option<usize>, w: usize) -> Result<String, Error> {
    let files = if Path::new(file).is_dir() {
        let files = read_folder(file)?;
        moonlet_split::join(&files).map_err(Error::file(file))?;
        files
    } else {
        moonlet_split::split(&crate::read(Path::new(file))?).map_err(Error::file(file))?
    };
    let devices = RunPlan::parse(PLAN, &files[PLAN])?.devices;
    let mut programs = BTreeMap::new();
    for d in &devices {
        if !programs.contains_key(&d.program) {
            let file = format!("{}{PROGRAM}", d.program);
            programs.insert(d.program.clone(), DeviceProgram::parse(&file, &files[&file])?);
        }
    }
    let plan = Plan { file: file.to_string(), system: SystemFile::parse(SYSTEM, &files[SYSTEM])?, devices, programs };
    let lines = match device {
        Some(d) => device::show(&plan, d, w),
        None => all::show(&plan, w),
    };
    Ok(lines.map_err(|e| Error::file(file)(e))?.into_iter().map(|l| l + "\n").collect())
}

impl Plan {
    fn filled(&self, p: &DeviceProgram) -> Result<Filled<'_>, Error> {
        let section = p.section.as_ref().and_then(|n| self.system.section(n)).unwrap_or(0);
        Ok(self.system.filled(section)?)
    }

}

/// When the lines of a program are done: the loops that a line is in and the line itself, the outermost first, with the step at which it
/// begins and how many steps it has, or one round of it if it is a loop.
struct Moments(HashMap<Vec<InstrRef>, (usize, usize)>);

impl Moments {
    fn new(filled: &Filled) -> Moments {
        let mut all = HashMap::new();
        for l in filled.lines() {
            let mut path = vec![];
            for a in &l.loops {
                path.push(a.id.clone());
                all.entry(path.clone()).or_insert((l.first, a.steps));
            }
            path.push(l.id.clone());
            all.insert(path, (l.first, 1));
        }
        Moments(all)
    }

    fn of(&self, path: &[InstrRef]) -> (usize, usize) {
        self.0[path]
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
fn name(d: &PlanLine, p: &DeviceProgram) -> String {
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

/// The values in a memory, with those that differ only in their layer as one: (name, how many, bytes of each).
fn alike(u: &Use) -> Vec<(String, usize, u64)> {
    type Key = (bool, ValueName, u64);
    let mut all: Vec<(Key, Vec<usize>)> = vec![];
    let mut places: HashMap<Key, usize> = HashMap::new();
    for h in &u.values {
        let number = if let Some(Layer::Number(n)) = h.value.layer { Some(n) } else { None };
        let layer = h.value.layer.clone().filter(|_| number.is_none());
        let key = (h.cut, ValueName { layer, ..h.value.clone() }, h.bytes());
        let k = *places.entry(key.clone()).or_insert_with(|| {
            all.push((key, vec![]));
            all.len() - 1
        });
        all[k].1.extend(number);
    }
    let mut out: Vec<_> = all.into_iter().map(|((cut, name, bytes), mut layers)| {
        layers.sort_unstable();
        let numbers = spans(&layers).into_iter().map(|(a, b)| if a == b { a.to_string() } else { format!("{a}..{b}") }).collect::<Vec<_>>().join(",");
        let name = named(&name, &if layers.is_empty() { at(&name.layer, None) } else { format!("@{numbers}") });
        (if cut { format!("the part read of {name}") } else { name }, layers.len().max(1), bytes)
    }).collect();
    out.sort_by_key(|(_, n, bytes)| std::cmp::Reverse(bytes.saturating_mul(*n as u64)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two loops can have lines with the same name, and the second begins after all rounds of the first.
    #[test]
    fn when_the_lines_of_loops_are_done() {
        let round = |lp: &str, x: &str, y: &str| format!("  chip:{lp}: loop i:3 → {y} : {{a:6}} f32 ^  after({x})\n    chip:e1: silu {}[a/i] → p : {{a:6/i}} f32 ^chip\n    chip:e2: silu p[a/i] → q : {{a:6/i}} f32 ^chip  after(chip:e1)\n    yield q\n", if lp == "lp1" { "x" } else { "y" });
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{a:6}} f32 ^\n{}{}  return z\n", round("lp1", "chip:ld1", "y"), round("lp2", "chip:lp1", "z"));
        let system = SystemFile::parse("x", &text).unwrap();
        let filled = system.filled(0).unwrap();
        let all = Moments::new(&filled);
        let of = |path: &[&str]| all.of(&path.iter().map(|p| filled.lines().iter().flat_map(|l| l.loops.iter().map(|a| &a.id).chain([&l.id])).find(|r| r.to_string() == *p).unwrap().clone()).collect::<Vec<_>>());
        assert_eq!((of(&["chip:ld1"]), of(&["chip:lp1"]), of(&["chip:lp2"]), of(&["chip:lp2", "chip:e2"])), ((0, 1), (1, 2), (7, 2), (8, 1)));
        assert_eq!([0, 6, 8].map(|k| moment(&filled, k).unwrap()), ["ld1", "e2 in round 2 of i (lp1)", "e2 in round 0 of i (lp2)"]);
    }
}
