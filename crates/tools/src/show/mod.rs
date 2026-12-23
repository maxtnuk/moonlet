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
use moonlet::verify::{Filled, Use};
use moonlet::{Name, SystemFile, ValueName};
use moonlet_device::read_folder;
use moonlet_split::{DeviceProgram, PlanLine, RunPlan, PLAN, PROGRAM, SYSTEM};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use text::{listed, named, size, spans, wrap};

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
    // those over layers are written out by now
    if plan.system.has_loops() {
        return Err(Error::file(file)(Error::ShowPieces));
    }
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

    /// Which line of `filled` each step of a device program is.
    fn during(&self, filled: &Filled, p: &DeviceProgram) -> Vec<usize> {
        let at: HashMap<_, usize> = filled.lines().iter().enumerate().map(|(k, l)| (l, k)).collect();
        p.steps.iter().map(|s| at[&s.id()]).collect()
    }
}

/// `train  chip:1`: the program of the system, if it has a name, and where the device is.
fn name(d: &PlanLine, p: &DeviceProgram) -> String {
    let program = p.section.iter().map(|n| n.to_string());
    program.chain(d.coords.iter().map(|c| c.to_string())).collect::<Vec<_>>().join(" ")
}

/// When most of a memory is used, and what is there.
fn fullest(u: &Use, filled: &Filled, w: usize) -> Vec<String> {
    let bytes = size(u.bytes.get(u.most).copied().unwrap_or(0));
    let at = filled.lines().get(u.most).filter(|_| !u.values.is_empty()).map_or(String::new(), |l| format!(", at {}", l.id));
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
    if words.is_empty() { vec![head] } else { wrap(&format!("{head}:"), listed(words), 4, w) }
}

/// The values in a memory, with those that differ only in their layer as one: (name, how many, bytes of each).
fn alike(u: &Use) -> Vec<(String, usize, u64)> {
    type Key = (bool, ValueName, u64);
    let mut all: Vec<(Key, Vec<usize>)> = vec![];
    let mut places: HashMap<Key, usize> = HashMap::new();
    for h in &u.values {
        let key = (h.cut, ValueName { layer: None, ..h.value.clone() }, h.bytes());
        let k = *places.entry(key.clone()).or_insert_with(|| {
            all.push((key, vec![]));
            all.len() - 1
        });
        if let Some(moonlet::Layer::Number(n)) = h.value.layer {
            all[k].1.push(n);
        }
    }
    let mut out: Vec<_> = all.into_iter().map(|((cut, name, bytes), mut layers)| {
        layers.sort_unstable();
        let numbers = spans(&layers).into_iter().map(|(a, b)| if a == b { a.to_string() } else { format!("{a}..{b}") }).collect::<Vec<_>>().join(",");
        let name = named(&name, &if layers.is_empty() { String::new() } else { format!("@{numbers}") });
        (if cut { format!("the part read of {name}") } else { name }, layers.len().max(1), bytes)
    }).collect();
    out.sort_by_key(|(_, n, bytes)| std::cmp::Reverse(bytes.saturating_mul(*n as u64)));
    out
}
