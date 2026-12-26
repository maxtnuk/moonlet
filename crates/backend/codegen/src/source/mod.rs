//! The programs of a folder → the source of each, or a list of what has none.
//!
//! `emitters` is the table of what can be written, and `package` makes executables of the sources.

mod emitters;
mod package;

pub use emitters::{Emitter, Emitters, Site};
pub use package::Library;
pub(crate) use emitters::Writer;

use crate::emit::Emit;
use crate::numbers::Bounded;
use crate::{Error, Refused};
use moonlet::ops::{self, Instructions, Kind};
use moonlet::SystemFile;
use moonlet_runtime::Unsupported;
use moonlet_split::{DeviceProgram, Files, Fingerprint, DeviceList, DEVICES, PROGRAM};
use std::collections::{BTreeMap, HashSet};

/// The source of every program, by the name of the program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sources {
    /// The fingerprint of the system that the programs were made from.
    pub system: moonlet_split::Fingerprint,
    pub programs: BTreeMap<String, String>,
}

impl Sources {
    /// The sources for a folder that `moonlet split` wrote. The folder is checked like [`moonlet_split::join`]. The error lists all instructions
    /// that cannot be built.
    pub fn of(files: &Files) -> Result<Sources, Error> {
        Sources::with(files, &Emitters::standard())
    }

    /// Like [`Sources::of`], with the instructions that `emitters` knows.
    pub fn with(files: &Files, emitters: &Emitters) -> Result<Sources, Error> {
        Sources::with_table(files, emitters, &ops::known())
    }

    /// Like [`Sources::with`], with another table of instructions than the default one.
    pub fn with_table(files: &Files, emitters: &Emitters, known: &Instructions) -> Result<Sources, Error> {
        let text = moonlet_split::join_with(files, known)?;
        let system = SystemFile::parse_with(moonlet_split::SYSTEM, &text, known)?;
        if system.sections.iter().all(|s| s.returns.is_empty()) {
            return Err(Error::NothingReturned);
        }
        let list = DeviceList::parse(DEVICES, &files[DEVICES])?;
        let programs = programs(files, &list, known)?;
        let bounded = Bounded::of(programs.values().map(|(p, _)| p))?;
        let mut versions = BTreeMap::new();
        for (name, (p, _)) in &programs {
            versions.insert(name, bounded.versions(p)?);
        }
        let mut refused = vec![];
        for (name, (p, runs)) in &programs {
            let lines = unsupported(p, &versions[name], &bounded, runs, emitters);
            refused.extend(lines.into_iter().map(|line| Refused { program: name.clone(), line }));
        }
        if !refused.is_empty() {
            return Err(Error::Unsupported { lines: refused });
        }
        let source = |(name, (p, runs)): (&String, &(DeviceProgram, Vec<usize>))| {
            let text = Emit::new(p, &versions[name], &bounded, runs, emitters).file(name, list.devices.len()).map_err(|e| Error::Program { program: name.clone(), reason: e.into() })?;
            Ok::<_, Error>((name.clone(), text))
        };
        Ok(Sources { system: Fingerprint::of(&text), programs: programs.iter().map(source).collect::<Result<_, _>>()? })
    }
}

/// Every program once, with the devices that run it.
fn programs(files: &Files, list: &DeviceList, known: &Instructions) -> Result<BTreeMap<String, (DeviceProgram, Vec<usize>)>, Error> {
    let mut programs = BTreeMap::new();
    for line in &list.devices {
        let name = line.program.to_string();
        if !programs.contains_key(&name) {
            let file = format!("{name}{PROGRAM}");
            programs.insert(name.clone(), (DeviceProgram::parse_with(&file, &files[&file], known)?, vec![]));
        }
        programs.get_mut(&name).expect("just inserted").1.push(line.device);
    }
    Ok(programs)
}

/// The lines of `p` that cannot be built, each once. `versions` are `p` with the sizes that are tried.
fn unsupported(p: &DeviceProgram, versions: &[DeviceProgram], bounded: &Bounded, runs: &[usize], emitters: &Emitters) -> Vec<Unsupported> {
    // devices with the same program differ in their numbers only, but a group can be impossible for one of them alone
    let all = versions.iter().rev().flat_map(|p| runs.iter().flat_map(|d| Unsupported::of(p, *d, emitters)));
    let mut seen = HashSet::new();
    // what the sizes change is only a number in the reason
    let new = |line: &Unsupported| seen.insert(if bounded.is_empty() { line.to_string() } else { line.line.to_string() });
    loops(p).chain(emitters.given_sizes(p)).chain(all).filter(new).collect()
}

/// The loops over pieces, which have no source yet.
fn loops(p: &DeviceProgram) -> impl Iterator<Item = Unsupported> {
    let loops = p.steps.iter().filter(|s| matches!(s.placed.instr.op.kind(), Kind::Loop { .. }));
    loops.map(|s| Unsupported { line: s.id(), instruction: s.placed.instr.op.mnemonic().to_string(), reason: Error::Loop.into() })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(text: &str) -> Files {
        moonlet_split::split(text).unwrap()
    }

    #[test]
    fn all_refused_instructions_are_listed() {
        let text = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

op hop x{*} → {*}

program
  chip:ld1: load x ← ext → x : {tok:3} f64 ^
  chip:h1: hop x[tok] → y : {tok:3} f64 ^  after(chip:ld1)
  chip:h2: hop y[tok] → z : {tok:3} f64 ^  after(chip:h1)
  return z
";
        let e = Sources::of(&split(text)).unwrap_err().to_string();
        assert!(e.starts_with("2 instructions cannot be built:\n  p0.prog: chip:h1: hop: not implemented; there are matmul, mul, add,"), "{e}");
        assert!(e.contains("\n  p0.prog: chip:h2: hop: not implemented"), "{e}");
    }

    #[test]
    fn code_from_outside_needs_numbers() {
        let text = |tok: &str| format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nop hop x{{*}} → {{*}}\n\nprogram\n  chip:ld1: load x ← ext → x : {{tok:{tok}, h:2}} f64 ^\n  chip:h1: hop x[tok, h] → y : {{tok:{tok}, h:2}} f64 ^  after(chip:ld1)\n  return y\n");
        let mut emitters = Emitters::standard();
        let hop: moonlet::ops::OpDef = "hop x{*} → {*}".parse().unwrap();
        emitters.add_fn(hop, |_| Ok("in0.clone()".to_string())).unwrap();
        assert!(Sources::with(&split(&text("3")), &emitters).unwrap().programs["p0"].contains("in0.clone()"));
        let e = Sources::with(&split(&text("..3")), &emitters).unwrap_err().to_string();
        assert!(e.starts_with("1 instruction cannot be built:\n  p0.prog: chip:h1: hop: the code that was added for this instruction needs numbers"), "{e}");
    }

    /// A system with so many layers, which are all the same.
    fn model(layers: usize) -> String {
        let mut text = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n".to_string();
        (0..layers).for_each(|k| text += &format!("  chip:ld{0}: load w{k} ← ext → w{k} : {{h:4, f:4}} f32 ^\n", k + 1));
        text += "  chip:ld0: load x0 ← ext → x0 : {t:2, h:4} f32 ^\n";
        for k in 0..layers {
            let after = if k == 0 { "chip:ld0".to_string() } else { format!("chip:e{k}") };
            text += &format!("  chip:m{1}: matmul x{0}[t, h], w{0}[h, f] contract=h → y{0} : {{t:2, f:4}} f32 ^  after({after}, chip:ld{1})\n", k, k + 1);
            text += &format!("  chip:e{1}: rename y{0}[t, f] f→h → x{1} : {{t:2, h:4}} f32 ^  after(chip:m{1})\n", k, k + 1);
        }
        text + &format!("  return x{layers}\n")
    }

    /// How many lines each function has, by its name.
    fn functions(source: &str) -> BTreeMap<&str, usize> {
        source.split("\nfn ").skip(1).map(|f| (&f[..f.find('(').unwrap()], f.lines().take_while(|l| *l != "}").count())).collect()
    }

    /// `rustc` needs much more than twice the time for a function that is twice as long, so more layers are more functions, and
    /// not longer ones. What computes is there once.
    #[test]
    fn more_layers_make_no_function_longer() {
        let [few, many] = [40, 80].map(|n| Sources::of(&split(&model(n))).unwrap().programs.remove("p0").unwrap());
        let (few, many) = (functions(&few), functions(&many));
        assert_eq!(few.values().max(), many.values().max());
        let computes = |all: &BTreeMap<&str, usize>| all.keys().filter(|n| n.contains('_')).map(|n| n.to_string()).collect::<Vec<_>>();
        assert_eq!((computes(&few), computes(&many)), (vec!["matmul_1".to_string(), "rename_1".to_string()], vec!["matmul_1".to_string(), "rename_1".to_string()]));
        // 121 and 241 lines of the IR, at most 32 in each function
        assert_eq!([&few, &many].map(|all| all.keys().filter(|n| n.starts_with("lines") && n.len() > 5).count()), [4, 8]);
    }

    /// A value goes right after the last line that reads it, and what is returned stays.
    #[test]
    fn values_are_dropped_after_their_last_use() {
        let files = split(include_str!("../../../../../examples/matmul-2-chips.system.moonlet"));
        let text = Sources::of(&files).unwrap().programs.remove("p0").unwrap();
        let lines = text.lines().map(str::trim).filter_map(|l| l.strip_prefix("// chip:").or(l.strip_prefix("// nvswitch:")).map(|l| l.split(':').next().unwrap()).or(l.ends_with(".clear();").then_some(l)));
        assert_eq!(lines.collect::<Vec<_>>(), ["ld1", "ld2", "m1", "v.W.clear();", "v.x.clear();", "ar1", "v.y_p.clear();"]);
    }

    #[test]
    fn the_folder_is_checked() {
        let mut files = split(include_str!("../../../../../examples/matmul-2-chips.system.moonlet"));
        files.remove("p0.prog");
        assert!(Sources::of(&files).unwrap_err().to_string().contains("p0.prog, which is missing"));
    }
}
