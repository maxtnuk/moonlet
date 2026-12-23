//! The programs of a folder → the source of each, or a list of what has none.

mod emitters;

pub use emitters::{Emitter, Emitters, Site};
pub(crate) use emitters::Writer;

use crate::emit::Emit;
use crate::numbers::Bounded;
use crate::{Error, Refused};
use moonlet::ops::{self, Instructions, Kind};
use moonlet::{SystemFile, Type};
use moonlet_runtime::Unsupported;
use moonlet_split::{DeviceProgram, Files, Fingerprint, RunPlan, Step, PLAN, PROGRAM};
use std::collections::{BTreeMap, HashSet};

/// The Rust source of every program, by the name of the program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sources {
    /// The system that the programs were made from.
    pub system: moonlet_split::Fingerprint,
    pub programs: BTreeMap<String, String>,
}

/// Writes the source of every program of a folder that `moonlet split` wrote. Checks the folder like [`moonlet_split::join`].
/// If there are instructions that cannot be built, the error lists all of them.
pub fn sources(files: &Files) -> Result<Sources, Error> {
    sources_with(files, &Emitters::standard())
}

/// Like [`sources`], with the instructions that `emitters` knows.
pub fn sources_with(files: &Files, emitters: &Emitters) -> Result<Sources, Error> {
    sources_from(files, emitters, &ops::known())
}

/// Like [`sources_with`], with another table of instructions than the default one.
pub fn sources_from(files: &Files, emitters: &Emitters, known: &Instructions) -> Result<Sources, Error> {
    let text = moonlet_split::join_with(files, known)?;
    let system = SystemFile::parse_with(moonlet_split::SYSTEM, &text, known)?;
    if system.sections.iter().all(|s| s.returns.is_empty()) {
        return Err(Error::NothingReturned);
    }
    let plan = RunPlan::parse(PLAN, &files[PLAN])?;
    let mut programs: BTreeMap<String, (DeviceProgram, Vec<usize>)> = BTreeMap::new();
    for line in &plan.devices {
        let name = line.program.to_string();
        if !programs.contains_key(&name) {
            let file = format!("{name}{PROGRAM}");
            programs.insert(name.clone(), (DeviceProgram::parse_with(&file, &files[&file], known)?, vec![]));
        }
        programs.get_mut(&name).expect("just inserted").1.push(line.device);
    }
    let bounded = Bounded::of(programs.values().map(|(p, _)| p))?;
    let mut versions = BTreeMap::new();
    for (name, (p, _)) in &programs {
        versions.insert(name, bounded.versions(p)?);
    }
    let mut refused = vec![];
    for (name, (p, runs)) in &programs {
        // devices with the same program differ in their numbers only, but a group can be impossible for one of them alone
        let mut seen = HashSet::new();
        // what the sizes change is only a number in the reason, so each line is there once
        let all = versions[name].iter().rev().flat_map(|p| runs.iter().flat_map(|d| Unsupported::of(p, *d, emitters)));
        let all = loops(p).chain(given_sizes(p, emitters)).chain(all).filter(|line| seen.insert(if bounded.is_empty() { line.to_string() } else { line.line.to_string() }));
        refused.extend(all.map(|line| Refused { program: name.clone(), line }));
    }
    if !refused.is_empty() {
        return Err(Error::Unsupported { lines: refused });
    }
    let source = |(name, (p, runs)): (&String, &(DeviceProgram, Vec<usize>))| {
        let text = Emit::new(p, &versions[name], &bounded, runs, emitters).file(name, plan.devices.len()).map_err(|e| Error::Program { program: name.clone(), reason: e.into() })?;
        Ok::<_, Error>((name.clone(), text))
    };
    Ok(Sources { system: Fingerprint::of(&text), programs: programs.iter().map(source).collect::<Result<_, _>>()? })
}

/// The loops, which have no source yet.
fn loops(p: &DeviceProgram) -> impl Iterator<Item = Unsupported> {
    let loops = p.steps.iter().filter(|s| matches!(s.placed.instr.op.kind(), Kind::Loop { .. }));
    loops.map(|s| Unsupported { line: s.id(), instruction: s.placed.instr.op.mnemonic().to_string(), reason: Error::Loop.into() })
}

/// The lines with an axis whose size is known only when the program starts, for which somebody else writes the code.
fn given_sizes(p: &DeviceProgram, emitters: &Emitters) -> Vec<Unsupported> {
    let bounded = |ty: &Type| ty.axes.iter().any(|a| a.size.bound().is_some());
    let values = p.values();
    let given = |s: &&Step| {
        let i = &s.placed.instr;
        let writer = match i.op.kind() {
            Kind::Compute => emitters.computed(&i.op),
            Kind::Collective(_) => emitters.collective(&i.op),
            _ => return false,
        };
        matches!(writer, Ok(Writer::Given(_))) && (i.outs().any(|v| bounded(&v.ty)) || i.op.inputs().into_iter().filter_map(|v| values.get(v)).any(|v| bounded(&v.ty)))
    };
    p.steps.iter().filter(given).map(|s| Unsupported { line: s.id(), instruction: s.placed.instr.op.mnemonic().to_string(), reason: Error::GivenSizes.into() }).collect()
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
        let e = sources(&split(text)).unwrap_err().to_string();
        assert!(e.starts_with("2 instructions cannot be built:\n  p0.prog: chip:h1: hop: not implemented; there are matmul, mul, add,"), "{e}");
        assert!(e.contains("\n  p0.prog: chip:h2: hop: not implemented"), "{e}");
    }

    #[test]
    fn code_from_outside_needs_numbers() {
        let text = |tok: &str| format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nop hop x{{*}} → {{*}}\n\nprogram\n  chip:ld1: load x ← ext → x : {{tok:{tok}, h:2}} f64 ^\n  chip:h1: hop x[tok, h] → y : {{tok:{tok}, h:2}} f64 ^  after(chip:ld1)\n  return y\n");
        let mut emitters = Emitters::standard();
        let hop: moonlet::ops::OpDef = "hop x{*} → {*}".parse().unwrap();
        emitters.add_fn(hop, |_| Ok("in0.clone()".to_string())).unwrap();
        assert!(sources_with(&split(&text("3")), &emitters).unwrap().programs["p0"].contains("in0.clone()"));
        let e = sources_with(&split(&text("..3")), &emitters).unwrap_err().to_string();
        assert!(e.starts_with("1 instructions cannot be built:\n  p0.prog: chip:h1: hop: the code that was added for this instruction needs numbers"), "{e}");
    }

    /// A model of `layers` layers that are all the same.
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

    /// The numbers of lines of all functions, by their names.
    fn functions(source: &str) -> BTreeMap<&str, usize> {
        source.split("\nfn ").skip(1).map(|f| (&f[..f.find('(').unwrap()], f.lines().take_while(|l| *l != "}").count())).collect()
    }

    /// `rustc` needs much more than twice the time for a function that is twice as long, so more layers are more functions, and
    /// not longer ones. What computes is there once.
    #[test]
    fn more_layers_make_no_function_longer() {
        let [few, many] = [40, 80].map(|n| sources(&split(&model(n))).unwrap().programs.remove("p0").unwrap());
        let (few, many) = (functions(&few), functions(&many));
        assert_eq!(few.values().max(), many.values().max());
        let computes = |all: &BTreeMap<&str, usize>| all.keys().filter(|n| n.contains('_')).map(|n| n.to_string()).collect::<Vec<_>>();
        assert_eq!((computes(&few), computes(&many)), (vec!["matmul_1".to_string(), "rename_1".to_string()], vec!["matmul_1".to_string(), "rename_1".to_string()]));
        // 121 and 241 lines
        assert_eq!([&few, &many].map(|all| all.keys().filter(|n| n.starts_with("lines") && n.len() > 5).count()), [4, 8]);
    }

    /// A value goes right after the last line that reads it, and what is returned stays.
    #[test]
    fn values_are_dropped_after_their_last_use() {
        let files = split(include_str!("../../../../../examples/matmul-2-chips.system.moonlet"));
        let text = sources(&files).unwrap().programs.remove("p0").unwrap();
        let lines = text.lines().map(str::trim).filter_map(|l| l.strip_prefix("// chip:").or(l.strip_prefix("// nvswitch:")).map(|l| l.split(':').next().unwrap()).or(l.ends_with(".clear();").then_some(l)));
        assert_eq!(lines.collect::<Vec<_>>(), ["ld1", "ld2", "m1", "v.W.clear();", "v.x.clear();", "ar1", "v.y_p.clear();"]);
    }

    #[test]
    fn the_folder_is_checked() {
        let mut files = split(include_str!("../../../../../examples/matmul-2-chips.system.moonlet"));
        files.remove("p0.prog");
        assert!(sources(&files).unwrap_err().to_string().contains("p0.prog, which is missing"));
    }
}
