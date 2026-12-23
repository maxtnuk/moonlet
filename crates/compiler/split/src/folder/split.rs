//! System IR → device programs.

use super::join::joined;
use crate::devices::Layout;
use crate::{DeviceProgram, Error, Files, Fingerprint, Machine, PlanLine, RunPlan, Step, PLAN, PROGRAM, SYSTEM};
use moonlet::{ops, Name, Placed, SystemFile};
use moonlet::ops::{Instructions, Kind};
use moonlet::verify::{verify_file, Rule};

/// Splits the text of a system IR into the files of a run folder.
///
/// Loops over layers are written out first ([`SystemFile::unroll_layers`]). A loop that goes through the pieces of an axis is one instruction with
/// lines inside of it, in `system.moonlet` and in the device programs.
///
/// An error if the text cannot be read, breaks a rule of the specification, or uses something that cannot be split yet.
pub fn split(text: &str) -> Result<Files, Error> {
    split_with(text, &ops::known())
}

/// Like [`split`], with another table of instructions than the default one.
pub fn split_with(text: &str, known: &Instructions) -> Result<Files, Error> {
    let system = SystemFile::parse_with(SYSTEM, text, known)?;
    right(&system)?;
    if system.has_layers() {
        return split_with(&system.unroll_layers()?.to_string(), known);
    }
    let layout = Layout::of(&system)?;
    let source = Fingerprint::of(text);
    let order = system.order();
    let mut programs: Vec<DeviceProgram> = vec![];
    let mut devices = vec![];
    for device in 0..layout.devices() {
        let (own, local) = layout.home[device];
        let machine = &layout.machines[own];
        let mut steps = vec![];
        for (k, i) in &order {
            let s = &system.sections[*k];
            let p = &s.program.instrs[*i];
            steps.extend(match *k == own {
                true => step(machine, s.name(), p, local)?,
                false => sends(layout.name(device), p).then(|| Step { section: s.name().cloned(), placed: p.clone(), receives: false }),
            });
        }
        let section = &system.sections[own];
        let mut returns = vec![];
        for v in &section.returns {
            let made = section.program.instrs.iter().flat_map(|p| p.instr.outs()).find(|o| o.name == *v).expect("rule RT3 holds");
            if machine.holds(&made.ty.owner, local)? {
                returns.push(v.clone());
            }
        }
        let new = DeviceProgram { source, section: section.name().cloned(), crews: layout.crews.clone(), machine: machine.clone(), memories: system.topology.memories.clone(), ops: system.ops.clone(), steps, returns };
        let k = programs.iter().position(|p| *p == new).unwrap_or(programs.len());
        if k == programs.len() {
            programs.push(new);
        }
        let program = Name::new(&format!("p{k}")).expect("a letter and digits");
        devices.push(PlanLine { device, kind: layout.kind(device).cloned(), coords: layout.coords[device].clone(), program });
    }
    let mut files: Files = programs.iter().enumerate().map(|(k, p)| (format!("p{k}{PROGRAM}"), p.to_string())).collect();
    files.insert(SYSTEM.to_string(), text.to_string());
    files.insert(PLAN.to_string(), RunPlan { source, devices }.to_string());
    joined(&files, text, system, &layout, known)?; // also stops at groups that cannot be determined
    Ok(files)
}

/// Reads and verifies a system. An error if it cannot be split.
pub(crate) fn load(text: &str, known: &Instructions) -> Result<(SystemFile, Layout), Error> {
    let system = SystemFile::parse_with(SYSTEM, text, known)?;
    right(&system)?;
    if system.has_layers() {
        return Err(Error::Loops);
    }
    let layout = Layout::of(&system)?;
    Ok((system, layout))
}

/// An error if a system breaks a rule, or if it is not defined what it means.
fn right(system: &SystemFile) -> Result<(), Error> {
    let report = verify_file(system)?;
    if let Some(v) = report.violations.first() {
        return Err(Error::Violations { count: report.violations.len(), first: v.clone().into() });
    }
    if let Some(n) = report.notes.iter().find(|n| n.rule == Rule::Outside) {
        return Err(Error::Undefined { note: n.clone().into() });
    }
    Ok(())
}

/// Whether an instruction of another program is a `move` that gets its value from the program `own`. A program that values are
/// moved from has one device (MV1), so that is the one that sends.
pub(crate) fn sends(own: Option<&Name>, placed: &Placed) -> bool {
    matches!(placed.instr.op.kind(), Kind::Move { from, .. } if Some(from) == own)
}

/// What `device` does for one instruction of its own program.
fn step(machine: &Machine, section: Option<&Name>, placed: &Placed, device: usize) -> Result<Option<Step>, Error> {
    let owner = &placed.instr.out.ty.owner;
    let has = machine.holds(owner, device)?;
    let (runs, receives) = match placed.instr.op.kind() {
        Kind::Send { hops, .. } => match machine.ends(hops, device)? {
            Some((_, to)) => (machine.holds(owner, to)?, has),
            None => (false, false),
        },
        Kind::Move { .. } => (has, has),
        Kind::Load { .. } | Kind::Compute | Kind::Collective(_) | Kind::Loop { .. } => (has, false),
    };
    Ok(runs.then(|| Step { section: section.cloned(), placed: placed.clone(), receives }))
}
