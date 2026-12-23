//! Device programs → system IR. Assumes nothing about who wrote the files.

use crate::layout::Layout;
use crate::split::{load, sends};
use crate::{carried, DeviceProgram, Error, Files, Fingerprint, RunPlan, Values, PLAN, PROGRAM, SYSTEM};
use moonlet::{ops, InstrRef, Placed, Program, Section, SystemFile, ValueName};
use moonlet::ops::{Instructions, Kind};
use std::collections::{HashMap, HashSet};

/// Checks the files of a run folder and returns the system text, if the device programs together give it.
///
/// Checked are: fingerprints and levels; that `run.plan` has every device once; that every line is a line of `system.moonlet`, in
/// the same order on every device; that every value is on exactly the devices that its type says, and is there before it is
/// read; that all devices of a group, and both ends of a `send`, have the instruction; and that the lines put together say the same as `system.moonlet`.
///
/// The topology comes from `system.moonlet`, and so does the order of two instructions that no device has both of: the parts do not contain them.
pub fn join(files: &Files) -> Result<String, Error> {
    join_with(files, &ops::known())
}

/// Like [`join`], with another table of instructions than the default one.
pub fn join_with(files: &Files, known: &Instructions) -> Result<String, Error> {
    let text = files.get(SYSTEM).ok_or(Error::Missing { file: SYSTEM })?;
    let (system, layout) = load(text, known)?;
    joined(files, text, system, &layout, known)?;
    Ok(text.clone())
}

/// [`join_with`], for a system that has been read from `text` already.
pub(crate) fn joined(files: &Files, text: &str, system: SystemFile, layout: &Layout, known: &Instructions) -> Result<(), Error> {
    let source = Fingerprint::of(text);
    // not always the text itself, because a number such as 1e-5 can be written in several ways
    let printed = system.to_string();
    let mixed = |file: &str, found: Fingerprint| match found == source {
        true => Ok(()),
        false => Err(Error::Mixed { file: file.to_string(), found, source_of_system: source }),
    };

    let plan = RunPlan::parse(PLAN, files.get(PLAN).ok_or(Error::Missing { file: PLAN })?)?;
    mixed(PLAN, plan.source)?;
    let mut programs: HashMap<&str, DeviceProgram> = HashMap::new();
    for (file, text) in files {
        let Some(name) = file.strip_suffix(PROGRAM) else { continue };
        let p = DeviceProgram::parse_with(file, text, known)?;
        let wrong = |reason: String| Err(Error::Program { file: file.clone(), reason });
        mixed(file, p.source)?;
        let own = system.sections.iter().position(|s| s.name() == p.section.as_ref());
        if p.crews != layout.crews || own.is_none_or(|k| p.machine != layout.machines[k]) {
            return wrong(format!("{file} does not have the levels of {SYSTEM}"));
        }
        if p.memories != system.topology.memories {
            return wrong(format!("{file} does not have the memories of {SYSTEM}"));
        }
        if p.ops != system.ops {
            return wrong(format!("{file} does not have the definitions (op) of {SYSTEM}"));
        }
        if !plan.devices.iter().any(|d| d.program.as_str() == name) {
            return wrong(format!("no device in {PLAN} runs {file}"));
        }
        if let Some((other, _)) = programs.iter().find(|(_, q)| **q == p) {
            return wrong(format!("{file} and {other}{PROGRAM} are the same program; it must be stored once"));
        }
        programs.insert(name, p);
    }
    for k in 0..layout.devices().max(plan.devices.len()) {
        let want = layout.coords.get(k).map(|c| (k, layout.kind(k), c));
        let found = plan.devices.get(k);
        if found.map(|d| (d.device, d.kind.as_ref(), &d.coords)) != want {
            let found = found.map_or("the end".to_string(), |d| format!("'{d}'"));
            let with = if layout.crews.is_empty() { "coordinates" } else { "kinds and coordinates" };
            return Err(Error::Plan { last: layout.devices() - 1, with, device: k, found });
        }
    }
    let on: Vec<&DeviceProgram> = plan
        .devices
        .iter()
        .map(|d| programs.get(d.program.as_str()).ok_or_else(|| Error::NeedsProgram { program: d.program.clone() }))
        .collect::<Result<_, _>>()?;

    let order = system.order();
    let mut found: Vec<Vec<Option<Placed>>> = system.sections.iter().map(|s| vec![None; s.program.instrs.len()]).collect();
    for (name, p) in &programs {
        lines(&system, &order, p, &mut found, |e| Error::Program { file: format!("{name}{PROGRAM}"), reason: format!("{name}{PROGRAM}: {e}") })?;
    }
    for (device, p) in on.iter().enumerate() {
        values(&system, layout, p, device, |reason| Error::Device { device, program: plan.devices[device].program.clone(), reason })?;
    }
    groups(&on)?;

    if on.iter().all(|p| p.returns.is_empty()) {
        return Err(Error::NoReturn);
    }
    let sections = system.sections.into_iter().zip(found).map(|(s, found)| {
        let returned = |v: &ValueName| on.iter().any(|p| p.section.as_ref() == s.name() && p.returns.contains(v));
        let returns = s.returns.iter().filter(|v| returned(v)).cloned().collect();
        Section { head: s.head, program: Program { splits: s.program.splits, instrs: found.into_iter().flatten().collect() }, returns }
    });
    let joined = SystemFile { ops: system.ops, ..SystemFile::new(system.topology, sections.collect()) }.to_string();
    if joined != printed {
        return Err(Error::NotTheSystem);
    }
    Ok(())
}

/// Every line is one of the system, and they are in its order. As every device then keeps one common order, the devices of
/// any group also call their communication in the same order.
fn lines(system: &SystemFile, order: &[(usize, usize)], p: &DeviceProgram, found: &mut [Vec<Option<Placed>>], wrong: impl Fn(String) -> Error) -> Result<(), Error> {
    let line = |(s, i): (usize, usize)| &system.sections[s].program.instrs[i];
    let at: HashMap<_, _> = order.iter().enumerate().map(|(k, o)| ((system.sections[o.0].name(), &line(*o).binary, &line(*o).instr.id), k)).collect();
    let mut next = 0;
    for s in &p.steps {
        let id = s.id();
        let k = *at.get(&(id.section.as_ref(), &id.binary, &id.id)).ok_or_else(|| wrong(format!("{id} is not in {SYSTEM}")))?;
        if s.placed != *line(order[k]) {
            return Err(wrong(format!("{id} differs from the line in {SYSTEM}")));
        }
        if s.section != p.section && !sends(p.section.as_ref(), &s.placed) {
            return Err(wrong(format!("{id} is a line of another program, and does not move a value from this one")));
        }
        if k < next {
            return Err(wrong(format!("{id} is not in the order of {SYSTEM}, which all devices must keep so that they communicate in the same order")));
        }
        next = k + 1;
        found[order[k].0][order[k].1] = Some(s.placed.clone());
    }
    Ok(())
}

/// The device ends up with exactly the values it should have, and has every value before reading it.
fn values(system: &SystemFile, layout: &Layout, p: &DeviceProgram, device: usize, wrong: impl Fn(String) -> Error) -> Result<(), Error> {
    if layout.name(device) != p.section.as_ref() {
        return Err(wrong("this is a program for other devices".to_string()));
    }
    let (own, local) = layout.home[device];
    let section = &system.sections[own];
    let mut held: HashSet<&ValueName> = HashSet::new();
    for s in &p.steps {
        let i = &s.placed.instr;
        if let Some(v) = s.reads().into_iter().find(|v| !held.contains(v)) {
            return Err(wrong(format!("{} reads {v}, which is not on this device", s.id())));
        }
        if s.receives || !matches!(i.op.kind(), Kind::Send { .. } | Kind::Move { .. }) {
            held.extend(i.outs().map(|o| &o.name));
        }
    }
    for (i, v) in section.program.instrs.iter().flat_map(|i| i.instr.outs().map(move |v| (i, v))) {
        match (p.machine.holds(&v.ty.owner, local).map_err(|e| wrong(e.to_string()))?, held.contains(&v.name)) {
            (true, false) => return Err(wrong(format!("{}:{} is missing, so {} is not on this device", i.binary, i.instr.id, v.name))),
            (false, true) => return Err(wrong(format!("{}:{} must not be on this device: {}", i.binary, i.instr.id, v.ty))),
            _ => {}
        }
    }
    let returns: Vec<_> = section.returns.iter().filter(|v| held.contains(v)).collect();
    if !p.returns.iter().eq(returns.iter().copied()) {
        let list = |all: &[&ValueName]| all.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ");
        return Err(wrong(match (&returns[..], &section.returns[..]) {
            ([], []) => "must not return a value".to_string(),
            ([], [v]) => format!("must not return a value, because {v} is not on this device"),
            ([], _) => format!("must not return a value, because {} are not on this device", list(&section.returns.iter().collect::<Vec<_>>())),
            (all, _) => format!("must return {}", list(all)),
        }));
    }
    Ok(())
}

/// Whoever takes part in communication finds the others there, with the same idea of the group. That each end of a `send`
/// is the right one follows from [`values`].
fn groups(on: &[&DeviceProgram]) -> Result<(), Error> {
    let mut all: Vec<HashMap<Vec<InstrRef>, Vec<usize>>> = vec![];
    for (device, p) in on.iter().enumerate() {
        let values = p.values();
        let mut mine = HashMap::new();
        for s in &p.steps {
            if !s.placed.instr.bodies.is_empty() {
                rounds(p, &s.placed, &values, device, &mut vec![s.id()], &mut mine)?;
                continue;
            }
            let Some(group) = p.members_with(s, device, &values)? else { continue };
            mine.insert(vec![s.id()], group);
        }
        all.push(mine);
    }
    for (device, mine) in all.iter().enumerate() {
        for (id, group) in mine {
            if let Some(other) = group.iter().find(|d| all[**d].get(id) != Some(group)) {
                return Err(Error::NoPartner { line: id[id.len() - 1].clone(), device, other: *other });
            }
        }
    }
    Ok(())
}

/// Adds the groups of the lines inside of a loop. They have the names of the loops that they are in before their own, because two loops can
/// use the same names.
fn rounds(p: &DeviceProgram, of: &Placed, around: &Values, device: usize, path: &mut Vec<InstrRef>, found: &mut HashMap<Vec<InstrRef>, Vec<usize>>) -> Result<(), Error> {
    let carried = carried(&of.instr);
    let values = around.inside(&of.instr, &carried);
    for i in of.instr.bodies.iter().flat_map(|b| &b.lines) {
        path.push(InstrRef { section: p.section.clone(), binary: i.binary.clone(), id: i.instr.id.clone() });
        if !i.instr.bodies.is_empty() {
            rounds(p, i, &values, device, path, found)?;
        } else if let Some(group) = p.group_with(&i.instr, device, &values)? {
            found.insert(path.clone(), group);
        }
        path.pop();
    }
    Ok(())
}
