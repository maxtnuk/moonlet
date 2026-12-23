//! System IR → device programs.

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
    let layout = Layout::of(system)?;
    let source = Fingerprint::of(text);
    let order = layout.system.order();
    let mut programs: Vec<DeviceProgram> = vec![];
    let mut devices = vec![];
    for device in 0..layout.devices() {
        let new = layout.program(device, source, &order)?;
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
    layout.joins(&files, text, known)?; // also stops at groups that cannot be determined
    Ok(files)
}

impl Layout {
    /// Reads and verifies a system. An error if it cannot be split.
    pub(super) fn read(text: &str, known: &Instructions) -> Result<Layout, Error> {
        let system = SystemFile::parse_with(SYSTEM, text, known)?;
        right(&system)?;
        if system.has_layers() {
            return Err(Error::Loops);
        }
        Layout::of(system)
    }

    /// What a device of the run does. `order` is that of the system.
    fn program(&self, device: usize, source: Fingerprint, order: &[(usize, usize)]) -> Result<DeviceProgram, Error> {
        let (own, local) = self.home[device];
        let (section, machine) = (&self.system.sections[own], &self.machines[own]);
        let mut steps = vec![];
        for (k, i) in order {
            let s = &self.system.sections[*k];
            let placed = &s.program.instrs[*i];
            let receives = if *k == own { machine.does(placed, local)? } else { sends(self.name(device), placed).then_some(false) };
            steps.extend(receives.map(|receives| Step { section: s.name().cloned(), placed: placed.clone(), receives }));
        }
        let mut returns = vec![];
        for v in &section.returns {
            let made = section.program.instrs.iter().flat_map(|p| p.instr.outs()).find(|o| o.name == *v).expect("rule RT3 holds");
            if machine.holds(&made.ty.owner, local)? {
                returns.push(v.clone());
            }
        }
        let (memories, ops) = (self.system.topology.memories.clone(), self.system.ops.clone());
        Ok(DeviceProgram { source, section: section.name().cloned(), crews: self.crews.clone(), machine: machine.clone(), memories, ops, steps, returns })
    }
}

impl Machine {
    /// Whether `device` has a line of its own program, and then whether it gets the value from another device.
    fn does(&self, placed: &Placed, device: usize) -> Result<Option<bool>, Error> {
        let owner = &placed.instr.out.ty.owner;
        let has = self.holds(owner, device)?;
        let (runs, receives) = match placed.instr.op.kind() {
            Kind::Send { hops, .. } => match self.ends(hops, device)? {
                Some((_, to)) => (self.holds(owner, to)?, has),
                None => (false, false),
            },
            Kind::Move { .. } => (has, has),
            Kind::Load { .. } | Kind::Compute | Kind::Collective(_) | Kind::Loop { .. } => (has, false),
        };
        Ok(runs.then_some(receives))
    }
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
pub(super) fn sends(own: Option<&Name>, placed: &Placed) -> bool {
    matches!(placed.instr.op.kind(), Kind::Move { from, .. } if Some(from) == own)
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// 2 nodes of 2 chips. Device 1 is chip 1 of node 0, and device 3 the one of node 1.
    #[test_case("ib:s1: send x group=node from=0 to=1 → y : {t:4} f64 @node:1", "@node:0" => [Some(false), Some(false), Some(true), Some(true)]; "every chip sends to the one with its number")]
    #[test_case("ib:s1: send x group=node from=0 to=1 → y : {t:4} f64 @node:1 @chip:1", "@node:0 @chip:1" => [None, Some(false), None, Some(true)]; "only one of them does")]
    #[test_case("chip:e1: silu x[t] → y : {t:4} f64 @node:1", "@node:1" => [None, None, Some(false), Some(false)]; "nobody receives what is computed")]
    fn what_devices_do(line: &str, at: &str) -> [Option<bool>; 4] {
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n\nprogram\n  chip:ld1: load x ← ext → x : {{t:4}} f64 {at}\n  {line}  after(chip:ld1)\n  return y\n");
        let layout = Layout::read(&text, &ops::known()).unwrap();
        [0, 1, 2, 3].map(|d| layout.machines[0].does(&layout.system.sections[0].program.instrs[1], d).unwrap())
    }
}
