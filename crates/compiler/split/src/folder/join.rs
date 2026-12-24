//! Device programs → system IR. Assumes nothing about who wrote the files.

use super::split::sends;
use crate::devices::Layout;
use crate::{DeviceProgram, Error, Files, Fingerprint, DeviceList, Values, DEVICES, PROGRAM, SYSTEM};
use moonlet::{ops, InstrRef, Placed, Program, Section, SystemFile, ValueName};
use moonlet::ops::{Instructions, Kind};
use std::collections::{HashMap, HashSet};

/// Checks the files of a run folder and returns the system text, if the device programs together give it.
///
/// Checked are: fingerprints and levels; that `devices.txt` has every device once; that every line is a line of `system.moonlet`, in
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
    Layout::read(text, known)?.joins(files, text, known)?;
    Ok(text.clone())
}

impl Layout {
    /// The checks of [`join_with`]. The system has been read from `text`.
    pub(super) fn joins(self, files: &Files, text: &str, known: &Instructions) -> Result<(), Error> {
        let source = Fingerprint::of(text);
        // not always the text itself, because a number such as 1e-5 can be written in several ways
        let printed = self.system.to_string();
        let mixed = |file: &str, found: Fingerprint| match found == source {
            true => Ok(()),
            false => Err(Error::Mixed { file: file.to_string(), found, source_of_system: source }),
        };

        let list = DeviceList::parse(DEVICES, files.get(DEVICES).ok_or(Error::Missing { file: DEVICES })?)?;
        mixed(DEVICES, list.source)?;
        let mut programs: HashMap<&str, DeviceProgram> = HashMap::new();
        for (file, text) in files {
            let Some(name) = file.strip_suffix(PROGRAM) else { continue };
            let p = DeviceProgram::parse_with(file, text, known)?;
            let wrong = |reason: String| Err(Error::Program { file: file.clone(), reason });
            mixed(file, p.source)?;
            let own = self.system.sections.iter().position(|s| s.name() == p.section.as_ref());
            if p.crews != self.crews || own.is_none_or(|k| p.machine != self.machines[k]) {
                return wrong(format!("{file} does not have the levels of {SYSTEM}"));
            }
            if p.memories != self.system.topology.memories {
                return wrong(format!("{file} does not have the memories of {SYSTEM}"));
            }
            if p.ops != self.system.ops {
                return wrong(format!("{file} does not have the definitions (op) of {SYSTEM}"));
            }
            if !list.devices.iter().any(|d| d.program.as_str() == name) {
                return wrong(format!("no device in {DEVICES} runs {file}"));
            }
            if let Some((other, _)) = programs.iter().find(|(_, q)| **q == p) {
                return wrong(format!("{file} and {other}{PROGRAM} are the same program; it must be stored once"));
            }
            programs.insert(name, p);
        }
        for k in 0..self.devices().max(list.devices.len()) {
            let want = self.coords.get(k).map(|c| (k, self.kind(k), c));
            let found = list.devices.get(k);
            if found.map(|d| (d.device, d.kind.as_ref(), &d.coords)) != want {
                let found = found.map_or("the end".to_string(), |d| format!("'{d}'"));
                let with = if self.crews.is_empty() { "coordinates" } else { "kinds and coordinates" };
                return Err(Error::Plan { last: self.devices() - 1, with, device: k, found });
            }
        }
        let on: Vec<&DeviceProgram> = list
            .devices
            .iter()
            .map(|d| programs.get(d.program.as_str()).ok_or_else(|| Error::NeedsProgram { program: d.program.clone() }))
            .collect::<Result<_, _>>()?;

        let order = self.system.order();
        let mut found: Vec<Vec<Option<Placed>>> = self.system.sections.iter().map(|s| vec![None; s.program.instrs.len()]).collect();
        for (name, p) in &programs {
            self.lines(&order, p, &mut found, |e| Error::Program { file: format!("{name}{PROGRAM}"), reason: format!("{name}{PROGRAM}: {e}") })?;
        }
        for (device, p) in on.iter().enumerate() {
            self.values(p, device, |reason| Error::Device { device, program: list.devices[device].program.clone(), reason })?;
        }
        groups(&on)?;

        if on.iter().all(|p| p.returns.is_empty()) {
            return Err(Error::NoReturn);
        }
        let system = self.system;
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
    fn lines(&self, order: &[(usize, usize)], p: &DeviceProgram, found: &mut [Vec<Option<Placed>>], wrong: impl Fn(String) -> Error) -> Result<(), Error> {
        let line = |(s, i): (usize, usize)| &self.system.sections[s].program.instrs[i];
        let at: HashMap<_, _> = order.iter().enumerate().map(|(k, o)| ((self.system.sections[o.0].name(), &line(*o).binary, &line(*o).instr.id), k)).collect();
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
    fn values(&self, p: &DeviceProgram, device: usize, wrong: impl Fn(String) -> Error) -> Result<(), Error> {
        if self.name(device) != p.section.as_ref() {
            return Err(wrong("this is a program for other devices".to_string()));
        }
        let (own, local) = self.home[device];
        let section = &self.system.sections[own];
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
}

/// Whoever takes part in communication finds the others there, with the same idea of the group. That each end of a `send`
/// is the right one follows from [`Layout::values`].
fn groups(on: &[&DeviceProgram]) -> Result<(), Error> {
    let mut all: Vec<HashMap<Vec<InstrRef>, Vec<usize>>> = vec![];
    for (device, p) in on.iter().enumerate() {
        let values = p.values();
        let mut mine = HashMap::new();
        for s in &p.steps {
            if !s.placed.instr.bodies.is_empty() {
                p.rounds(&s.placed, &values, device, &mut vec![s.id()], &mut mine)?;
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

impl DeviceProgram {
    /// Adds the groups of the lines inside of a loop. They have the names of the loops that they are in before their own, because two loops can
    /// use the same names.
    fn rounds(&self, of: &Placed, around: &Values, device: usize, path: &mut Vec<InstrRef>, found: &mut HashMap<Vec<InstrRef>, Vec<usize>>) -> Result<(), Error> {
        let carried = of.instr.carried();
        let values = around.inside(&of.instr, &carried);
        for i in of.instr.bodies.iter().flat_map(|b| &b.lines) {
            path.push(i.at_in(self.section.as_ref()));
            if !i.instr.bodies.is_empty() {
                self.rounds(i, &values, device, path, found)?;
            } else if let Some(group) = self.group_with(&i.instr, device, &values)? {
                found.insert(path.clone(), group);
            }
            path.pop();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reduction in a loop that is in a loop. It is found under the names of both.
    #[test]
    fn groups_in_loops_of_loops() {
        let text = "topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:4, h:4/chip} f64
  chip:lp1: loop i:2 → y : {t:4} f64 ^  after(chip:ld1)
    chip:lp2: loop j:2 → r : {t:4/i} f64 ^chip
      chip:s1: sumsq x[t/(i·j), h/chip] over=h → p : {t:4/(i·j)} f64 +chip
      nvswitch:ar1: all_reduce p group=chip op=sum order=[0 1] → q : {t:4/(i·j)} f64 ^chip  after(chip:s1)
      yield q
    yield r
  return y
";
        let p = DeviceProgram::parse("p0.prog", &crate::split(text).unwrap()["p0.prog"]).unwrap();
        let mut found = HashMap::new();
        p.rounds(&p.steps[1].placed, &p.values(), 0, &mut vec![p.steps[1].id()], &mut found).unwrap();
        let found: Vec<_> = found.iter().map(|(path, group)| (path.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "), group.clone())).collect();
        assert_eq!(found, [("chip:lp1 chip:lp2 nvswitch:ar1".to_string(), vec![0, 1])]);
    }
}
