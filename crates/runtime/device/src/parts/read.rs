//! What the files of `moonlet split` say.

use crate::Error;
use moonlet::ops::{self, Instructions};
use moonlet::{Name, Section, SystemFile, Value};
use moonlet_split::{DeviceProgram, Files, Fingerprint, DeviceList, DEVICES, PROGRAM};

/// All devices of a system, from the files of `moonlet split`.
pub struct Parts {
    pub source: Fingerprint,
    /// In the order of their numbers.
    pub devices: Vec<Planned>,
    /// The values that the system returns, in its order.
    pub returns: Vec<Value>,
}

/// What `devices.txt` says about a device.
pub struct Planned {
    pub kind: Name,
    /// The name of the program in the plan.
    pub name: Name,
    pub program: DeviceProgram,
}

impl Parts {
    /// Checks all files, as `moonlet check` does. So devices with the same fingerprint have programs that fit together.
    /// `dir` is the name to use in errors.
    pub fn read(dir: &str, files: &Files) -> Result<Parts, Error> {
        Parts::read_with(dir, files, &ops::known())
    }

    /// Like [`Parts::read`], with another table of instructions than the default one.
    pub fn read_with(dir: &str, files: &Files, known: &Instructions) -> Result<Parts, Error> {
        let system = moonlet_split::join_with(files, known).map_err(|error| Error::Files { dir: dir.to_string(), error: error.into() })?;
        let source = Fingerprint::of(&system);
        let system = SystemFile::parse_with(dir, &system, known)?;
        // one program returns values, and its lines make them (RT3)
        let made = |s: &Section| s.returns.iter().filter_map(|r| s.program.instrs.iter().flat_map(|p| p.instr.outs()).find(|v| v.name == *r).cloned()).collect::<Vec<_>>();
        let returns = system.sections.iter().map(made).find(|all| !all.is_empty()).ok_or(Error::NothingReturned)?;
        let list = DeviceList::parse(DEVICES, &files[DEVICES])?;
        let device = |d: moonlet_split::DeviceLine| {
            let file = format!("{}{PROGRAM}", d.program);
            let program = DeviceProgram::parse_with(&file, &files[&file], known)?;
            Ok(Planned { kind: d.kind.unwrap_or_else(|| system.topology.device.clone()), name: d.program, program })
        };
        let devices = list.devices.into_iter().map(device).collect::<Result<_, Error>>()?;
        Ok(Parts { source, devices, returns })
    }

    /// Whether there is a device of each of these kinds. For who starts other programs for some kinds, and got their names from a user.
    pub fn has_kinds<'a>(&self, kinds: impl IntoIterator<Item = &'a str>) -> Result<(), Error> {
        match kinds.into_iter().find(|k| self.devices.iter().all(|d| d.kind.as_str() != *k)) {
            Some(kind) => Err(Error::NoSuchKind { kind: kind.to_string() }),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(&[] => None; "none")]
    #[test_case(&["cpu", "chip"] => None; "both that there are")]
    #[test_case(&["chip", "gpu"] => Some("no device of this run is a gpu".into()); "the second is not there")]
    #[test_case(&["Chip"] => Some("no device of this run is a Chip".into()); "large letters")]
    fn kinds(named: &[&str]) -> Option<String> {
        let device = |kind: &str| {
            let text = "moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × 1\n\nprogram\n  chip:l: load x ← ext → x : {a:2} f32 ^\n  return x\n";
            Planned { kind: Name::new(kind).unwrap(), name: Name::new("p").unwrap(), program: DeviceProgram::parse("p", text).unwrap() }
        };
        let parts = Parts { source: Fingerprint::of(""), devices: vec![device("chip"), device("cpu")], returns: vec![] };
        parts.has_kinds(named.iter().copied()).err().map(|e| e.to_string())
    }
}
