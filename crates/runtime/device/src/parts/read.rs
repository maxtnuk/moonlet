//! What the files of `moonlet split` say.

use crate::Error;
use moonlet::ops::{self, Instructions};
use moonlet::{Name, Section, SystemFile, Value};
use moonlet_split::{DeviceProgram, Files, Fingerprint, RunPlan, PLAN, PROGRAM};

/// All devices of a system, from the files of `moonlet split`.
pub struct Parts {
    pub source: Fingerprint,
    /// In the order of their numbers.
    pub devices: Vec<Planned>,
    /// The values that the system returns, in its order.
    pub returns: Vec<Value>,
}

/// What `run.plan` says about a device.
pub struct Planned {
    pub kind: Name,
    /// The name of the program in the plan.
    pub name: Name,
    pub program: DeviceProgram,
}

impl Parts {
    /// Checks all files, as `moonlet join` does. So devices with the same fingerprint have programs that fit together.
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
        let plan = RunPlan::parse(PLAN, &files[PLAN])?;
        let device = |d: moonlet_split::PlanLine| {
            let file = format!("{}{PROGRAM}", d.program);
            let program = DeviceProgram::parse_with(&file, &files[&file], known)?;
            Ok(Planned { kind: d.kind.unwrap_or_else(|| system.topology.device.clone()), name: d.program, program })
        };
        let devices = plan.devices.into_iter().map(device).collect::<Result<_, Error>>()?;
        Ok(Parts { source, devices, returns })
    }
}
