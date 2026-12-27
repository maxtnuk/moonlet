mod groups;
mod lines;
mod list;
mod text;
mod uses;

pub use list::{DeviceLine, DeviceList};
pub use uses::Reads;

use crate::{Crew, Error, Fingerprint, Machine};
use moonlet::ops::Kind;
use moonlet::topology::MemoryLine;
use moonlet::{Instr, InstrRef, Name, OpDef, Placed, Sizes, SizesError, Type, Value, ValueName};
use std::collections::HashMap;
use std::sync::Arc;

/// Devices that do the same share a program and differ only by their number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceProgram {
    pub source: Fingerprint,
    /// `None` if the program of the system has no name.
    pub section: Option<Name>,
    /// The devices of all named programs, in the order of the system. Empty if the program has no name.
    pub crews: Vec<Crew>,
    /// The levels of this program. For a named program, devices are numbered within it here; see [`DeviceProgram::local`].
    pub machine: Machine,
    /// The `memory` lines of the topology, unchanged. A program with a name has none (SPEC 1.2).
    pub memories: Vec<MemoryLine>,
    /// The definitions of the `op` lines of the system.
    pub ops: Vec<Arc<OpDef>>,
    /// In the order of the system. All devices follow this order when they communicate.
    pub steps: Vec<Step>,
    /// Those of the returned values that this device holds, in the order of the system.
    pub returns: Vec<ValueName>,
}

impl DeviceProgram {
    pub fn type_of(&self, value: &ValueName) -> Option<&Type> {
        self.made().find(|v| v.name == *value).map(|v| &v.ty)
    }

    /// The values that this program makes, for whoever looks up many of them.
    pub fn values(&self) -> Values<'_> {
        let mut all = HashMap::new();
        for v in self.made() {
            all.entry(&v.name).or_insert(v);
        }
        Values { own: all, around: None }
    }

    /// What a line of another program makes is not here, and its name can mean something else.
    fn made(&self) -> impl Iterator<Item = &Value> {
        self.steps.iter().filter(|s| s.section == self.section).flat_map(|s| s.placed.instr.outs())
    }

    pub fn crew(&self, name: &Name) -> Result<&Crew, Error> {
        self.crews.iter().find(|c| c.name == *name).ok_or_else(|| Error::NoProgram { name: name.clone() })
    }

    /// The number of a device of the run within this program, which is the one that [`Machine`] uses.
    /// They are the same if the program has no name.
    pub fn local(&self, device: usize) -> Result<usize, Error> {
        let Some(name) = &self.section else { return Ok(device) };
        self.crew(name)?.devices.iter().position(|d| *d == device).ok_or_else(|| Error::NotRunning { device, name: name.clone() })
    }

    /// Also the instructions inside of loops, for [`Sizes::find`].
    pub fn instrs(&self) -> impl Iterator<Item = &Instr> {
        self.steps.iter().flat_map(|s| s.placed.every()).map(|p| &p.instr)
    }

    /// The program that runs if the axes with an upper bound have these sizes. It is not one that can be written to a file: an axis
    /// can be padded to the size that it has.
    pub fn with_sizes(&self, sizes: &Sizes) -> Result<DeviceProgram, SizesError> {
        let step = |s: &Step| Ok(Step { placed: Placed { binary: s.placed.binary.clone(), instr: sizes.instr(&s.placed.instr)? }, ..s.clone() });
        Ok(DeviceProgram { steps: self.steps.iter().map(step).collect::<Result<_, _>>()?, ..self.clone() })
    }
}

/// Made by [`DeviceProgram::values`], for whoever asks for every line: [`DeviceProgram::type_of`] looks at one line after the other.
pub struct Values<'a> {
    own: HashMap<&'a ValueName, &'a Value>,
    /// Those around a loop, if these are the values inside of it.
    around: Option<&'a Values<'a>>,
}

impl<'a> Values<'a> {
    pub fn get(&self, value: &ValueName) -> Option<&'a Value> {
        self.own.get(value).copied().or_else(|| self.around?.get(value))
    }

    /// `i` is one of the lines with these values, and `carried` its [`carried`](Instr::carried) values.
    pub fn inside<'b>(&'b self, i: &'b Instr, carried: &'b [Value]) -> Values<'b> {
        let made = i.bodies.iter().flat_map(|b| &b.lines).flat_map(|p| p.instr.outs());
        Values { own: made.chain(carried).map(|v| (&v.name, v)).collect(), around: Some(self) }
    }
}

/// One line of a device program: the line of the system, or the receiving side of a `send`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    /// The program that the line is from. On the sending side of a `move`, it is not the program of the device.
    pub section: Option<Name>,
    /// Unchanged. Its `after` can name instructions of other devices; this device does not wait for those.
    pub placed: Placed,
    /// This device gets the value from another one: a `send` that is written `recv`, or a `move` of its own program.
    pub receives: bool,
}

impl Step {
    /// The same on all devices.
    pub fn id(&self) -> InstrRef {
        self.placed.at_in(self.section.as_ref())
    }

    /// Also those that the lines inside of it read from outside.
    pub fn reads(&self) -> Vec<&ValueName> {
        match self.placed.instr.op.kind() {
            _ if self.receives => vec![],
            Kind::Move { x, .. } => vec![x],
            _ => self.placed.instr.reads(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Chip 1 of a program on chips 0 and 1; device 2 is the processor that prepares its input.
    pub(super) const SERVE: &str = "moonlet device program (provisional)
source fnv1a64:0000000000000000
section serve
devices prep on cpu 2
devices serve on chip 0 1  levels chip × 2
op twice x{*} → {*}

program
  pcie:mv1: move x from=prep → x : {tok:8} f64 @chip:1  after(prep/cpu:m1)
  chip:e1: twice x[tok] → y : {tok:8} f64 @chip:1  after(pcie:mv1)
  return y
";

    pub(super) fn serve() -> DeviceProgram {
        DeviceProgram::parse("t", SERVE).unwrap()
    }

    #[test]
    fn only_the_side_that_sends_reads() {
        let mut step = serve().steps.remove(0);
        assert_eq!(step.reads(), Vec::<&ValueName>::new());
        step.receives = false;
        assert_eq!(step.reads(), [&"x".parse().unwrap()]);
    }

    #[test]
    fn devices_are_counted_within_their_program() {
        let text = SERVE.replace("cpu 2", "cpu 0").replace("chip 0 1", "chip 1 2");
        let mut p = DeviceProgram::parse("t", &text).unwrap();
        assert_eq!([p.local(1).unwrap(), p.local(2).unwrap()], [0, 1]);
        assert!(matches!(p.local(0), Err(Error::NotRunning { device: 0, .. })));
        p.section = None;
        assert_eq!(p.local(2).unwrap(), 2);
    }

    /// The table gives what looking at the lines gives. The sending side of a `move` belongs to the other program, whose `x` is not
    /// the one here; and of two values with one name, which `split` never makes, the first counts.
    #[test]
    fn the_table_of_values_says_the_same_as_the_lines() {
        let text = "moonlet device program (provisional)
source fnv1a64:0000000000000000
section prep
devices prep on cpu 0
devices serve on chip 1 2  levels chip × 2

program
  cpu:ld1: load w ← ext → w : {tok:8} f64 ^
  serve/pcie:mv1: move w from=prep → x : {tok:8/chip} f64  after(cpu:ld1)
  cpu:e1: silu w[tok] → y : {tok:8} f64 ^  after(cpu:ld1)
  cpu:e2: convert w[tok] → y : {tok:8} f32 ^  after(cpu:ld1)
";
        let p = DeviceProgram::parse("t", text).unwrap();
        let values = p.values();
        let shown = |name: &str| {
            let name = name.parse().unwrap();
            assert_eq!(values.get(&name).map(|v| &v.ty), p.type_of(&name), "{name}");
            values.get(&name).map(|v| v.ty.to_string())
        };
        assert_eq!(["w", "x", "y", "z"].map(shown), [Some("{tok:8} f64 ^".to_string()), None, Some("{tok:8} f64 ^".to_string()), None]);
        assert_eq!(p.members_with(&p.steps[1], 0, &values).unwrap(), Some(vec![0, 1, 2]));
    }
}
