//! One line, and what the sending device of a `move` gives away.

use super::Ready;
use crate::{block, Block, Error};
use moonlet::{Instr, InstrRef, Placed};
use moonlet_split::{DeviceProgram, Step, Values};

/// A line of the program, or of a loop in it.
pub(super) struct Line<'a> {
    pub id: InstrRef,
    pub instr: &'a Instr,
    /// Only outside of loops: in a loop there is no `send` and no `move` (LP5).
    pub step: Option<&'a Step>,
}

impl<'a> Line<'a> {
    pub fn of(s: &'a Step) -> Line<'a> {
        Line { id: s.id(), instr: &s.placed.instr, step: Some(s) }
    }

    pub fn inside(program: &DeviceProgram, p: &'a Placed) -> Line<'a> {
        Line { id: InstrRef { section: program.section.clone(), binary: p.binary.clone(), id: p.instr.id.clone() }, instr: &p.instr, step: None }
    }

    pub fn group(&self, ready: &Ready, values: &Values) -> Result<Option<Vec<usize>>, moonlet_split::Error> {
        match self.step {
            Some(s) => ready.program.members_with(s, ready.device, values),
            None => ready.program.group_with(self.instr, ready.device, values),
        }
    }

    pub fn receives(&self) -> bool {
        self.step.is_some_and(|s| s.receives)
    }
}

/// What `device` gives away in a `move` that it sends: the number of every receiver, and the block of the whole value for it.
/// The sender is the only device of its program, so it has the whole value.
pub fn moved(program: &DeviceProgram, s: &Step, device: usize) -> Result<Vec<(usize, Block)>, Error> {
    let group = program.members(s, device)?.ok_or(Error::NotCommunication)?;
    let to = program.crew(s.section.as_ref().ok_or(moonlet_split::Error::Unnamed)?)?;
    let receivers = to.devices.iter().enumerate().filter(|(_, d)| group[1..].contains(d));
    receivers.map(|(k, d)| Ok((*d, block(&to.machine, &s.placed.instr.out.ty, k)?))).collect()
}
