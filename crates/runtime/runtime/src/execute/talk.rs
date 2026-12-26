//! What a device sends and receives for one line.

use super::line::{moved, Line};
use super::rounds::Around;
use super::Ready;
use crate::store::fits;
use crate::{Call, Error, Exchange, Format, Meeting, Reason, Tensor, Transport};
use moonlet::ops::Kind;
use moonlet::{Instr, InstrRef, ValueName};
use moonlet_split::{DeviceProgram, Machine, Step, Values};
use std::collections::HashMap;

/// The communication of one line, with all that it needs from the device that computes. So another thread can do it.
pub(super) struct Talk<'t> {
    id: InstrRef,
    instr: &'t Instr,
    step: Option<&'t Step>,
    receives: bool,
    group: Vec<usize>,
    device: usize,
    /// The format of the first result.
    format: Format<'t>,
    collective: Option<Collective<'t>>,
    program: &'t DeviceProgram,
    machine: &'t Machine,
    values: &'t Values<'t>,
}

struct Collective<'t> {
    exchange: &'t dyn Exchange,
    /// The format of the first value read.
    sent: Format<'t>,
    results: Vec<Format<'t>>,
}

impl<'t> Talk<'t> {
    /// An error if the line is not communication, or if the device cannot do it.
    pub fn new(ready: &'t Ready<'_>, line: &Line<'t>, around: Around<'t>) -> Result<Talk<'t>, Reason> {
        let (i, values) = (line.instr, around.values);
        let on = |ty| Format::on(ready.backend, ty);
        let collective = match i.op.kind() {
            Kind::Collective(_) => Some(Collective {
                exchange: ready.backend.exchange(&i.op)?,
                sent: on(Meeting::inputs(values, i)?.first().ok_or(Error::NothingRead)?)?,
                results: i.outs().map(|o| on(&o.ty)).collect::<Result<_, _>>()?,
            }),
            Kind::Send { .. } | Kind::Move { .. } => None,
            _ => return Err(Error::NotCommunication.into()),
        };
        let group = line.group(ready, values)?.ok_or(Error::NotCommunication)?;
        let (id, receives, format) = (around.name(&line.id), line.receives(), on(&i.out.ty)?);
        Ok(Talk { id, instr: i, step: line.step, receives, group, device: ready.device, format, collective, program: ready.program, machine: around.machine, values })
    }

    /// Like [`Talk::run`], if the values that the line reads are at hand already.
    pub fn over(&self, inputs: &HashMap<&ValueName, Tensor>, net: &mut dyn Transport) -> Result<Vec<Tensor>, Reason> {
        let mut get = |v: &ValueName| inputs.get(v).cloned().ok_or_else(|| Error::NotHere { value: v.clone() }.into());
        let made = self.run(&mut get, net)?;
        fits(self.instr, &made, self.machine)?;
        Ok(made)
    }

    /// The values that the line makes on this device: an empty list for the sending side of a message. `get` gives the values that it reads.
    pub fn run(&self, get: &mut dyn FnMut(&ValueName) -> Result<Tensor, Reason>, net: &mut dyn Transport) -> Result<Vec<Tensor>, Reason> {
        let (i, group) = (self.instr, &self.group[..]);
        let call = Call { id: &self.id, group, device: self.device, format: self.format };
        let shape = || self.machine.local_shape(&i.out.ty);
        match i.op.kind() {
            Kind::Send { .. } if self.receives => Ok(vec![net.recv(&call, &shape()?)?]),
            Kind::Send { x, .. } => net.send(&call, &get(x)?).map(|()| vec![]),
            Kind::Move { .. } if self.receives => Ok(vec![net.recv(&Call { group: &[group[0], self.device], ..call }, &shape()?)?]),
            Kind::Move { x, .. } => {
                let (x, step) = (get(x)?, self.step.ok_or(Error::NotCommunication)?);
                // neighbours that get the same block get the same message
                for same in moved(self.program, step, self.device)?.chunk_by(|a, b| a.1 == b.1) {
                    let to: Vec<_> = same.iter().map(|(d, _)| *d).collect();
                    net.send_to_each(&call, &to, &x.part(&same[0].1))?;
                }
                Ok(vec![])
            }
            _ => {
                let c = self.collective.as_ref().ok_or(Error::NotCommunication)?;
                let m = Meeting::new(self.program, self.machine, self.values, i, Call { format: c.sent, ..call })?;
                let inputs = i.op.inputs().into_iter().map(get).collect::<Result<Vec<_>, _>>()?;
                let made = c.exchange.run(&m, &inputs.iter().collect::<Vec<_>>(), net)?;
                round(made, &c.results)
            }
        }
    }
}

/// Rounds the results of a line to their element types. The only place where computed numbers are rounded, besides the sums of a loop.
pub(super) fn round(made: Vec<Tensor>, formats: &[Format]) -> Result<Vec<Tensor>, Reason> {
    if made.len() != formats.len() {
        return Err(Error::Results { found: made.len(), expected: formats.len() }.into());
    }
    formats.iter().zip(made).map(|(f, x)| Ok(f.round(x)?)).collect()
}
