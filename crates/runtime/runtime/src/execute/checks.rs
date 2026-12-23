//! What a device cannot do, found before the program starts.

use super::line::Line;
use super::rounds::Around;
use super::Ready;
use crate::store::Stored;
use crate::{whole_shape, Compute, Device, Error, Format, Inputs, Reason, Share, Tensor, Unsupported};
use moonlet::memory::Piece;
use moonlet::ops::Kind;
use moonlet::Value;
use moonlet_split::{carried, DeviceProgram, Machine};

impl Unsupported {
    /// The instructions of `program` that `device` cannot execute, each with the reason. The backend decides about those that are computed and
    /// about collectives.
    pub fn of(program: &DeviceProgram, device: usize, backend: &dyn Device) -> Vec<Unsupported> {
        Ready::unchecked(program, device, backend, Inputs::Pieces(&[])).refused()
    }
}

impl Ready<'_> {
    /// The instructions that the device cannot execute.
    pub(super) fn refused(&self) -> Vec<Unsupported> {
        let around = Around { machine: &self.program.machine, values: &self.values, rounds: &[] };
        self.program.steps.iter().flat_map(|s| self.refused_line(Line { id: s.id(), instr: &s.placed.instr, step: Some(s) }, around)).collect()
    }

    /// The line itself, or those inside of it. Whether a line is supported is the same in every round.
    fn refused_line(&self, line: Line, around: Around) -> Vec<Unsupported> {
        let Ready { program, device, backend, .. } = *self;
        let i = line.instr;
        let supported = || -> Result<(), Reason> {
            i.reads().into_iter().chain(i.outs().map(|o| &o.name)).filter_map(|v| around.values.get(v)).try_for_each(|v| self.reachable(v))?;
            i.outs().try_for_each(|v| self.storable(v))?;
            i.outs().try_for_each(|v| self.fits(v, around.machine))?;
            match i.op.kind() {
                Kind::Load { .. } => {
                    whole_shape(&i.out.ty)?;
                    around.machine.local_shape(&i.out.ty)?;
                }
                Kind::Send { .. } | Kind::Move { .. } => drop(line.group(self, around.values)?),
                Kind::Loop { .. } => i.outs().try_for_each(|v| around.machine.local_shape(&v.ty).map(drop))?,
                Kind::Collective(_) => {
                    backend.exchange(&i.op)?.supports(&i.op)?;
                    line.group(self, around.values)?;
                }
                Kind::Compute => {
                    let c = Compute::line(around.machine, line.id.clone(), i, program.local(device)?, |v| around.values.get(v))?;
                    if backend.backend().is_some() { backend.supports(&c)? } else { Stored::supports(backend, &c)? }
                }
            }
            Ok(())
        };
        if let Err(reason) = supported() {
            return vec![Unsupported { line: line.id, instruction: i.op.mnemonic().to_string(), reason }];
        }
        let (Kind::Loop { rounds, .. }, Some(body)) = (i.op.kind(), i.bodies.first()) else { return vec![] };
        let (carried, machine) = (carried(i), around.machine.in_round(&rounds.name, rounds.count, 0));
        let values = around.values.inside(i, &carried);
        let around = Around { machine: &machine, values: &values, ..around };
        body.lines.iter().flat_map(|p| self.refused_line(Line::inside(program, p), around)).collect()
    }

    /// Whether the device has the memory that a value is in, or imitates it.
    fn reachable(&self, v: &Value) -> Result<(), Error> {
        if self.backend.backend().is_some_and(|b| b.imitates_memories()) {
            return Ok(());
        }
        let known = self.backend.memories();
        let Some(memory) = v.ty.memory.as_ref().filter(|m| !known.contains(m)) else { return Ok(()) };
        let (value, memory) = (v.name.clone(), memory.clone());
        Err(if known.is_empty() { Error::Memory { value, memory } } else { Error::OtherMemory { value: value.into(), memory, known: known.into() } })
    }

    /// Whether a value alone has room in its memory. Whether all values together have is found when the program runs: only the device knows how many
    /// places it needs. A memory that is only imitated has room for everything.
    fn fits(&self, v: &Value, machine: &Machine) -> Result<(), Error> {
        let shares = if self.backend.backend().is_some() { vec![] } else { Share::all(self.program) };
        // a shape that is not known is the matter of others
        let (Some(share), Ok(shape)) = (Share::find(&shares, v.ty.memory.as_ref()), machine.local_shape(&v.ty)) else { return Ok(()) };
        let piece = Piece { axes: v.ty.axes.iter().zip(shape).map(|(a, n)| (&a.name, n as u64)).collect(), elem: &v.ty.elem };
        share.room(0, piece.bytes())
    }

    /// Whether the backend knows the element type of a value, and that has a 0 if there are padded cells.
    fn storable(&self, v: &Value) -> Result<(), Error> {
        let format = Format::on(self.backend, &v.ty)?;
        if v.ty.axes.iter().any(|a| a.size.is_padded()) {
            // one group of cells that share a scale
            let block = v.ty.elem.dtype.block();
            let cells = v.ty.axes.iter().map(|a| if v.ty.elem.along.as_ref() == Some(&a.name) { block } else { 1 }).collect();
            format.check(&Tensor::full(cells, 0.0)).map_err(|_| Error::NoZero { value: v.name.clone(), dtype: v.ty.elem.to_string() })?;
        }
        Ok(())
    }
}
