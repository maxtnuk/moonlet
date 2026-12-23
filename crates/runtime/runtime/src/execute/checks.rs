//! What a device cannot do, found before the program starts.

use super::line::Line;
use super::rounds::Around;
use crate::compute::format;
use crate::store::supports;
use crate::{whole_shape, Compute, Device, Error, Reason, Share, Tensor, Unsupported};
use moonlet::memory::Piece;
use moonlet::ops::Kind;
use moonlet::Value;
use moonlet_split::{carried, DeviceProgram, Machine, Values};

/// The instructions that `device` cannot execute, each with the reason. The backend decides about those that are computed and
/// about collectives.
pub fn unsupported(program: &DeviceProgram, device: usize, backend: &dyn Device) -> Vec<Unsupported> {
    refused(program, &program.values(), device, backend)
}

pub(super) fn refused(program: &DeviceProgram, values: &Values, device: usize, backend: &dyn Device) -> Vec<Unsupported> {
    let around = Around { machine: &program.machine, values, rounds: &[] };
    program.steps.iter().flat_map(|s| refused_line(program, Line { id: s.id(), instr: &s.placed.instr, step: Some(s) }, around, device, backend)).collect()
}

/// The line itself, or those inside of it. Whether a line is supported is the same in every round.
fn refused_line(program: &DeviceProgram, line: Line, around: Around, device: usize, backend: &dyn Device) -> Vec<Unsupported> {
    let i = line.instr;
    let supported = || -> Result<(), Reason> {
        i.reads().into_iter().chain(i.outs().map(|o| &o.name)).filter_map(|v| around.values.get(v)).try_for_each(|v| reachable(v, backend))?;
        i.outs().try_for_each(|v| storable(v, backend))?;
        i.outs().try_for_each(|v| fits(v, program, around.machine, backend))?;
        match i.op.kind() {
            Kind::Load { .. } => {
                whole_shape(&i.out.ty)?;
                around.machine.local_shape(&i.out.ty)?;
            }
            Kind::Send { .. } | Kind::Move { .. } => drop(line.group(program, device, around.values)?),
            Kind::Loop { .. } => i.outs().try_for_each(|v| around.machine.local_shape(&v.ty).map(drop))?,
            Kind::Collective(_) => {
                backend.exchange(&i.op)?.supports(&i.op)?;
                line.group(program, device, around.values)?;
            }
            Kind::Compute => {
                let c = Compute::line(around.machine, line.id.clone(), i, program.local(device)?, |v| around.values.get(v))?;
                if backend.backend().is_some() { backend.supports(&c)? } else { supports(backend, &c)? }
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
    body.lines.iter().flat_map(|p| refused_line(program, Line::inside(program, p), around, device, backend)).collect()
}

/// Whether the device has the memory that a value is in, or imitates it.
fn reachable(v: &Value, backend: &dyn Device) -> Result<(), Error> {
    if backend.backend().is_some_and(|b| b.imitates_memories()) {
        return Ok(());
    }
    let known = backend.memories();
    let Some(memory) = v.ty.memory.as_ref().filter(|m| !known.contains(m)) else { return Ok(()) };
    let (value, memory) = (v.name.clone(), memory.clone());
    Err(if known.is_empty() { Error::Memory { value, memory } } else { Error::OtherMemory { value: value.into(), memory, known: known.into() } })
}

/// Whether a value alone has room in its memory. Whether all values together have is found when the program runs: only the device knows how many
/// places it needs. A memory that is only imitated has room for everything.
fn fits(v: &Value, program: &DeviceProgram, machine: &Machine, backend: &dyn Device) -> Result<(), Error> {
    let shares = if backend.backend().is_some() { vec![] } else { Share::all(program) };
    // a shape that is not known is the matter of others
    let (Some(share), Ok(shape)) = (Share::find(&shares, v.ty.memory.as_ref()), machine.local_shape(&v.ty)) else { return Ok(()) };
    let piece = Piece { axes: v.ty.axes.iter().zip(shape).map(|(a, n)| (&a.name, n as u64)).collect(), elem: &v.ty.elem };
    share.room(0, piece.bytes())
}

/// Whether the backend knows the element type of a value, and that has a 0 if there are padded cells.
fn storable(v: &Value, backend: &dyn Device) -> Result<(), Error> {
    let format = format(backend, &v.ty)?;
    if v.ty.axes.iter().any(|a| a.size.is_padded()) {
        // one group of cells that share a scale
        let block = v.ty.elem.dtype.block();
        let cells = v.ty.axes.iter().map(|a| if v.ty.elem.along.as_ref() == Some(&a.name) { block } else { 1 }).collect();
        format.check(&Tensor::full(cells, 0.0)).map_err(|_| Error::NoZero { value: v.name.clone(), dtype: v.ty.elem.to_string() })?;
    }
    Ok(())
}
