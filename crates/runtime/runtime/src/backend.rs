//! The interface for kinds of devices.

use crate::place::{actual, block, cells, fill_value, Block};
use crate::{standard_codec, standard_exchange, Codec, CodecError, Exchange, Format, Tensor};
use moonlet::ops::Kind;
use moonlet::{DType, InstrRef, Op, Operand, Type, Value, ValueName};
use moonlet_split::{DeviceProgram, Machine, Step};
use std::ops::Range;

/// A kind of device: executes compute instructions on the values of one device.
///
/// The executor does `load`, `send` and `move` itself.
///
/// **Padding.** A piece can have padded cells: its type says so, `h:5▹8{0}`, and [`Compute::actual`] says which cells are not
/// padding. Every backend must leave them out of what it computes:
///
/// - The other cells of a result are what they would be without padding.
/// - The padded cells of a result are the 0 that its type says, also where the formula gives something else for 0, as for `add`,
///   `softmax` or an index. [`Compute::fill_padding`] writes it.
///
/// **Element types.** Every value is a [`Tensor`] of `f64`, whatever its element type is. The executor rounds each result once
/// to the element type of its value ([`Format::round`]), so a backend computes as if there were only `f64`.
///
/// Later instructions rely on the padding. Nothing looks at it during a run, but [`check_rules`](crate::check_rules) finds a
/// backend that does otherwise.
pub trait Backend {
    /// The name to use in messages.
    fn name(&self) -> &str;

    /// Whether [`run`](Backend::run) can execute this instruction; if not, why. Asked about every instruction before a run starts.
    fn supports(&self, c: &Compute) -> Result<(), String>;

    /// Executes one instruction. `inputs` are the local pieces, in the order of `c.inputs`; the result is the local piece of `c.out`.
    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Tensor, String>;

    /// Executes one instruction and returns all its results. Only a backend that supports instructions with several results
    /// has to implement this; [`Kernels`](crate::Kernels) does.
    fn run_all(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, String> {
        Ok(vec![self.run(c, inputs)?])
    }

    /// How a collective instruction is executed, or why it cannot be. Without an implementation: `all_reduce` and `all_gather`.
    fn exchange(&self, op: &Op) -> Result<&dyn Exchange, String> {
        standard_exchange(op)
    }

    /// How values of an element type are stored, or why they cannot be. Without an implementation: the standard element types.
    fn codec(&self, dtype: &dyn DType) -> Result<&dyn Codec, CodecError> {
        standard_codec(dtype)
    }
}

/// The format of the values of a type on this backend.
pub(crate) fn format<'a>(backend: &'a dyn Backend, ty: &'a Type) -> Result<Format<'a>, CodecError> {
    Ok(Format::new(ty, backend.codec(&*ty.elem.dtype)?))
}

/// One compute instruction as one device sees it.
pub struct Compute<'a> {
    pub id: InstrRef,
    pub op: &'a Op,
    /// The values read, as they are held on the device.
    pub inputs: Vec<&'a Value>,
    /// The type of the result, or of the first one.
    pub out: &'a Type,
    /// The types of the other results.
    pub more: Vec<&'a Type>,
    pub(crate) machine: &'a Machine,
    /// Its number within the program.
    pub(crate) device: usize,
}

impl<'a> Compute<'a> {
    /// A line of `program` as `device` sees it; the number is that of the run. An error if it is not a compute instruction, or if
    /// the program does not make a value that it reads.
    pub fn new(program: &'a DeviceProgram, step: &'a Step, device: usize) -> Result<Compute<'a>, String> {
        let i = &step.placed.instr;
        let (op, Kind::Compute(_)) = (&i.op, i.op.kind()) else { return Err(format!("not a compute instruction: {}", i.op)) };
        let outputs = program.steps.iter().filter(|s| s.section == program.section).flat_map(|s| s.placed.instr.outs());
        let made = |v: &ValueName| outputs.clone().find(|o| o.name == *v).ok_or_else(|| format!("no instruction of this program makes {v}"));
        let inputs = i.op.inputs().into_iter().map(made).collect::<Result<_, _>>()?;
        let more = i.more.iter().map(|o| &o.ty).collect();
        Ok(Compute { id: step.id(), op, inputs, out: &i.out.ty, more, machine: &program.machine, device: program.local(device).map_err(|e| e.to_string())? })
    }

    /// The block of the whole value that this device holds, padding included.
    pub fn block(&self, ty: &Type) -> Result<Vec<Range<usize>>, String> {
        block(self.machine, ty, self.device)
    }

    /// The cells of the local piece of a value that are not padding, one range per axis: everything if the type has no padding.
    pub fn actual(&self, ty: &Type) -> Result<Block, String> {
        Ok(actual(ty, &self.block(ty)?))
    }

    /// Writes into the padded cells of all results what their types say, normally 0.
    pub fn fill_padding(&self, mut made: Vec<Tensor>) -> Result<Vec<Tensor>, String> {
        for (x, ty) in made.iter_mut().zip([self.out].into_iter().chain(self.more.iter().copied())) {
            let (shape, cells) = (self.machine.local_shape(ty).map_err(|e| e.to_string())?, self.actual(ty)?);
            if x.shape() != shape {
                return Err(format!("a result has the shape {:?} instead of {shape:?}, which is {ty}", x.shape()));
            }
            if cells.iter().zip(&shape).any(|(r, n)| r.len() < *n) {
                let mut filled = Tensor::full(shape.clone(), fill_value(ty)?);
                filled.put(&vec![0; shape.len()], &x.block(&cells));
                *x = filled;
            }
        }
        Ok(made)
    }

    /// The part of the local piece that an operand reads: `x[hidden/chip]` reads all of a piece that is split like that, and
    /// this device's part of an axis that is whole on the device.
    pub fn reads(&self, x: &Operand) -> Result<Vec<Range<usize>>, String> {
        let ty = &self.inputs.iter().find(|v| v.name == x.value).ok_or_else(|| format!("{} is not an input", x.value))?.ty;
        let local = self.machine.local_shape(ty).map_err(|e| e.to_string())?;
        let axes = ty.axes.iter().zip(&x.axes).zip(local).map(|((held, read), n)| match held.split == read.split {
            true => Ok(0..n),
            false if held.split.is_empty() => cells(self.machine, n, &read.split, self.device),
            false => Err(format!("{} is already split and cannot be cut again", held.name)),
        });
        axes.collect()
    }
}
