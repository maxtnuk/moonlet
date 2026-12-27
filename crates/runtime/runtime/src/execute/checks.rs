//! What a device cannot do, found before the program starts.

use super::line::Line;
use super::rounds::Around;
use super::Ready;
use crate::store::Stored;
use crate::{whole_shape, Compute, Device, Error, Format, Inputs, Reason, Share, Tensor, Unsupported};
use moonlet::memory::Piece;
use moonlet::ops::Kind;
use moonlet::Value;
use moonlet_split::{DeviceProgram, Machine};

impl Unsupported {
    /// The instructions of `program` that `device` cannot execute, each with the reason. The backend decides about those that are computed and
    /// about collectives.
    pub fn of(program: &DeviceProgram, device: usize, backend: &dyn Device) -> Vec<Unsupported> {
        Ready::unchecked(program, device, backend, Inputs::Pieces(&[])).refused(true)
    }

    /// The instructions that stay refused whatever sizes the axes with an upper bound get. A backend may decide by the sizes, so it is not asked
    /// about a line
    /// with such an axis: only an element type or a memory that the device does not have is a reason then. For who does not know the sizes yet;
    /// [`Unsupported::of`] says the rest when they are known.
    pub fn at_any_size(program: &DeviceProgram, device: usize, backend: &dyn Device) -> Vec<Unsupported> {
        Ready::unchecked(program, device, backend, Inputs::Pieces(&[])).refused(false)
    }
}

impl Ready<'_> {
    /// If not `sized`, only the instructions that [`Unsupported::at_any_size`] gives.
    pub(super) fn refused(&self, sized: bool) -> Vec<Unsupported> {
        let around = Around { machine: &self.program.machine, values: &self.values, rounds: &[] };
        self.program.steps.iter().flat_map(|s| self.refused_line(Line { id: s.id(), instr: &s.placed.instr, step: Some(s) }, around, sized)).collect()
    }

    /// The line itself if it is refused, or the lines inside of it that are. Whether a line is supported is the same in every round.
    fn refused_line(&self, line: Line, around: Around, sized: bool) -> Vec<Unsupported> {
        let i = line.instr;
        if let Err(reason) = self.supported(&line, around, sized) {
            return vec![Unsupported { line: line.id, instruction: i.op.mnemonic().to_string(), reason }];
        }
        let (Kind::Loop { rounds, .. }, Some(body)) = (i.op.kind(), i.bodies.first()) else { return vec![] };
        let (carried, machine) = (i.carried(), around.machine.in_round(&rounds.name, rounds.count, 0));
        let values = around.values.inside(i, &carried);
        let around = Around { machine: &machine, values: &values, ..around };
        body.lines.iter().flat_map(|p| self.refused_line(Line::inside(self.program, p), around, sized)).collect()
    }

    fn supported(&self, line: &Line, around: Around, sized: bool) -> Result<(), Reason> {
        let Ready { program, device, backend, .. } = *self;
        let i = line.instr;
        let values: Vec<_> = i.reads().into_iter().chain(i.outs().map(|o| &o.name)).filter_map(|v| around.values.get(v)).collect();
        values.iter().try_for_each(|v| self.reachable(v))?;
        if !sized && values.iter().flat_map(|v| &v.ty.axes).any(|a| a.size.bound().is_some()) {
            return Ok(i.outs().try_for_each(|v| Format::on(backend, &v.ty).map(drop))?);
        }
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
        // this is only about room: that a type has no shape is not said here
        let (Some(share), Ok(shape)) = (Share::find(&shares, v.ty.memory.as_ref()), machine.local_shape(&v.ty)) else { return Ok(()) };
        let piece = Piece { axes: v.ty.axes.iter().zip(shape).map(|(a, n)| (&a.name, n as u64)).collect(), elem: &v.ty.elem };
        share.check_fits(0, piece.bytes())
    }

    /// Whether the backend knows the element type of a value, and that has a 0 if there are padded cells.
    fn storable(&self, v: &Value) -> Result<(), Error> {
        let format = Format::on(self.backend, &v.ty)?;
        if v.ty.is_padded() {
            // one group of cells that share a scale
            let block = v.ty.elem.dtype.block_size();
            let cells = v.ty.axes.iter().map(|a| if v.ty.elem.along.as_ref() == Some(&a.name) { block } else { 1 }).collect();
            format.check(&Tensor::full(cells, 0.0)).map_err(|_| Error::NoZero { value: v.name.clone(), dtype: v.ty.elem.to_string() })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{standard_codec, Codec, CodecError, Store};
    use moonlet::DType;
    use test_case::test_case;

    /// Has only `f32`, no `mul`, and no value of more than four cells.
    struct Small;

    impl Device for Small {
        fn name(&self) -> &str {
            "small"
        }
        fn supports(&self, c: &Compute) -> Result<(), Reason> {
            if c.op.mnemonic() == "mul" {
                return Err("no mul".into());
            }
            let cells: usize = c.machine.local_shape(c.out)?.iter().product();
            if cells > 4 { Err(format!("{cells} cells").into()) } else { Ok(()) }
        }
        fn codec(&self, dtype: &dyn DType) -> Result<&dyn Codec, CodecError> {
            if dtype.name() == "f32" { standard_codec(dtype) } else { Err(CodecError::Other(format!("no {}", dtype.name()))) }
        }
        fn open<'a>(&'a self, _: &[Share<'a>]) -> Result<Box<dyn Store + 'a>, Reason> {
            unreachable!()
        }
    }

    /// `x` has up to five cells, and `w` has four.
    #[test_case("silu x[t] → y : {t:..5} f32 ^" => ""; "it can run with four cells")]
    #[test_case("mul x[t], x[t] → y : {t:..5} f32 ^" => ""; "nobody asks before the size is known")]
    #[test_case("convert x[t] → y : {t:..5} f64 ^" => "chip:e1: convert: no f64"; "an element type is refused at every size")]
    #[test_case("silu x[t] → y : {t:..5} f32 ^ in l1" => "chip:e1: silu: `y` is in `l1`, and this device has only the default memory"; "a memory too")]
    #[test_case("mul w[h], w[h] → y : {h:4} f32 ^" => "chip:e1: mul: no mul"; "a line without such an axis")]
    #[test_case("mul w[h], x[t] → y : {h:4, t:..5} f32 ^" => ""; "one with such an axis in an operand")]
    fn refused_at_any_size(line: &str) -> String {
        let text = format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × 1\nmemory l1 of chip  scratchpad size=1KiB\n\nprogram\n  chip:ld1: load x ← ext → x : {{t:..5}} f32 ^\n  chip:ld2: load w ← ext → w : {{h:4}} f32 ^\n  chip:e1: {line}\n  return y\n");
        let p = DeviceProgram::parse("t", &text).unwrap();
        Unsupported::at_any_size(&p, 0, &Small).iter().map(|u| u.to_string()).collect::<Vec<_>>().join("; ")
    }
}
