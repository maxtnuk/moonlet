//! The interface for kinds of devices.

use crate::held::whole;
use crate::moves::operand;
use crate::place::{actual, block, cells, Block};
use crate::{standard_codec, standard_exchange, Codec, CodecError, Device, Error, Exchange, Format, PlaceError, Reason, Tensor};
use moonlet::ops::Kind;
use moonlet::{DType, Instr, InstrRef, Op, Operand, Type, Value, ValueName};
use moonlet_split::{DeviceProgram, Machine, Step, Values};
use std::borrow::Cow;
use std::ops::Range;

/// A kind of device: executes compute instructions on the values of one device.
///
/// The values are in the memory of the host. If they are to stay in a memory of the device, implement [`Device`] instead.
///
/// The executor does `load`, `send` and `move` itself.
///
/// **Padding.** A piece can have padded cells: its type says so, `h:5▹8`, and [`Compute::actual`] says which cells are not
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
    fn supports(&self, c: &Compute) -> Result<(), Reason>;

    /// Executes one instruction. `inputs` are the local pieces, in the order of `c.inputs`; the result is the local piece of `c.out`.
    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Tensor, Reason>;

    /// Executes one instruction and returns all its results. Only a backend that supports instructions with several results
    /// has to implement this; [`Kernels`](crate::Kernels) does.
    fn run_all(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
        Ok(vec![self.run(c, inputs)?])
    }

    /// Like [`run_all`](Backend::run_all), and the inputs belong to this call. If nobody reads an input later, under any name, its cells are not shared, and
    /// [`Tensor::data_mut`] changes them without a copy. So a result can take the place of an input; if the cells are shared, it copies them
    /// first, and the result is the same.
    fn run_over(&self, c: &Compute, inputs: Vec<Tensor>) -> Result<Vec<Tensor>, Reason> {
        self.run_all(c, &inputs.iter().collect::<Vec<_>>())
    }

    /// How a collective instruction is executed, or why it cannot be. Without an implementation: `all_reduce` and `all_gather`.
    fn exchange(&self, op: &Op) -> Result<&dyn Exchange, Reason> {
        Ok(standard_exchange(op)?)
    }

    /// How values of an element type are stored, or why they cannot be. Without an implementation: the standard element types.
    fn codec(&self, dtype: &dyn DType) -> Result<&dyn Codec, CodecError> {
        standard_codec(dtype)
    }

    /// Whether values `in` a memory of the topology may be with all others in the memory of the host, whatever its name is. The results
    /// are the same, but nothing keeps to the size of that memory, and times say nothing about it. So whoever says yes should tell its
    /// user. Without an implementation: no, and a program with such values is refused before it starts.
    fn imitates_memories(&self) -> bool {
        false
    }
}

impl<B: Backend + ?Sized> Backend for &B {
    fn name(&self) -> &str {
        (**self).name()
    }

    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        (**self).supports(c)
    }

    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Tensor, Reason> {
        (**self).run(c, inputs)
    }

    fn run_all(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
        (**self).run_all(c, inputs)
    }

    fn run_over(&self, c: &Compute, inputs: Vec<Tensor>) -> Result<Vec<Tensor>, Reason> {
        (**self).run_over(c, inputs)
    }

    fn exchange(&self, op: &Op) -> Result<&dyn Exchange, Reason> {
        (**self).exchange(op)
    }

    fn codec(&self, dtype: &dyn DType) -> Result<&dyn Codec, CodecError> {
        (**self).codec(dtype)
    }

    fn imitates_memories(&self) -> bool {
        (**self).imitates_memories()
    }
}

/// The format of the values of a type on this backend.
pub(crate) fn format<'a>(backend: &'a dyn Device, ty: &'a Type) -> Result<Format<'a>, CodecError> {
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

/// The sizes that a device with memory of its own gets for one instruction, see [`Compute::shapes`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Shapes {
    pub inputs: Vec<Vec<usize>>,
    pub results: Vec<Vec<usize>>,
}

impl<'a> Compute<'a> {
    /// A line of `program` as `device` sees it; the number is that of the run. An error if it is not a compute instruction, or if
    /// the program does not make a value that it reads.
    pub fn new(program: &'a DeviceProgram, step: &'a Step, device: usize) -> Result<Compute<'a>, Error> {
        let made = |v: &ValueName| program.steps.iter().filter(|s| s.section == program.section).flat_map(|s| s.placed.instr.outs()).find(|o| o.name == *v);
        Compute::line(&program.machine, step.id(), &step.placed.instr, program.local(device)?, made)
    }

    /// Like [`Compute::new`], for whoever does this for many lines. `values` are those of `program`.
    pub fn with(program: &'a DeviceProgram, step: &'a Step, device: usize, values: &Values<'a>) -> Result<Compute<'a>, Error> {
        Compute::line(&program.machine, step.id(), &step.placed.instr, program.local(device)?, |v| values.get(v))
    }

    /// `device` is the number within the program.
    pub(crate) fn line(machine: &'a Machine, id: InstrRef, i: &'a Instr, device: usize, made: impl Fn(&ValueName) -> Option<&'a Value>) -> Result<Compute<'a>, Error> {
        let (op, Kind::Compute) = (&i.op, i.op.kind()) else { return Err(Error::NotCompute { op: i.op.to_string() }) };
        let input = |v: &ValueName| made(v).ok_or_else(|| moonlet_split::Error::NotMade { value: v.clone() });
        let inputs = i.op.inputs().into_iter().map(input).collect::<Result<_, _>>()?;
        let more = i.more.iter().map(|o| &o.ty).collect();
        Ok(Compute { id, op, inputs, out: &i.out.ty, more, machine, device })
    }

    /// The block of the whole value that this device holds, padding included.
    pub fn block(&self, ty: &Type) -> Result<Vec<Range<usize>>, PlaceError> {
        block(self.machine, ty, self.device)
    }

    /// The cells of the local piece of a value that are not padding, one range per axis: everything if the type has no padding.
    pub fn actual(&self, ty: &Type) -> Result<Block, PlaceError> {
        Ok(actual(ty, &self.block(ty)?))
    }

    /// How many cells [`Store::run`](crate::Store::run) gets along the axes of every operand, and of every result: only those that this
    /// device reads or writes, without padding. The axes are in the order of the types.
    ///
    /// For a device that has to know before the run whether it can do this. There is nothing here about where the cells will be, or how far
    /// apart: that is known only in `run`. And in a loop over pieces, a round can have fewer cells than the first one, which is the only one
    /// that [`Device::supports`](crate::Device::supports) is asked about.
    pub fn shapes(&self) -> Result<Shapes, Error> {
        let inputs = self.inputs.iter().enumerate().map(|(k, v)| Ok(operand(self, k, &whole(self.machine, &v.ty)?)?.shape()));
        let results = [self.out].into_iter().chain(self.more.iter().copied()).map(|ty| Ok(self.actual(ty)?.iter().map(|r| r.len()).collect()));
        Ok(Shapes { inputs: inputs.collect::<Result<_, Error>>()?, results: results.collect::<Result<_, Error>>()? })
    }

    /// Writes into the padded cells of all results 0. Most kernels end with this, so it gives the
    /// same kind of error as they do.
    pub fn fill_padding(&self, mut made: Vec<Tensor>) -> Result<Vec<Tensor>, Reason> {
        for (x, ty) in made.iter_mut().zip([self.out].into_iter().chain(self.more.iter().copied())) {
            let (shape, cells) = (self.machine.local_shape(ty)?, self.actual(ty)?);
            if x.shape() != shape {
                return Err(Error::ResultShape { found: x.shape().to_vec(), expected: shape, ty: ty.clone().into() }.into());
            }
            if cells.iter().zip(&shape).any(|(r, n)| r.len() < *n) {
                let mut filled = Tensor::full(shape.clone(), 0.0);
                filled.put(&vec![0; shape.len()], &x.block(&cells));
                *x = filled;
            }
        }
        Ok(made)
    }

    /// The cells of operand `k` that this device reads, from the `inputs` that [`Backend::run`] gets: all of the local piece, or a copy
    /// of a part of it. See [`Compute::reads`]. Gives the same kind of error as a kernel does. Panics if there is no such operand.
    ///
    /// ```
    /// use moonlet_runtime::{Compute, Kernels, Reason, Tensor};
    ///
    /// /// The kernel of an instruction `negate x{*} → {*}`.
    /// fn negate(c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
    ///     let x = c.read(0, inputs)?;
    ///     c.fill_padding(vec![Tensor::new(x.shape().to_vec(), x.data().iter().map(|x| -x).collect())])
    /// }
    ///
    /// let mut backend = Kernels::new("mine");
    /// backend.add_fn("negate x{*} → {*}".parse::<moonlet::OpDef>()?, negate)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn read<'t>(&self, k: usize, inputs: &[&'t Tensor]) -> Result<Cow<'t, Tensor>, Reason> {
        Ok(inputs[k].part(&self.reads(&self.op.operands()[k])?))
    }

    /// The part of the local piece that an operand reads: `x[hidden/chip]` reads all of a piece that is split like that, and
    /// this device's part of an axis that is whole on the device. In a loop, `x[hidden/(chip·i)]` reads the piece of the round.
    pub fn reads(&self, x: &Operand) -> Result<Vec<Range<usize>>, Error> {
        let ty = &self.inputs.iter().find(|v| v.name == x.value).ok_or_else(|| Error::NotInput { value: x.value.clone() })?.ty;
        let local = self.machine.local_shape(ty)?;
        let axes = ty.axes.iter().zip(&x.axes).zip(local).map(|((held, read), n)| match read.split.strip_prefix(&held.split[..]) {
            Some(rest) if held.split.is_empty() || rest.iter().all(|d| self.machine.round(d).is_some()) => Ok(cells(self.machine, n, rest, self.device)?),
            _ => Err(Error::AlreadySplit { axis: held.name.clone() }),
        });
        axes.collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::{Name, Placed};
    use test_case::test_case;

    const CUT: &str = "topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:3, h:4} f64 ^
  chip:e1: silu x[t, h/chip] → y : {t:3, h:4/chip} f64  after(chip:ld1)
  chip:e2: silu y[t, h/chip] → z : {t:3, h:4/chip} f64  after(chip:e1)
  return z
";

    #[test]
    fn a_device_reads_its_part_of_a_whole_value() {
        let files = moonlet_split::split(CUT).unwrap();
        let p = DeviceProgram::parse("test", &files["p0.prog"]).unwrap();
        let line = |name: &str, device| Compute::new(&p, p.steps.iter().find(|s| s.placed.instr.out.name.to_string() == name).unwrap(), device).unwrap();
        let x = Tensor::new(vec![3, 4], (0..12).map(f64::from).collect());
        assert_eq!(line("y", 1).read(0, &[&x]).unwrap().data(), [2.0, 3.0, 6.0, 7.0, 10.0, 11.0]);
        // the value is split already, so the piece is read as it is
        let piece = x.block(&[0..3, 0..2]);
        assert!(matches!(line("z", 1).read(0, &[&piece]).unwrap(), Cow::Borrowed(y) if std::ptr::eq(y, &piece)));
    }

    /// 24 cells over 2 chips and 3 rounds: chip 1 has the cells 12 to 23, and the pieces of that have 4 cells.
    #[test_case("x[h/(chip·i)]" => Ok(8..12); "the piece of the round")]
    #[test_case("x[h/chip]" => Ok(0..12); "all that the device has")]
    #[test_case("x[h/(chip·core)]" => Err("h is already split"); "a piece over other devices")]
    #[test_case("x[h/i]" => Err("h is already split"); "a piece of the whole value")]
    fn what_is_read_in_a_round(x: &str) -> Result<Range<usize>, &'static str> {
        let name = |n| Name::new(n).unwrap();
        let machine = Machine::new(vec![(name("chip"), 2), (name("core"), 2)], vec![]).unwrap().in_round(&name("i"), 3, 2);
        let x: Op = format!("silu {x}").parse().unwrap();
        let line: Placed = "chip:ld1: load x ← ext → x : {h:24/chip} f64".parse().unwrap();
        let held = &line.instr.out;
        let c = Compute { id: InstrRef { section: None, binary: line.binary.clone(), id: line.instr.id.clone() }, op: &x, inputs: vec![held], out: &held.ty, more: vec![], machine: &machine, device: 2 };
        c.reads(&x.operands()[0]).map(|r| r[0].clone()).map_err(|e| if matches!(e, Error::AlreadySplit { .. }) { "h is already split" } else { "another error" })
    }

    /// Chip 1 of 2. It cuts its piece out of a whole value, and padding does not count.
    #[test_case("silu x[a, h/chip] → y : {a:3, h:4/chip} f64" => (vec![vec![3, 2]], vec![vec![3, 2]]); "a piece of a whole value")]
    #[test_case("silu z[a, h/chip] → y : {a:3, h:5▹8/chip} f64" => (vec![vec![3, 1]], vec![vec![3, 1]]); "a piece with padding")]
    #[test_case("sumsq z[a, h/chip] over=h → y : {a:3} f64 +chip" => (vec![vec![3, 1]], vec![vec![3]]); "a result without the axis")]
    #[test_case("lookup x[a, h], i[n] axis=a → y : {n:7, h:4} f64 ^" => (vec![vec![3, 4], vec![7]], vec![vec![7, 4]]); "operands with other axes")]
    #[test_case("position axis=h → y : {h:5▹8/chip} i32" => (vec![], vec![vec![1]]); "no operand")]
    #[test_case("top_k x[a, h] over=h k=best:2 → y : {a:3, best:2} f64 ^, j : {a:3, best:2} i32 ^" => (vec![vec![3, 4]], vec![vec![3, 2], vec![3, 2]]); "several results")]
    fn sizes_before_the_run(line: &str) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
        let text = format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × 2\nop top_k x{{*, over}} → {{*, k}}, {{*, k}} i32 whole over, k ≤ over\n\nprogram
  chip:l1: load x ← ext → x : {{a:3, h:4}} f64 ^
  chip:l2: load z ← ext → z : {{a:3, h:5▹8/chip}} f64
  chip:l3: load i ← ext → i : {{n:7}} i32 ^
  chip:e1: {line}  after(chip:l1, chip:l2, chip:l3)
");
        let p = DeviceProgram::parse("test", &text).unwrap();
        let s = Compute::new(&p, p.steps.last().unwrap(), 1).unwrap().shapes().unwrap();
        (s.inputs, s.results)
    }

    /// With a table of the values, a line is the same, also what is wrong with it.
    #[test]
    fn a_line_with_the_table_of_values() {
        let files = moonlet_split::split(CUT).unwrap();
        let mut p = DeviceProgram::parse("test", &files["p0.prog"]).unwrap();
        for s in &p.steps[1..] {
            let (one, two) = (Compute::new(&p, s, 1).unwrap(), Compute::with(&p, s, 1, &p.values()).unwrap());
            assert_eq!((&one.id, &one.inputs, one.out, one.device), (&two.id, &two.inputs, two.out, two.device));
        }
        p.steps.remove(0);
        let e = Compute::with(&p, &p.steps[0], 0, &p.values()).err().unwrap();
        assert_eq!(e.to_string(), Compute::new(&p, &p.steps[0], 0).err().unwrap().to_string());
    }
}
