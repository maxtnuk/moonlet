//! A device that keeps its values in a memory of its own, as `f32`, and computes with `f32`. No crate of Moonlet is changed for it.
//!
//! The memory is that of the CPU, so this runs everywhere. A GPU would have its buffers in the place of the `Vec<f32>`, and a kernel in
//! the place of each loop in [`Store::run`]. The rest would stay the same: the executor of Moonlet finds the places, copies pieces, and
//! writes the padding.
//!
//! [`Single::with`] gives the device a second memory of a fixed size, as `memory scratch of core  scratchpad size=512KiB  from dram` in a
//! topology. It is one piece of memory, in which every value gets a place next to the others. `matmul`, `mul` and `add` are then
//! computed only there, as the line `compute matmul, mul, add in scratch` says. The device checks that itself and does not rely on
//! the verifier.

use moonlet::ops::Attr;
use moonlet::{DType, Name, Type};
use moonlet_runtime::{standard_codec, Along, AxisLines, Buffer, Codec, CodecError, Compute, Device, Reason, Share, Store, Tensor, View};
use std::ops::Range;

/// The kind of device.
#[derive(Default)]
pub struct Single {
    /// The name of the second memory. At most one.
    scratch: Vec<Name>,
    /// How many cells the second memory has.
    cells: usize,
}

impl Single {
    /// A device with a second memory of so many bytes. Panics if the name cannot be that of a memory.
    pub fn with(scratch: &str, bytes: usize) -> Single {
        Single { scratch: vec![Name::new(scratch).expect("a name")], cells: bytes / 4 }
    }

    /// What reads and writes only the second memory, if there is one.
    fn unit(&self, c: &Compute) -> bool {
        !self.scratch.is_empty() && matches!(c.op.mnemonic(), "matmul" | "mul" | "add")
    }
}

/// The memories for one run.
pub struct Memory<'a> {
    device: &'a Single,
    /// What the topology gives this device of the default memory, if it says so.
    share: Option<Share<'a>>,
    /// The default memory: one `Vec` for every place, empty if nobody needs it any more.
    dram: Vec<Vec<f32>>,
    scratch: Vec<f32>,
    /// Where every buffer is.
    places: Vec<Place>,
}

/// The place of a buffer.
#[derive(Clone)]
enum Place {
    /// The number of the `Vec`.
    Dram(usize),
    /// The cells of the second memory.
    Scratch(Range<usize>),
}

impl Device for Single {
    fn name(&self) -> &str {
        "f32-memory"
    }

    fn memories(&self) -> &[Name] {
        &self.scratch
    }

    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        let out = c.inputs.iter().map(|v| &v.ty).chain([c.out]).find(|ty| ty.memory.is_none());
        if let Some(ty) = out.filter(|_| self.unit(c)) {
            return Err(format!("{} is computed only in {}, not with {ty}", c.op.mnemonic(), self.scratch[0]).into());
        }
        match c.op.mnemonic() {
            "matmul" | "mul" | "add" | "silu" | "softmax" => Ok(()),
            other => Err(format!("this device has no '{other}'").into()),
        }
    }

    /// All values are `f32` here, so a program with another type must not start.
    fn codec(&self, dtype: &dyn DType) -> Result<&dyn Codec, CodecError> {
        match dtype.name() {
            "f32" => standard_codec(dtype),
            other => Err(CodecError::Other(format!("the memory of this device has only f32, not {other}"))),
        }
    }

    /// The second memory has its own size, or that of the topology if it is less.
    fn open<'a>(&'a self, shares: &[Share<'a>]) -> Result<Box<dyn Store + 'a>, Reason> {
        let promised = self.scratch.first().and_then(|name| Share::find(shares, Some(name))).map_or(self.cells, |s| s.bytes() as usize / 4);
        Ok(Box::new(Memory { device: self, share: Share::find(shares, None), dram: vec![], scratch: vec![f32::NAN; self.cells.min(promised)], places: vec![] }))
    }
}

impl Store for Memory<'_> {
    fn allocate(&mut self, cells: usize, ty: &Type) -> Result<Buffer, Reason> {
        let place = match &ty.memory {
            None => {
                let used: usize = self.dram.iter().map(Vec::len).sum();
                self.share.map_or(Ok(()), |s| s.check_fits(used as u64 * 4, cells as u64 * 4))?;
                self.dram.push(vec![0.0; cells]);
                Place::Dram(self.dram.len() - 1)
            }
            Some(name) => Place::Scratch(self.gap(cells).ok_or_else(|| format!("{name} has no {} free bytes next to each other; this device has {} in all", cells * 4, self.scratch.len() * 4))?),
        };
        self.places.push(place);
        Ok(Buffer(self.places.len() as u32 - 1))
    }

    fn free(&mut self, buffer: Buffer) {
        match &mut self.places[buffer.0 as usize] {
            Place::Dram(k) => self.dram[*k] = vec![],
            Place::Scratch(cells) => *cells = 0..0,
        }
    }

    fn write(&mut self, to: &View, x: &Tensor) -> Result<(), Reason> {
        self.put(to, x.data().iter().map(|x| *x as f32));
        Ok(())
    }

    fn read(&mut self, from: &View) -> Result<Tensor, Reason> {
        Ok(Tensor::new(from.shape(), self.cells(from).map(f64::from).collect()))
    }

    /// The loops below go wherever a view says.
    fn supports_strided(&self, _: &Compute) -> bool {
        true
    }

    /// The loops below read all operands before they write.
    fn reusable_inputs(&self, c: &Compute) -> Vec<usize> {
        match c.op.mnemonic() {
            "add" | "mul" => vec![0, 1],
            "silu" | "softmax" => vec![0],
            _ => vec![],
        }
    }

    fn run(&mut self, c: &Compute, x: &[View], y: &[View]) -> Result<(), Reason> {
        // where the values really are, whatever their types say
        if self.device.unit(c) && x.iter().chain(y).any(|v| matches!(self.places[v.buffer.0 as usize], Place::Dram(_))) {
            return Err(format!("{} got a value that is not in {}", c.op.mnemonic(), self.device.scratch[0]).into());
        }
        let y = &y[0];
        // operand k, for loops over some axes: along those that it does not have, the same cell is used again
        let over = |k: usize, axes: &[Along]| -> Result<Vec<f32>, Reason> { Ok(self.cells(&x[k].over(axes)?).collect()) };
        let made: Vec<f32> = match c.op.mnemonic() {
            "add" => over(0, &y.axes)?.iter().zip(over(1, &y.axes)?).map(|(a, b)| a + b).collect(),
            "mul" => over(0, &y.axes)?.iter().zip(over(1, &y.axes)?).map(|(a, b)| a * b).collect(),
            "silu" => over(0, &y.axes)?.iter().map(|x| x / (1.0 + (-x).exp())).collect(),
            "matmul" => {
                // the loops over the axes that are summed are the inner ones
                let Attr::Axes(summed) = c.op.attr("contract")? else { return Err("contract= is not a list of axes".into()) };
                let inner: Vec<Along> = x[0].axes.iter().filter(|a| summed.contains(&a.name)).cloned().collect();
                let axes = [&y.axes[..], &inner].concat();
                let (a, b) = (over(0, &axes)?, over(1, &axes)?);
                // 0 if this device has only padding there; then every sum is 0
                let n: usize = inner.iter().map(|a| a.size).product();
                (0..y.cells()).map(|k| (k * n..(k + 1) * n).map(|i| a[i] * b[i]).sum()).collect()
            }
            "softmax" => {
                let name = c.op.axis("over")?;
                let at = y.axes.iter().position(|a| a.name == *name).ok_or("the result has no such axis")?;
                let lines = AxisLines::new(&y.shape(), at);
                let mut cells = over(0, &y.axes)?;
                for start in lines.starts() {
                    let line = || lines.cells(start);
                    let largest = line().map(|i| cells[i]).fold(f32::NEG_INFINITY, f32::max);
                    line().for_each(|i| cells[i] = (cells[i] - largest).exp());
                    let sum: f32 = line().map(|i| cells[i]).sum();
                    line().for_each(|i| cells[i] /= sum);
                }
                cells
            }
            other => return Err(format!("this device has no '{other}'").into()),
        };
        self.put(y, made);
        Ok(())
    }
}

impl Memory<'_> {
    /// The first free cells of the second memory that are enough.
    fn gap(&self, cells: usize) -> Option<Range<usize>> {
        let mut used: Vec<&Range<usize>> = self.places.iter().filter_map(|p| if let Place::Scratch(r) = p { Some(r) } else { None }).filter(|r| !r.is_empty()).collect();
        used.sort_by_key(|r| r.start);
        let starts = std::iter::once(0).chain(used.iter().map(|r| r.end));
        let ends = used.iter().map(|r| r.start).chain([self.scratch.len()]);
        starts.zip(ends).find(|(start, end)| end - start >= cells).map(|(start, _)| start..start + cells)
    }

    fn cells(&self, v: &View) -> impl Iterator<Item = f32> + '_ {
        let all = match &self.places[v.buffer.0 as usize] {
            Place::Dram(k) => &self.dram[*k][..],
            Place::Scratch(cells) => &self.scratch[cells.clone()],
        };
        v.places().into_iter().map(|p| all[p])
    }

    fn put(&mut self, v: &View, cells: impl IntoIterator<Item = f32>) {
        let all = match &self.places[v.buffer.0 as usize] {
            Place::Dram(k) => &mut self.dram[*k][..],
            Place::Scratch(cells) => &mut self.scratch[cells.clone()],
        };
        v.places().into_iter().zip(cells).for_each(|(p, x)| all[p] = x);
    }
}
