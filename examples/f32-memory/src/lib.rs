//! A device that keeps its values in a memory of its own, as `f32`, and computes with `f32`. No crate of Moonlet is changed for it.
//!
//! The memory is that of the CPU, so this runs everywhere. A GPU would have its buffers in the place of the `Vec<f32>`, and a kernel in
//! the place of each loop in [`Store::run`]. The rest would stay the same: the executor of Moonlet finds the places, copies pieces, and
//! writes the padding.

use moonlet::ops::Attr;
use moonlet::DType;
use moonlet_runtime::{standard_codec, Along, Buffer, Codec, CodecError, Compute, Device, Reason, Room, Store, Tensor, View};

/// The kind of device.
pub struct Single;

/// The memory for one run: one `Vec` for every place, empty if nobody needs it any more.
#[derive(Default)]
pub struct Memory(Vec<Vec<f32>>);

impl Device for Single {
    fn name(&self) -> &str {
        "f32-memory"
    }

    fn supports(&self, c: &Compute) -> Result<(), Reason> {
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

    fn open(&self) -> Result<Box<dyn Store + '_>, Reason> {
        Ok(Box::new(Memory::default()))
    }
}

impl Store for Memory {
    fn make(&mut self, room: &Room) -> Result<Buffer, Reason> {
        self.0.push(vec![0.0; room.cells]);
        Ok(Buffer(self.0.len() as u32 - 1))
    }

    fn free(&mut self, buffer: Buffer) {
        self.0[buffer.0 as usize] = vec![];
    }

    fn write(&mut self, to: &View, x: &Tensor) -> Result<(), Reason> {
        self.put(to, x.data().iter().map(|x| *x as f32));
        Ok(())
    }

    fn read(&mut self, from: &View) -> Result<Tensor, Reason> {
        Ok(Tensor::new(from.shape(), self.cells(from).map(f64::from).collect()))
    }

    /// The loops below go wherever a view says.
    fn strided(&self, _: &Compute) -> bool {
        true
    }

    /// The loops below read all operands before they write.
    fn over(&self, c: &Compute) -> Vec<usize> {
        match c.op.mnemonic() {
            "add" | "mul" => vec![0, 1],
            "silu" | "softmax" => vec![0],
            _ => vec![],
        }
    }

    fn run(&mut self, c: &Compute, x: &[View], y: &[View]) -> Result<(), Reason> {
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
                let (n, step) = (y.axes[at].size, y.axes[at + 1..].iter().map(|a| a.size).product::<usize>());
                let mut cells = over(0, &y.axes)?;
                for first in (0..cells.len()).filter(|i| i / step % n == 0) {
                    let line = || (0..n).map(|i| first + i * step);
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

impl Memory {
    fn cells(&self, v: &View) -> impl Iterator<Item = f32> + '_ {
        let all = &self.0[v.buffer.0 as usize];
        v.places().into_iter().map(|p| all[p])
    }

    fn put(&mut self, v: &View, cells: impl IntoIterator<Item = f32>) {
        let all = &mut self.0[v.buffer.0 as usize];
        v.places().into_iter().zip(cells).for_each(|(p, x)| all[p] = x);
    }
}
