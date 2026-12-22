//! A plain CPU backend: simple loops on one thread, written to be read and not to be fast.
//!
//! It executes `matmul`, `pad` and `trim`. [`Backend::supports`] refuses every other instruction before a run starts.
//! [`kernels`] has the same functions in a table to which others can be added.

use moonlet::{ops, Name, Size};
use moonlet_runtime::{Backend, Compute, Kernel, Kernels, Tensor};
use std::ops::Range;
use std::sync::LazyLock;

/// The backend. It has no state.
pub struct Cpu;

static KERNELS: LazyLock<Kernels> = LazyLock::new(kernels);

impl Backend for Cpu {
    fn name(&self) -> &str {
        KERNELS.name()
    }

    fn supports(&self, c: &Compute) -> Result<(), String> {
        KERNELS.supports(c)
    }

    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Tensor, String> {
        KERNELS.run(c, inputs)
    }

    fn run_all(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, String> {
        KERNELS.run_all(c, inputs)
    }
}

/// The functions of this backend, one for every instruction. Add more, and the table is a backend that knows them too.
pub fn kernels() -> Kernels {
    let mut all = Kernels::new("cpu");
    let def = |name| ops::find(name).expect("a standard instruction");
    let added = [all.add(def("matmul"), MatMul), all.add_fn(def("pad"), pad), all.add_fn(def("trim"), trim)];
    added.into_iter().collect::<Result<(), _>>().expect("different names");
    all
}

struct MatMul;

impl Kernel for MatMul {
    fn supports(&self, c: &Compute) -> Result<(), String> {
        matrices(c)
    }

    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, String> {
        let [a, b] = c.op.operands() else { return Err("two operands are needed".to_string()) };
        Ok(vec![matmul(&inputs[0].block(&c.reads(a)?), &inputs[1].block(&c.reads(b)?))])
    }
}

fn pad(c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, String> {
    let mut y = Tensor::full(c.block(c.out)?.iter().map(|r| r.len()).collect(), c.op.number("value")? as f64);
    let cells = inputs[0].block(&pad_cells(c, inputs[0].shape())?);
    y.put(&vec![0; cells.shape().len()], &cells);
    Ok(vec![y])
}

fn trim(c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, String> {
    Ok(vec![inputs[0].block(&trim_cells(c, c.op.axis("axis")?, inputs[0].shape()))])
}

/// Only the product of two matrices, `a[i, k] · b[k, j]` summed over k.
pub fn matrices(c: &Compute) -> Result<(), String> {
    if let [a, b] = c.op.operands() {
        c.reads(a)?;
        c.reads(b)?;
        if let ([i, k], [l, j], [n]) = (&a.axes[..], &b.axes[..], c.op.axes("contract")?) {
            if k.name == *n && l.name == *n && i.name != j.name {
                return Ok(());
            }
        }
    }
    Err("only the product of two matrices, a[i, k] · b[k, j] with contract=k, is implemented".to_string())
}

/// Every cell is the sum of its products in the order of k, starting from 0.
fn matmul(a: &Tensor, b: &Tensor) -> Tensor {
    let (rows, inner, cols) = (a.shape()[0], a.shape()[1], b.shape()[1]);
    let mut y = Tensor::full(vec![rows, cols], 0.0);
    for i in 0..rows {
        for k in 0..inner {
            let x = a.data()[i * inner + k];
            for j in 0..cols {
                y.data_mut()[i * cols + j] += x * b.data()[k * cols + j];
            }
        }
    }
    y
}

/// The cells of a local piece with the shape `local` that `pad` copies to the start of its result; the rest is filled.
///
/// `pad` can also cut its result into pieces, so an axis that is whole in the input is cut to this device's block of the
/// output; a device can get nothing but padding.
pub fn pad_cells(c: &Compute, local: &[usize]) -> Result<Vec<Range<usize>>, String> {
    let axes = c.inputs[0].ty.axes.iter().zip(local).zip(c.block(c.out)?);
    Ok(axes
        .map(|((held, size), block)| {
            // an axis that is split already keeps its piece
            let block = if held.split.is_empty() { block } else { 0..*size };
            block.start.min(*size)..block.end.min(*size)
        })
        .collect())
}

/// The cells of a local piece with the shape `local` that `trim` keeps: the actual ones of the padded axis.
pub fn trim_cells(c: &Compute, axis: &Name, local: &[usize]) -> Vec<Range<usize>> {
    let keep = c.inputs[0].ty.axes.iter().zip(local).map(|(a, n)| match a.size {
        Size::Padded { actual, .. } if a.name == *axis => 0..actual,
        _ => 0..*n,
    });
    keep.collect()
}
