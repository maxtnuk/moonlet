//! Two instructions that Moonlet does not have: `sort` and `top_k`. No crate of Moonlet is changed for them.
//!
//! - The **definitions** are the lines [`SORT`] and [`TOP_K`]. System files contain the same lines, so `moonlet check`,
//!   `split`, `join` and `moonlet-cost` work without this crate.
//! - The **computation** is one function each, added to the instructions of `moonlet-cpu` in [`backend`]. `src/main.rs` makes it a
//!   device program for `moonlet run --device-program chip=<file>`.
//! - [`emitters`] does the same for building executables: it writes the loops as Rust source.
//!
//! Names and meaning follow `sort` of StableHLO and `top_k` of its companion dialect CHLO. `sort` is ascending; `top_k` gives the largest values, largest first,
//! and where they were, and of equal values the one with the lower index first. The definition says that the indices are `i32`, whatever
//! the operand is.

use moonlet::OpDef;
use moonlet_codegen::{Emitters, Site};
use moonlet_runtime::{Compute, Kernels, Tensor};

/// Every line along `over` needs all its cells, so `over` is whole. All other axes can be split.
pub const SORT: &str = "sort x{*, over} → {*, over} whole over";
/// The results have the new axis `k`, not longer than `over`, in the place of `over`.
pub const TOP_K: &str = "top_k x{*, over} → {*, k}, {*, k} i32 whole over, k ≤ over";

fn def(text: &str) -> OpDef {
    text.parse().expect("the constant is a definition")
}

/// The CPU backend, with `sort` and `top_k` added. Padded cells must stay 0, and the index of the largest of some zeros is not.
pub fn backend() -> Kernels {
    let mut all = moonlet_cpu::kernels();
    all.add_fn(def(SORT), |c, x| c.fill_padding(vec![sort(&read(c, x)?, over(c)?)])).expect("a new name");
    all.add_fn(def(TOP_K), |c, x| c.fill_padding(top_k(&read(c, x)?, over(c)?, c.op.new_axis("k").map_err(|e| e.to_string())?.1))).expect("a new name");
    all
}

/// The cells of the operand that this device reads.
fn read(c: &Compute, inputs: &[&Tensor]) -> Result<Tensor, String> {
    Ok(inputs[0].block(&c.reads(&c.op.operands()[0])?))
}

/// The position of the axis `over`.
fn over(c: &Compute) -> Result<usize, String> {
    let over = c.op.axis("over").map_err(|e| e.to_string())?;
    c.op.operands()[0].axes.iter().position(|a| a.name == *over).ok_or_else(|| format!("no axis {over}"))
}

/// Sorts along an axis, ascending. NaN comes last.
pub fn sort(x: &Tensor, axis: usize) -> Tensor {
    let n = x.shape()[axis];
    along(x, axis, n, |line| {
        let mut line = line.to_vec();
        line.sort_by(f64::total_cmp);
        line
    })
}

/// The `k` largest values along an axis, and their indices.
pub fn top_k(x: &Tensor, axis: usize, k: usize) -> Vec<Tensor> {
    // the sort is stable, so equal values stay in the order of their indices
    let first = |line: &[f64]| {
        let mut at: Vec<usize> = (0..line.len()).collect();
        at.sort_by(|i, j| line[*j].total_cmp(&line[*i]));
        at.truncate(k);
        at
    };
    let values = along(x, axis, k, |line| first(line).into_iter().map(|i| line[i]).collect());
    vec![values, along(x, axis, k, |line| first(line).into_iter().map(|i| i as f64).collect())]
}

/// Replaces every line along `axis` by the `n` cells that `f` makes of it.
fn along(x: &Tensor, axis: usize, n: usize, f: impl Fn(&[f64]) -> Vec<f64>) -> Tensor {
    let (len, step) = (x.shape()[axis], x.shape()[axis + 1..].iter().product::<usize>());
    let outer: usize = x.shape()[..axis].iter().product();
    let mut shape = x.shape().to_vec();
    shape[axis] = n;
    let mut y = vec![0.0; outer * n * step];
    for (o, s) in (0..outer).flat_map(|o| (0..step).map(move |s| (o, s))) {
        let line: Vec<f64> = (0..len).map(|i| x.data()[(o * len + i) * step + s]).collect();
        f(&line).into_iter().enumerate().for_each(|(i, v)| y[(o * n + i) * step + s] = v);
    }
    Tensor::new(shape, y)
}

/// What `moonlet build` knows, with `sort` and `top_k` added. For [`moonlet_codegen::sources_with`].
pub fn emitters() -> Emitters {
    let mut all = Emitters::standard();
    all.add_fn(def(SORT), write_sort).expect("a new name");
    all.add_fn(def(TOP_K), write_top_k).expect("a new name");
    all
}

/// The lines along an axis: how many are outside of it, its length, and the distance of two cells.
fn lines(s: &Site) -> Result<[usize; 3], String> {
    let over = s.op.axis("over").map_err(|e| e.to_string())?;
    let axis = s.op.operands()[0].axes.iter().position(|a| a.name == *over).ok_or_else(|| format!("no axis {over}"))?;
    let x = &s.inputs[0];
    Ok([x[..axis].iter().product(), x[axis], x[axis + 1..].iter().product()])
}

fn write_sort(s: &Site) -> Result<String, String> {
    let ([outer, n, step], shape) = (lines(s)?, &s.outputs[0]);
    Ok(format!(
        "let mut y = in0.data().to_vec();
for o in 0..{outer} {{
    for s in 0..{step} {{
        let mut line: Vec<f64> = (0..{n}).map(|i| y[(o * {n} + i) * {step} + s]).collect();
        line.sort_by(f64::total_cmp);
        for i in 0..{n} {{
            y[(o * {n} + i) * {step} + s] = line[i];
        }}
    }}
}}
Tensor::new(vec!{shape:?}, y)"
    ))
}

fn write_top_k(s: &Site) -> Result<String, String> {
    let ([outer, n, step], shape, k) = (lines(s)?, &s.outputs[0], s.op.new_axis("k").map_err(|e| e.to_string())?.1);
    let cells = outer * k * step;
    Ok(format!(
        "let x = in0.data();
let (mut v, mut at) = (vec![0.0; {cells}], vec![0.0; {cells}]);
for o in 0..{outer} {{
    for s in 0..{step} {{
        let cell = |i: usize| x[(o * {n} + i) * {step} + s];
        let mut order: Vec<usize> = (0..{n}).collect();
        order.sort_by(|i, j| cell(*j).total_cmp(&cell(*i)));
        for i in 0..{k} {{
            v[(o * {k} + i) * {step} + s] = cell(order[i]);
            at[(o * {k} + i) * {step} + s] = order[i] as f64;
        }}
    }}
}}
(Tensor::new(vec!{shape:?}, v), Tensor::new(vec!{shape:?}, at))"
    ))
}
