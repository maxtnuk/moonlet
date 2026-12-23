//! Two instructions for a mixture of experts, added to those of `sort-top-k`: `top_softmax` chooses, and `experts` computes only what
//! was chosen. The [README](https://github.com/maxtnuk/moonlet/tree/main/examples/moe) compares it with two models without it.

use moonlet::{Op, OpDef};
use moonlet_runtime::{AxisLines, Compute, Kernels, Reason, Tensor};
use std::borrow::Cow;

/// Softmax over the `n` largest cells along `over`, and 0 for the others. Of equal cells, the first ones are larger.
pub const TOP_SOFTMAX: &str = "top_softmax x{*, over} n=number → {*, over} whole over";
/// The sum over the experts `over` of share · down (silu(gate x) · up x). With the experts or `wide` divided, each device has a part of the sum.
pub const EXPERTS: &str = "experts share{*, over}, x{*, hid}, gate{over, wide, hid}, up{over, wide, hid}, down{over, hid, wide} → {*, hid} sum over, sum wide, whole hid";

/// The backend of `sort-top-k` with these two.
pub fn backend() -> Kernels {
    let mut all = sort_top_k::backend();
    let def = |text: &str| text.parse::<OpDef>().expect("the constant is a definition");
    all.add_fn(def(TOP_SOFTMAX), |c, x| c.fill_padding(vec![top_softmax(&*c.read(0, x)?, place(c.op, 0, "over")?, c.op.number("n")? as usize)])).expect("a new name");
    all.add_fn(def(EXPERTS), run_experts).expect("a new name");
    all
}

/// Where operand `k` has the axis that the attribute `key` names.
fn place(op: &Op, k: usize, key: &str) -> Result<usize, Reason> {
    let name = op.axis(key)?;
    op.operands()[k].axes.iter().position(|a| a.name == *name).ok_or_else(|| format!("operand {k} has no axis {name}").into())
}

pub fn top_softmax(x: &Tensor, axis: usize, n: usize) -> Tensor {
    let (lines, mut y) = (AxisLines::new(x.shape(), axis), Tensor::full(x.shape().to_vec(), 0.0));
    for start in lines.starts() {
        let mut at: Vec<usize> = lines.cells(start).collect();
        // the sort is stable, so equal cells stay in their order
        at.sort_by(|i, j| x.data()[*j].total_cmp(&x.data()[*i]));
        at.truncate(n);
        let largest = at.first().map_or(0.0, |i| x.data()[*i]);
        let sum: f64 = at.iter().map(|i| (x.data()[*i] - largest).exp()).sum();
        at.iter().for_each(|i| y.data_mut()[*i] = (x.data()[*i] - largest).exp() / sum);
    }
    y
}

/// The weights of the experts of this device, each {expert, …} as the definition lists them.
pub struct Weights<'a> {
    pub gate: &'a Tensor,
    pub up: &'a Tensor,
    pub down: &'a Tensor,
}

/// `share` is {row, expert} and `x` {row, hid}. Gives {row, hid}, and for how many pairs of a row and an expert something was computed.
pub fn experts(share: &Tensor, x: &Tensor, w: &Weights) -> (Tensor, usize) {
    let &[count, wide, hid] = w.gate.shape() else { panic!("gate has three axes") };
    let (mut y, mut pairs) = (Tensor::full(x.shape().to_vec(), 0.0), 0);
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    for (cell, share) in share.data().iter().enumerate().filter(|(_, s)| **s != 0.0) {
        let (row, e) = (cell / count, cell % count);
        pairs += 1;
        let from = &x.data()[row * hid..][..hid];
        let line = |t: &Tensor, k: usize| dot(from, &t.data()[(e * wide + k) * hid..][..hid]);
        let middle: Vec<f64> = (0..wide).map(|k| (line(w.gate, k), line(w.up, k))).map(|(g, u)| g / (1.0 + (-g).exp()) * u * share).collect();
        let to = &mut y.data_mut()[row * hid..][..hid];
        to.iter_mut().enumerate().for_each(|(h, y)| *y += dot(&middle, &w.down.data()[(e * hid + h) * wide..][..wide]));
    }
    (y, pairs)
}

fn run_experts(c: &Compute, x: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
    let read = (0..5).map(|k| c.read(k, x)).collect::<Result<Vec<Cow<Tensor>>, _>>()?;
    let [share, x, gate, up, down] = &read[..] else { unreachable!("the definition has five operands") };
    // the loops above know one order of the axes, and any axes that `*` stands for as one
    for (k, keys) in [(0, &["over"][..]), (1, &["hid"]), (2, &["over", "wide", "hid"]), (3, &["over", "wide", "hid"]), (4, &["over", "hid", "wide"])] {
        let axes = &c.op.operands()[k].axes;
        let last = &axes[axes.len() - keys.len()..];
        if !keys.iter().zip(last).all(|(key, a)| c.op.axis(key).is_ok_and(|n| *n == a.name)) {
            return Err(format!("experts: operand {k} must end with the axes {}", keys.join(", ")).into());
        }
    }
    let names = |k: usize| c.op.operands()[k].axes.split_last().map(|(_, rest)| rest.iter().map(|a| a.name.clone()).collect::<Vec<_>>());
    if names(0) != names(1) {
        return Err("experts: share and x must have the same axes in the same order before the last one".into());
    }
    let rows = |t: &Tensor| { let n = t.shape()[t.shape().len() - 1]; t.reshaped(vec![t.data().len() / n, n]) };
    let (y, pairs) = experts(&rows(share), &rows(x), &Weights { gate, up, down });
    if std::env::var_os("SHOW_WORK").is_some() {
        let held = c.block(&c.inputs[2].ty)?[place(c.op, 2, "over")?].clone();
        // in one piece, since all devices write to the same place
        let line = format!("experts {} to {}: {pairs} of {} pairs of a token and an expert computed\n", held.start, held.end - 1, share.data().len());
        eprint!("{line}");
    }
    c.fill_padding(vec![y.reshaped(x.shape().to_vec())])
}
