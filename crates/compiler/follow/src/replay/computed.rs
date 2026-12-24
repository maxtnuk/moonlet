//! What one operation of PyTorch makes, cell by cell.

use std::collections::HashMap;
use std::rc::Rc;
use crate::cells::{Cell, Cells, rounded, rounding};
use crate::cells::arith::{Budget, best, cell, differ, highest, largest, most, softmax, summed};
use crate::cells::number::{elem, is_whole};
use crate::cells::solved::{Triangle, Window};
use crate::cells::placed::running;
use crate::compute::{Computer, Lost, Step};
use crate::log::{Arg, Call, Tensor};
use crate::replay::Replay;

impl Replay<'_> {
    /// One result of an operation. `read` has the cells of its operands.
    pub(super) fn op(&self, rank: usize, call: &Call, outs: &[Rc<Tensor>], which: usize, read: &dyn Fn(&Tensor) -> Option<Cells>) -> Option<Cells> {
        let out = &outs[which];
        self.budget.take(out.shape.iter().product())?;
        let step = |t: &Tensor| Some(Step::Made(read(t)?));
        let get = |_: &Tensor| Err(Lost::new(false, "", ""));
        let computer = Computer { program: self.program, call, rank, get: &get, step: &step, weighs: false };
        let made = computer.computed(outs, which, self.budget).or_else(|| computer.made(out)).or_else(|| {
            let Some(Step::Constant(n)) = computer.constant(out) else { return None };
            Cells::new(&out.shape, |_| (n, rounded(n, rounding(elem(&out.dtype)).unwrap_or(0.0))))
        }).or_else(|| {
            let one = |call: &Call, t: &Rc<Tensor>, own: &HashMap<usize, Cells>| self.op(rank, call, std::slice::from_ref(t), 0, &|t| own.get(&t.id).cloned().or_else(|| read(t)));
            (which == 0).then(|| computer.formula_cells(out, one)).flatten()
        })?;
        Some(made).filter(|c| c.shape == out.shape)?.put(elem(&out.dtype))
    }
}

impl Computer<'_> {
    /// What `compute::made` does not know, because it is not done with numbers that have no input in them.
    fn computed(&self, outs: &[Rc<Tensor>], which: usize, budget: &Budget) -> Option<Cells> {
        let (out, op) = (&outs[which], self.op().trim_end_matches('_'));
        let (shape, digit) = (&out.shape[..], rounding(elem(&out.dtype))?);
        let arg = |a: &str| self.call.arg(a);
        let read = |a: &str| self.cells(arg(a).tensor()?);
        let operand = |a: &str| arg(a).number().map_or_else(|| read(a), |n| Some(Cells::text(n, digit)));
        let one = |n: f64| Cells::text(n, digit);
        let place = |d: &Arg, x: &Cells| Some(d.whole()?.rem_euclid(x.shape.len().max(1) as i64) as usize);
        let dim = |x: &Cells| place(arg("dim"), x);
        // several, or all of them if there is none
        let dims = |x: &Cells| match arg("dim") {
            Arg::List(all) if !all.is_empty() => all.iter().map(|d| place(d, x)).collect::<Option<Vec<_>>>(),
            Arg::List(_) | Arg::None => Some((0..x.shape.len()).collect()),
            d => Some(vec![place(d, x)?]),
        };
        let over = |x: Cells, f: &dyn Fn(&[Cell]) -> Option<Cell>| {
            let all = dims(&x)?;
            all.into_iter().try_fold(x, |x, d| x.lines(d, budget, |l| Some(vec![f(l)?])))?.reshaped(shape)
        };
        let mm = |x: &str, y: &str, [a, b, o]: [&[usize]; 3]| Cells::product((&read(x)?, a), (&read(y)?, b), o, digit, budget);
        match op {
            "mm" => mm("self", "mat2", [&[0, 2], &[2, 1], &[0, 1]]),
            "bmm" => mm("self", "mat2", [&[3, 0, 2], &[3, 2, 1], &[3, 0, 1]]),
            "linalg_solve_triangular" if *arg("left") == Arg::Bool(true) => {
                let triangle = Triangle { upper: *arg("upper") == Arg::Bool(true), unit: *arg("unitriangular") == Arg::Bool(true) };
                read("self")?.solved(triangle, &read("B")?, shape, digit, budget)
            }
            "convolution" if *arg("transposed") == Arg::Bool(false) => {
                let all = |a: &str| if let Arg::List(all) = arg(a) { all.iter().map(|n| usize::try_from(n.whole()?).ok()).collect::<Option<Vec<_>>>() } else { None };
                let window = Window { stride: all("stride")?, padding: all("padding")?, dilation: all("dilation")?, groups: usize::try_from(arg("groups").whole()?).ok()? };
                let made = read("input")?.convolved(&read("weight")?, &window, shape, digit, budget)?;
                if *arg("bias") == Arg::None {
                    return Some(made);
                }
                let bias = read("bias")?;
                let along: Vec<usize> = (0..shape.len()).map(|d| if d == 1 { shape[1] } else { 1 }).collect();
                made.both_within("add", digit, shape, &bias.reshaped(&along)?, budget)
            }
            // where they are is not computed
            "max_pool2d_with_indices" | "max_pool3d_with_indices" if which == 0 => {
                let all = |a: &str| if let Arg::List(all) = arg(a) { all.iter().map(|n| usize::try_from(n.whole()?).ok()).collect::<Option<Vec<_>>>() } else { None };
                let kernel = all("kernel_size")?;
                let stride = all("stride").map(|s| if s.is_empty() { kernel.clone() } else { s })?;
                read("self")?.largest_in(&kernel, &Window { stride, padding: all("padding")?, dilation: all("dilation")?, groups: 1 }, shape, budget)
            }
            "avg_pool2d" | "avg_pool3d" if [arg("divisor_override"), arg("ceil_mode"), arg("count_include_pad")] == [&Arg::None, &Arg::Bool(false), &Arg::Bool(true)] => {
                let all = |a: &str| if let Arg::List(all) = arg(a) { all.iter().map(|n| usize::try_from(n.whole()?).ok()).collect::<Option<Vec<_>>>() } else { None };
                let (kernel, x) = (all("kernel_size")?, read("self")?);
                let stride = all("stride").map(|s| if s.is_empty() { kernel.clone() } else { s })?;
                let window = Window { stride, padding: all("padding")?, dilation: vec![1; kernel.len()], groups: 1 };
                // each channel by itself
                let first = shape.len().checked_sub(kernel.len())?;
                let one_channel = |s: &[usize]| [&[s[..first].iter().product(), 1], &s[first..]].concat();
                let weight = Cells::new(&[&[1, 1], &kernel[..]].concat(), |_| cell("div", digit, (1.0, 0.0), (kernel.iter().product::<usize>() as f64, 0.0)).expect("no kernel is empty"))?;
                x.reshaped(&one_channel(&x.shape))?.convolved(&weight, &window, &one_channel(shape), digit, budget)?.reshaped(shape)
            }
            // these only wait, and give what they get
            "wait_tensor" | "_wrap_tensor_autograd" => self.cells(self.call.args.first()?.1.tensor()?),
            "mv" => mm("self", "vec", [&[0, 2], &[2], &[0]]),
            "dot" => mm("self", "tensor", [&[2], &[2], &[]]),
            "addmm" if [arg("alpha"), arg("beta")] == [&Arg::Number(1.0); 2] => read("self")?.both_within("add", digit, shape, &mm("mat1", "mat2", [&[0, 2], &[2, 1], &[0, 1]])?, budget),
            "add" | "sub" if let Arg::Number(n) = arg("alpha") && *n != 1.0 => {
                let y = operand("other")?;
                read("self")?.both_within(op, digit, shape, &y.both_within("mul", digit, &y.shape, &one(*n), budget)?, budget)
            }
            "flip" => {
                let x = read("self")?;
                let Arg::List(all) = arg("dims") else { return None };
                all.iter().map(|d| place(d, &x)).collect::<Option<Vec<_>>>()?.into_iter().try_fold(x, |x, d| x.lines(d, budget, |l| Some(l.iter().rev().copied().collect())))
            }
            "prod" => over(read("self")?, &|l| l.iter().try_fold((1.0, 0.0), |a, b| cell("mul", digit, a, *b))),
            "roll" => {
                let x = read("self")?;
                let (Arg::List(shifts), Arg::List(all)) = (arg("shifts"), arg("dims")) else { return None };
                // without dimensions it goes through all cells in a row
                if shifts.len() != all.len() || all.is_empty() {
                    return None;
                }
                let each = shifts.iter().zip(all).map(|(n, d)| Some((n.whole()?, place(d, &x)?))).collect::<Option<Vec<_>>>()?;
                each.into_iter().try_fold(x, |x, (n, d)| x.lines(d, budget, |l| {
                    let mut l = l.to_vec();
                    let by = n.rem_euclid(l.len().max(1) as i64) as usize;
                    l.rotate_right(by);
                    Some(l)
                }))
            }
            "scatter" | "scatter_add" if *arg("reduce") == Arg::None => {
                let (x, add) = (read("self")?, op == "scatter_add");
                let from = if *arg("src") == Arg::None { one(self.number("value")?) } else { read("src")? };
                x.scattered(dim(&x)?, &read("index")?, &from, add, digit, budget)
            }
            "searchsorted" if *arg("sorter") == Arg::None => {
                let right = *arg("right") == Arg::Bool(true) || *arg("side") == Arg::Text("right".into());
                read("sorted_sequence")?.searched(&read("self")?, right, budget)
            }
            "cumsum" => {
                let x = read("self")?;
                x.lines(dim(&x)?, budget, |l| Some(running(l, |a, b| (a.0 + b.0, a.1 + b.1 + digit * (a.0 + b.0).abs()))))
            }
            // where they are is not computed
            "cummax" if which == 0 => {
                let x = read("self")?;
                x.lines(dim(&x)?, budget, |l| Some(running(l, |a, b| (a.0.max(b.0), a.1.max(b.1)))))
            }
            "floor_divide" if is_whole(elem(&out.dtype)) => read("self")?.both_within(op, digit, shape, &operand("other")?, budget),
            "softmax" | "_softmax" | "_safe_softmax" => {
                let x = read("self")?;
                x.lines(dim(&x)?, budget, |l| Some(softmax(l, digit)))
            }
            "sum" => over(read("self")?, &|l| Some(summed(l, digit))),
            "mean" => over(read("self")?, &|l| crate::cells::arith::cell("div", digit, summed(l, digit), (l.len() as f64, 0.0))),
            "amax" => over(read("self")?, &largest),
            "amin" => over(read("self")?.both_within("mul", 0.0, &read("self")?.shape, &one(-1.0), budget)?, &largest).and_then(|x| x.both_within("mul", 0.0, shape, &one(-1.0), budget)),
            "max" if outs.len() == 1 && *arg("other") == Arg::None => over(read("self")?, &largest),
            "max" if outs.len() == 2 => {
                let x = read("self")?;
                if which == 0 { over(x, &largest) } else { x.lines(dim(&x)?, budget, |l| best(l, 1))?.reshaped(shape) }
            }
            "argmax" | "argmin" => {
                let mut x = read("self")?;
                if op == "argmin" {
                    x = x.both_within("mul", 0.0, &x.shape, &one(-1.0), budget)?;
                }
                // without a dimension the cells are counted in one line
                let (x, d) = if *arg("dim") == Arg::None { (x.reshaped(&[x.cells.len()])?, 0) } else { let d = dim(&x)?; (x, d) };
                x.lines(d, budget, |l| best(l, 1))?.reshaped(shape)
            }
            "linalg_vector_norm" | "norm" => {
                let (x, order) = (read("self")?, arg(if op == "norm" { "p" } else { "ord" }));
                match order {
                    Arg::Number(2.0) => {
                        let sum = over(x.both_within("mul", digit, &x.shape, &x, budget)?, &|l| Some(summed(l, digit)))?;
                        sum.both_within("sqrt", digit, shape, &one(0.0), budget)
                    }
                    Arg::Number(1.0) => over(x.both_within("abs", digit, &x.shape, &one(0.0), budget)?, &|l| Some(summed(l, digit))),
                    Arg::Number(f64::INFINITY) => over(x.both_within("abs", digit, &x.shape, &one(0.0), budget)?, &largest),
                    _ => None,
                }
            }
            // the gradient of an entry: 0 for all others
            "select_backward" => {
                let (x, d) = (read("grad_output")?, arg("dim").whole()?.rem_euclid(shape.len().max(1) as i64) as usize);
                let at = arg("index").whole()?.rem_euclid(*shape.get(d)? as i64) as usize;
                budget.take(shape.iter().product())?;
                Cells::new(shape, |mut i| if i.remove(d) == at { x.at(&i) } else { (0.0, 0.0) })
            }
            "topk" if [arg("largest"), arg("sorted")] == [&Arg::Bool(true); 2] => {
                let (x, k) = (read("self")?, arg("k").whole()? as usize);
                x.lines(dim(&x)?, budget, |l| if which == 0 { highest(l, k) } else { best(l, k) })
            }
            "softplus" if [arg("beta"), arg("threshold")] != [&Arg::Number(1.0), &Arg::Number(20.0)] => None,
            "silu" | "sigmoid" | "softplus" | "sqrt" | "abs" | "log" => read("self")?.both_within(op, digit, shape, &one(0.0), budget),
            "rsqrt" => one(1.0).both_within("div", digit, shape, &read("self")?.both_within("sqrt", digit, shape, &one(0.0), budget)?, budget),
            "square" => read("self")?.both_within("mul", digit, shape, &read("self")?, budget),
            "lt" | "le" | "gt" | "ge" | "eq" | "ne" if self.compares_as_written() => {
                let (x, y) = (read("self")?, operand("other")?);
                let top = most(&x.cells).max(most(&y.cells));
                Cells::new(shape, |i| {
                    let (a, b) = (x.at(&i), y.at(&i));
                    // two numbers that are close can be the same in the run, or the other one larger
                    let open = a.1 + b.1 > 0.0 && !differ(a, b, top);
                    let holds = match op {
                        "lt" => a.0 < b.0,
                        "le" => a.0 <= b.0,
                        "gt" => a.0 > b.0,
                        "eq" => a.0 == b.0,
                        "ne" => a.0 != b.0,
                        _ => a.0 >= b.0,
                    };
                    (if open { f64::NAN } else { f64::from(holds) }, 0.0)
                })
            }
            "bitwise_or" | "logical_or" | "bitwise_and" | "logical_and" if out.dtype == "bool" => {
                budget.take(shape.iter().product())?;
                read("self")?.joined(op.ends_with("and"), shape, &read("other")?)
            }
            "copy" if arg("self").tensor()?.dtype == arg("src").tensor()?.dtype => {
                let x = read("src")?;
                Cells::new(shape, |i| x.at(&i))
            }
            "constant_pad_nd" => {
                let (x, Arg::List(pads), Arg::Number(value)) = (read("self")?, arg("pad"), arg("value")) else { return None };
                // before and after, the last dimension first
                let mut before = vec![0; shape.len()];
                for (d, k) in pads.iter().step_by(2).enumerate() {
                    before[shape.len().checked_sub(d + 1)?] = k.whole()?;
                }
                let there = |i: &[usize]| i.iter().zip(&before).zip(&x.shape).map(|((i, b), n)| usize::try_from(*i as i64 - b).ok().filter(|k| k < n)).collect::<Option<Vec<_>>>();
                Cells::new(shape, |i| there(&i).map_or((*value, rounded(*value, digit)), |i| x.at(&i)))
            }
            "embedding" => read("weight")?.taken(0, &read("indices")?, budget),
            "index_select" => read("self")?.taken(dim(&read("self")?)?, &read("index")?, budget),
            "index" => {
                let Arg::List(all) = arg("indices") else { return None };
                let given: Vec<usize> = (0..all.len()).filter(|k| all[*k] != Arg::None).collect();
                let [k] = given[..] else { return None };
                // a mask says which cells, and not where they are
                let at = all[k].tensor().filter(|t| is_whole(elem(&t.dtype)))?;
                read("self")?.taken(k, &self.cells(at)?, budget)
            }
            "split" | "split_with_sizes" | "unbind" | "narrow" => {
                let x = read("self")?;
                let d = dim(&x)?;
                let long = |t: &Tensor| if op == "unbind" { 1 } else { t.shape[d] };
                let start = if op == "narrow" { arg("start").whole()?.rem_euclid(x.shape[d] as i64) as usize } else { outs[..which].iter().map(|t| long(t)).sum() };
                let end = start + long(out);
                x.lines(d, budget, |l| Some(l.get(start..end)?.to_vec()))?.reshaped(shape)
            }
            _ if op.starts_with("_scaled_dot_product_") && !op.ends_with("backward") && which == 0 => self.attended(digit, budget),
            _ => None,
        }
    }

    /// `softmax(q @ k.T · scale) @ v`.
    fn attended(&self, digit: f64, budget: &Budget) -> Option<Cells> {
        let read = |a: &str| self.cells(self.call.arg(a).tensor()?);
        let (q, k, v) = (read("query")?, read("key")?, read("value")?);
        let n = q.shape.len();
        if n < 2 || k.shape.len() != n || v.shape.len() != n || !matches!(self.call.arg("dropout_p"), Arg::None | Arg::Number(0.0)) {
            return None;
        }
        let scale = match self.call.arg("scale") {
            Arg::Number(s) => *s,
            Arg::None => (*q.shape.last()? as f64).powf(-0.5),
            _ => return None,
        };
        // of the last two dimensions: n, n + 1 are the tokens of the query and of the key, and n + 2 what is summed over
        let labels = |a: usize, b: usize| (0..n - 2).chain([a, b]).collect::<Vec<_>>();
        let scores = Cells::product((&q, &labels(n, n + 2)), (&k, &labels(n + 1, n + 2)), &labels(n, n + 1), digit, budget)?;
        let shape = scores.shape.clone();
        let mut scores = scores.both_within("mul", digit, &shape, &Cells::text(scale, digit), budget)?;
        let hidden = match (self.call.arg("attn_mask"), self.call.arg("is_causal")) {
            (Arg::None, Arg::Bool(true)) => Some(self.causal(&shape)?),
            (Arg::None, _) => None,
            (Arg::Tensor { tensor, .. }, _) if tensor.dtype == "bool" => Some(self.attention_mask("attn_mask")?),
            _ => {
                scores = scores.both_within("add", digit, &shape, &read("attn_mask")?, budget)?;
                None
            }
        };
        if let Some(h) = hidden {
            scores = Cells::new(&shape, |i| if h.at(&i).0 != 0.0 { (f64::NEG_INFINITY, 0.0) } else { scores.at(&i) })?;
        }
        let p = scores.lines(n - 1, budget, |l| Some(softmax(l, digit)))?;
        Cells::product((&p, &labels(n, n + 1)), (&v, &labels(n + 1, n + 2)), &labels(n, n + 2), digit, budget)
    }
}
