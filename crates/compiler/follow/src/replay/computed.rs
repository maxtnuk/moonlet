//! What one operation of PyTorch makes, cell by cell.

use std::collections::HashMap;
use std::rc::Rc;
use crate::cells::{Cell, Cells, rounded, rounding};
use crate::cells::arith::{Budget, best, cell, differ, highest, holds, largest, most, places, softmax, summed};
use crate::cells::number::{elem, is_whole};
use crate::cells::solved::{Triangle, Window};
use crate::cells::placed::running;
use crate::compute::{Computer, Lost, Step};
use crate::log::{Arg, Call, Tensor};
use crate::replay::Replay;

impl Replay<'_> {
    /// `read` has the cells of the operands.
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
        let read = |a: &str| self.cells_of(a);
        let one = |n: f64| Cells::text(n, digit);
        let dim = |x: &Cells| place(arg("dim"), x);
        let over = |x: Cells, f: &dyn Fn(&[Cell]) -> Option<Cell>| self.over(x, shape, budget, f);
        let mm = |x: &str, y: &str, [a, b, o]: [&[usize]; 3]| Cells::product((&read(x)?, a), (&read(y)?, b), o, digit, budget);
        match op {
            "mm" => mm("self", "mat2", [&[0, 2], &[2, 1], &[0, 1]]),
            "bmm" => mm("self", "mat2", [&[3, 0, 2], &[3, 2, 1], &[3, 0, 1]]),
            "linalg_solve_triangular" if *arg("left") == Arg::Bool(true) => {
                let triangle = Triangle { upper: *arg("upper") == Arg::Bool(true), unit: *arg("unitriangular") == Arg::Bool(true) };
                read("self")?.solved(triangle, &read("B")?, shape, digit, budget)
            }
            "convolution" if *arg("transposed") == Arg::Bool(false) => self.convolved(shape, digit, budget),
            // the second result, the places of the largest cells, is not computed
            "max_pool2d_with_indices" | "max_pool3d_with_indices" if which == 0 => self.largest_of_windows(shape, budget),
            "avg_pool2d" | "avg_pool3d" if [arg("divisor_override"), arg("ceil_mode"), arg("count_include_pad")] == [&Arg::None, &Arg::Bool(false), &Arg::Bool(true)] => {
                self.mean_of_windows(shape, digit, budget)
            }
            // these only wait, and give what they get
            "wait_tensor" | "_wrap_tensor_autograd" => self.cells(self.call.args.first()?.1.tensor()?),
            "mv" => mm("self", "vec", [&[0, 2], &[2], &[0]]),
            "dot" => mm("self", "tensor", [&[2], &[2], &[]]),
            "addmm" if [arg("alpha"), arg("beta")] == [&Arg::Number(1.0); 2] => read("self")?.both_within("add", digit, shape, &mm("mat1", "mat2", [&[0, 2], &[2, 1], &[0, 1]])?, budget),
            "add" | "sub" if let Arg::Number(n) = arg("alpha") && *n != 1.0 => {
                let y = self.cells_or_number("other", digit)?;
                read("self")?.both_within(op, digit, shape, &y.both_within("mul", digit, &y.shape, &one(*n), budget)?, budget)
            }
            "flip" => {
                let x = read("self")?;
                let Arg::List(all) = arg("dims") else { return None };
                all.iter().map(|d| place(d, &x)).collect::<Option<Vec<_>>>()?.into_iter().try_fold(x, |x, d| x.lines(d, budget, |l| Some(l.iter().rev().copied().collect())))
            }
            "prod" => over(read("self")?, &|l| l.iter().try_fold((1.0, 0.0), |a, b| cell("mul", digit, a, *b))),
            "roll" => self.rolled(budget),
            "scatter" | "scatter_add" if *arg("reduce") == Arg::None => {
                let (x, add) = (read("self")?, op == "scatter_add");
                let from = if *arg("src") == Arg::None { one(self.number("value")?) } else { read("src")? };
                x.scattered(dim(&x)?, &read("index")?, &from, add, digit, budget)
            }
            "index_copy" => {
                let x = read("self")?;
                x.with_rows(dim(&x)?, &read("index")?, &read("source")?, false, digit, budget)
            }
            "index_put" => {
                let (k, at) = self.only_index()?;
                let at = at.tensor().filter(|t| is_whole(elem(&t.dtype)))?;
                read("self")?.with_rows(k, &self.cells(at)?, &read("values")?, *arg("accumulate") == Arg::Bool(true), digit, budget)
            }
            "searchsorted" if *arg("sorter") == Arg::None => {
                let right = *arg("right") == Arg::Bool(true) || *arg("side") == Arg::Text("right".into());
                read("sorted_sequence")?.searched(&read("self")?, right, budget)
            }
            "cumsum" => {
                let x = read("self")?;
                x.lines(dim(&x)?, budget, |l| Some(running(l, |a, b| (a.0 + b.0, a.1 + b.1 + digit * (a.0 + b.0).abs()))))
            }
            // the second result, the places of the largest cells, is not computed
            "cummax" if which == 0 => {
                let x = read("self")?;
                x.lines(dim(&x)?, budget, |l| Some(running(l, |a, b| (a.0.max(b.0), a.1.max(b.1)))))
            }
            "floor_divide" if is_whole(elem(&out.dtype)) => read("self")?.both_within(op, digit, shape, &self.cells_or_number("other", digit)?, budget),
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
            "linalg_vector_norm" | "norm" => self.vector_norm(shape, digit, budget),
            // the gradient of an entry: 0 for all others
            "select_backward" => {
                let (x, d) = (read("grad_output")?, arg("dim").whole()?.rem_euclid(shape.len().max(1) as i64) as usize);
                let at = arg("index").whole()?.rem_euclid(*shape.get(d)? as i64) as usize;
                budget.take(shape.iter().product())?;
                Cells::new(shape, |mut i| if i.remove(d) == at { x.at(&i) } else { (0.0, 0.0) })
            }
            // what depends on the order of `sorted=False` is found by `run::unsorted`
            "topk" if *arg("largest") == Arg::Bool(true) => {
                let (x, k) = (read("self")?, arg("k").whole()? as usize);
                x.lines(dim(&x)?, budget, |l| if which == 0 { highest(l, k) } else { best(l, k) })
            }
            // `argsort` is the second result of `sort`
            "sort" => {
                let (x, down, stable) = (read("self")?, *arg("descending") == Arg::Bool(true), *arg("stable") == Arg::Bool(true));
                let turned = |c: &Cell| if down { *c } else { (-c.0, c.1) };
                x.lines(dim(&x)?, budget, |l| {
                    let l: Vec<Cell> = l.iter().map(turned).collect();
                    if which == 0 { Some(highest(&l, l.len())?.iter().map(turned).collect()) } else { places(&l, l.len(), stable) }
                })
            }
            "gather" => {
                let x = read("self")?;
                x.gathered(dim(&x)?, &read("index")?, budget)
            }
            "softplus" if [arg("beta"), arg("threshold")] != [&Arg::Number(1.0), &Arg::Number(20.0)] => None,
            "silu" | "sigmoid" | "softplus" | "sqrt" | "abs" | "log" => read("self")?.both_within(op, digit, shape, &one(0.0), budget),
            "rsqrt" => one(1.0).both_within("div", digit, shape, &read("self")?.both_within("sqrt", digit, shape, &one(0.0), budget)?, budget),
            "square" => read("self")?.both_within("mul", digit, shape, &read("self")?, budget),
            "lt" | "le" | "gt" | "ge" | "eq" | "ne" if self.compares_as_written() => {
                let (x, y) = (read("self")?, self.cells_or_number("other", digit)?);
                let top = most(&x.cells).max(most(&y.cells));
                Cells::new(shape, |i| {
                    let (a, b) = (x.at(&i), y.at(&i));
                    // two numbers that are close can be the same in the run, or the other one larger
                    let open = a.1 + b.1 > 0.0 && !differ(a, b, top);
                    (if open { f64::NAN } else { f64::from(holds(op, a.0, b.0)) }, 0.0)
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
            "constant_pad_nd" => self.padded_with(shape, digit),
            "embedding" => read("weight")?.taken(0, &read("indices")?, budget),
            "index_select" => read("self")?.taken(dim(&read("self")?)?, &read("index")?, budget),
            "index" => {
                let (k, at) = self.only_index()?;
                // a mask says which cells, and not where they are
                let at = at.tensor().filter(|t| is_whole(elem(&t.dtype)))?;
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

    /// One dimension after the other. Without `dim` it goes over all of them.
    fn over(&self, x: Cells, shape: &[usize], budget: &Budget, f: &dyn Fn(&[Cell]) -> Option<Cell>) -> Option<Cells> {
        let all: Vec<usize> = match self.call.arg("dim") {
            Arg::List(all) if !all.is_empty() => all.iter().map(|d| place(d, &x)).collect::<Option<_>>()?,
            Arg::List(_) | Arg::None => (0..x.shape.len()).collect(),
            d => vec![place(d, &x)?],
        };
        all.into_iter().try_fold(x, |x, d| x.lines(d, budget, |l| Some(vec![f(l)?])))?.reshaped(shape)
    }

    fn convolved(&self, shape: &[usize], digit: f64, budget: &Budget) -> Option<Cells> {
        let groups = || usize::try_from(self.call.arg("groups").whole()?).ok();
        let window = Window { stride: self.sizes("stride")?, padding: self.sizes("padding")?, dilation: self.sizes("dilation")?, groups: groups()? };
        let made = self.cells_of("input")?.convolved(&self.cells_of("weight")?, &window, shape, digit, budget)?;
        if *self.call.arg("bias") == Arg::None {
            return Some(made);
        }
        let bias = self.cells_of("bias")?;
        let along: Vec<usize> = (0..shape.len()).map(|d| if d == 1 { shape[1] } else { 1 }).collect();
        made.both_within("add", digit, shape, &bias.reshaped(&along)?, budget)
    }

    fn largest_of_windows(&self, shape: &[usize], budget: &Budget) -> Option<Cells> {
        let (kernel, x) = (self.sizes("kernel_size")?, self.cells_of("self")?);
        let window = Window { stride: self.stride(&kernel)?, padding: self.sizes("padding")?, dilation: self.sizes("dilation")?, groups: 1 };
        x.largest_in(&kernel, &window, shape, budget)
    }

    /// A convolution of each channel by itself, with one weight for all cells: 1/4 for a kernel of 2 × 2.
    fn mean_of_windows(&self, shape: &[usize], digit: f64, budget: &Budget) -> Option<Cells> {
        let (kernel, x) = (self.sizes("kernel_size")?, self.cells_of("self")?);
        let window = Window { stride: self.stride(&kernel)?, padding: self.sizes("padding")?, dilation: vec![1; kernel.len()], groups: 1 };
        let first = shape.len().checked_sub(kernel.len())?;
        let one_channel = |s: &[usize]| [&[s[..first].iter().product(), 1], &s[first..]].concat();
        let weight = Cells::new(&[&[1, 1], &kernel[..]].concat(), |_| cell("div", digit, (1.0, 0.0), (kernel.iter().product::<usize>() as f64, 0.0)).expect("no kernel is empty"))?;
        x.reshaped(&one_channel(&x.shape))?.convolved(&weight, &window, &one_channel(shape), digit, budget)?.reshaped(shape)
    }

    /// `x.roll(1, 0)`. Without dimensions it goes through all cells in a row, which is not computed.
    fn rolled(&self, budget: &Budget) -> Option<Cells> {
        let x = self.cells_of("self")?;
        let (Arg::List(shifts), Arg::List(all)) = (self.call.arg("shifts"), self.call.arg("dims")) else { return None };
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

    /// `None` for another order than 1, 2 and infinity.
    fn vector_norm(&self, shape: &[usize], digit: f64, budget: &Budget) -> Option<Cells> {
        let (x, none) = (self.cells_of("self")?, Cells::text(0.0, digit));
        let sizes = || x.both_within("abs", digit, &x.shape, &none, budget);
        match self.call.arg(if self.op().trim_end_matches('_') == "norm" { "p" } else { "ord" }) {
            Arg::Number(2.0) => {
                let sum = self.over(x.both_within("mul", digit, &x.shape, &x, budget)?, shape, budget, &|l| Some(summed(l, digit)))?;
                sum.both_within("sqrt", digit, shape, &none, budget)
            }
            Arg::Number(1.0) => self.over(sizes()?, shape, budget, &|l| Some(summed(l, digit))),
            Arg::Number(f64::INFINITY) => self.over(sizes()?, shape, budget, &largest),
            _ => None,
        }
    }

    /// `F.pad(x, (1, 2), value=3)`.
    pub(crate) fn padded_with(&self, shape: &[usize], digit: f64) -> Option<Cells> {
        let (x, Arg::List(pads), Arg::Number(value)) = (self.cells_of("self")?, self.call.arg("pad"), self.call.arg("value")) else { return None };
        // before and after, the last dimension first
        let mut before = vec![0; shape.len()];
        for (d, k) in pads.iter().step_by(2).enumerate() {
            before[shape.len().checked_sub(d + 1)?] = k.whole()?;
        }
        let there = |i: &[usize]| i.iter().zip(&before).zip(&x.shape).map(|((i, b), n)| usize::try_from(*i as i64 - b).ok().filter(|k| k < n)).collect::<Option<Vec<_>>>();
        Cells::new(shape, |i| there(&i).map_or((*value, rounded(*value, digit)), |i| x.at(&i)))
    }

    /// `softmax(q @ k.T · scale) @ v`.
    fn attended(&self, digit: f64, budget: &Budget) -> Option<Cells> {
        let (q, k, v) = (self.cells_of("query")?, self.cells_of("key")?, self.cells_of("value")?);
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
                scores = scores.both_within("add", digit, &shape, &self.cells_of("attn_mask")?, budget)?;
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

/// A dimension can be counted from the end.
pub(super) fn place(d: &Arg, x: &Cells) -> Option<usize> {
    Some(d.whole()?.rem_euclid(x.shape.len().max(1) as i64) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::log::{Event, Log};
    use crate::system::Program;
    use test_case::test_case;

    /// The first result of a line that reads `%0`, which has the cells 1, 5, 2, 3.
    fn first(shape: &str, line: &str) -> Option<Vec<f64>> {
        let system = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {t:4} f32 ^\n  return x\n";
        let program = Program::of(&moonlet::System::parse("s", system).unwrap(), &moonlet::ops::known()).ok().unwrap();
        let log = Log::parse("log", &format!("moonlet recording 1\ntorch 2.16.0\nrank 0 of 1\ninput x %0:float32[{shape}]&0\naten::{line} @ f.py:1\nfinished\n")).ok().unwrap();
        let (call, out) = log.events.iter().find_map(|e| if let Event::Op { call, out } = e { Some((call, out)) } else { None }).unwrap();
        let outs: Vec<Rc<Tensor>> = out.tensors().into_iter().map(|t| t.0.clone()).collect();
        let step = |t: &Tensor| Some(Step::Made(Cells::of(t.shape.clone(), [1.0, 5.0, 2.0, 3.0].map(|v| (v, 0.0)).to_vec())));
        let get = |_: &Tensor| Err(Lost::new(false, "", ""));
        let computer = Computer { program: &program, call, rank: 0, get: &get, step: &step, weighs: false };
        Some(computer.computed(&outs, 0, &Budget::new(1000))?.cells.iter().map(|c| c.0).collect())
    }

    #[test_case("[1], dims=[0]" => Some(vec![3.0, 1.0, 5.0, 2.0]); "one further")]
    #[test_case("[-1], dims=[0]" => Some(vec![5.0, 2.0, 3.0, 1.0]); "one back")]
    #[test_case("[5], dims=[-1]" => Some(vec![3.0, 1.0, 5.0, 2.0]); "more than once around")]
    #[test_case("[1], dims=[]" => None; "all cells in a row")]
    fn rolls(how: &str) -> Option<Vec<f64>> {
        first("4", &format!("roll(self=%0, shifts={how}) -> %1:float32[4]&1"))
    }

    /// Of two that are the same, PyTorch does not promise which one comes first, unless it is asked to.
    #[test_case("descending=false" => Some(vec![1.0, 2.0, 3.0, 5.0]); "the smallest one first")]
    #[test_case("descending=true" => Some(vec![5.0, 3.0, 2.0, 1.0]); "the largest one first")]
    fn sorts(how: &str) -> Option<Vec<f64>> {
        first("4", &format!("sort(self=%0, dim=-1, {how}) -> [%1:float32[4]&1, %2:int64[4]&2]"))
    }

    const MAX: &str = "max_pool2d_with_indices(self=%0, kernel_size=[1, 2], stride=STRIDE, padding=[0, 0], dilation=[1, 1], ceil_mode=false) -> [%1:float32[1,1,1,N]&1, %2:int64[1,1,1,N]&2]";

    const MEAN: &str = "avg_pool2d(self=%0, kernel_size=[1, 2], stride=STRIDE, padding=[0, 0], ceil_mode=false, count_include_pad=true, divisor_override=none) -> %1:float32[1,1,1,N]&1";

    #[test_case(MAX, "[]", 2 => Some(vec![5.0, 3.0]); "the largest, with the stride of the kernel")]
    #[test_case(MAX, "[1, 1]", 3 => Some(vec![5.0, 5.0, 3.0]); "the largest, one cell further each time")]
    #[test_case(MEAN, "[]", 2 => Some(vec![3.0, 2.5]); "the mean, with the stride of the kernel")]
    #[test_case(MEAN, "[1, 1]", 3 => Some(vec![3.0, 3.5, 2.5]); "the mean, one cell further each time")]
    fn windows(line: &str, stride: &str, n: usize) -> Option<Vec<f64>> {
        first("1,1,1,4", &line.replace("STRIDE", stride).replace('N', &n.to_string()))
    }

    #[test_case("[1, 2]", 7 => Some(vec![9.0, 1.0, 5.0, 2.0, 3.0, 9.0, 9.0]); "before and after")]
    #[test_case("[-1, 0]", 3 => Some(vec![5.0, 2.0, 3.0]); "a cell less")]
    fn pads(pad: &str, n: usize) -> Option<Vec<f64>> {
        first("4", &format!("constant_pad_nd(self=%0, pad={pad}, value=9) -> %1:float32[{n}]&1"))
    }
}
