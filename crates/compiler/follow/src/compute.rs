//! What an operation of a run computes: the expression of the system that does the same with the same, found by [`Whole::find`].
//!
//! PyTorch counts dimensions and the system names axes. The names of the operands say which axes are multiplied, summed and kept, so there is
//! at most one expression to ask for, and nothing is guessed from shapes.
//!
//! [`Whole::find`]: moonlet_same::Whole::find

use crate::ir::{full, Program};
use crate::log::{Arg, Call, Tensor};
use crate::linear::{moves, undone, Linear, Numbers, Reader};
use crate::made::Cells;
use crate::norm;
use crate::number::{compared, Compared};
use crate::point::Other;
use crate::piece::{aligned, merged, Digit, Dim, Fixed, Piece};
use crate::rotate;
use crate::rows;
use crate::through::through;
use moonlet::Decimal;
use moonlet_same::Expr;

/// A tensor that is no value of the system.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Lost {
    pub(crate) why: String,
    /// Where in the source.
    pub(crate) place: String,
    /// Whether the run does something else, or it is only not known here what it does.
    pub(crate) sure: bool,
    /// Whether this was already said.
    pub(crate) told: bool,
    /// Whether the operation is none of the system. Then it can still be on another way to a value of the system.
    pub(crate) way: bool,
    /// The operation that gives back what was there before: `log` after `exp`, and `exp` after `log`. Then this was no mistake.
    pub(crate) back: Option<&'static str>,
}

/// What a tensor is: a piece of each of these, which are the same up to the names of the axes.
pub(crate) type Known = Result<Vec<Piece>, Lost>;

/// The name that the system has for an element type of PyTorch.
pub(crate) fn elem(dtype: &str) -> &str {
    match dtype {
        "float64" => "f64",
        "float32" => "f32",
        "float16" => "f16",
        "bfloat16" => "bf16",
        "int64" => "i64",
        "int32" => "i32",
        other => other,
    }
}

/// Whether this type has whole numbers. A run can have them in another of these types than the system.
pub(crate) fn is_whole(elem: &str) -> bool {
    matches!(elem, "i64" | "i32")
}

/// Operations that give the same cells with another shape.
const VIEWS: [&str; 19] = [
    "view", "_unsafe_view", "reshape", "t", "transpose", "permute", "unsqueeze", "unsqueeze_", "squeeze", "squeeze_", "clone", "contiguous", "detach", "alias", "flatten", "lift_fresh", "_reshape_alias", "wait_tensor",
    "_wrap_tensor_autograd",
];

/// Whether an operation only makes another tensor for cells, so that it does not matter when they are written.
pub(crate) fn only_views(op: &str) -> bool {
    matches!(op, "view" | "_unsafe_view" | "t" | "transpose" | "permute" | "unsqueeze" | "squeeze" | "detach" | "alias" | "_reshape_alias" | "slice" | "select" | "split" | "split_with_sizes" | "unbind" | "expand")
}

/// No value of the system, but what a program makes on the way to one that takes several operations.
#[derive(Debug, Clone)]
pub(crate) enum Step {
    Norm(norm::Step),
    Rows(rows::Rows),
    Numbers(Numbers),
    /// The same number in every cell.
    Constant(f64),
    /// Made without any input, and nothing that the system has.
    Made(Cells),
    /// Something else, or a value of the system written in another way.
    Other(Other),
}

impl Step {
    /// What it is, if something reads it that makes no value of it.
    pub(crate) fn lost(&self, program: &Program, reader: Reader, place: &str) -> Lost {
        let why = match self {
            Step::Norm(_) => "a part of an rmsnorm that is used for something else".into(),
            Step::Rows(r) => r.what().into(),
            Step::Numbers(n) => return n.lost(program, reader),
            Step::Constant(n) => format!("{n:?} in every cell"),
            Step::Other(o) => return o.lost(program, reader),
            Step::Made(_) => "numbers that the run makes without an input, and that the system does not have".into(),
        };
        Lost { why, place: place.into(), sure: false, told: false, way: false, back: None }
    }
}

/// Whether an operation changes the shape of its tensor. PyTorch says that it writes to it, but the cells stay.
pub(crate) fn only_shapes(op: &str) -> bool {
    matches!(op, "squeeze_" | "unsqueeze_")
}

pub(crate) struct Computer<'a> {
    pub(crate) program: &'a Program,
    pub(crate) call: &'a Call,
    pub(crate) rank: usize,
    /// What is known of a tensor.
    pub(crate) get: &'a dyn Fn(&Tensor) -> Known,
    /// What a tensor is that is only a step on the way to a value.
    pub(crate) step: &'a dyn Fn(&Tensor) -> Option<Step>,
    /// Whether what this makes only weighs other tensors, see `Log::only_weighs`.
    pub(crate) weighs: bool,
}

/// What an operation made.
pub(crate) enum Made {
    Value(Known),
    Step(Step),
}

impl Computer<'_> {
    pub(crate) fn lost(&self, sure: bool, why: impl Into<String>) -> Lost {
        Lost { why: why.into(), place: self.call.place.clone(), sure, told: false, way: false, back: None }
    }

    fn unknown(&self, what: &str) -> Lost {
        self.lost(false, format!("{}{what}, which is not understood here", self.op()))
    }

    pub(crate) fn op(&self) -> &str {
        self.call.op.split_once("::").map_or(&self.call.op, |x| x.1)
    }

    fn read(&self, arg: &str) -> Known {
        match self.call.arg(arg) {
            Arg::Tensor { tensor, .. } => self.known(tensor),
            Arg::Number(_) => Err(self.lost(self.program.understood && !self.program.has_numbers, format!("{} with a number, which the system does not compute", self.op()))),
            _ => Err(self.unknown("")),
        }
    }

    pub(crate) fn known(&self, t: &Tensor) -> Known {
        (self.get)(t)
    }

    /// The results, of which `outs` are the tensors.
    pub(crate) fn results(&self, outs: &[&Tensor]) -> Vec<Made> {
        let cells = if let [out] = outs { self.made(out).map(|c| (c, elem(&out.dtype))) } else { None };
        if let Some((cells, elem)) = &cells {
            let found = self.program.tables.find(self.program, cells, elem);
            if !found.is_empty() {
                return vec![Made::Value(Ok(self.program.alike(found)))];
            }
        }
        let values = self.values(outs);
        if let ([out], [Err(_)]) = (outs, &values[..])
            && let Some(step) = norm::step(self, out).map(Step::Norm).or_else(|| rows::step(self, out).map(Step::Rows)).or_else(|| self.constant(out)).or(cells.map(|c| Step::Made(c.0))).or_else(|| self.numbers(out))
        {
            return vec![Made::Step(step)];
        }
        if let ([out], [Err(_)]) = (outs, &values[..])
            && let Some(all) = self.factors(out).or_else(|| through(self, out))
        {
            return vec![match self.numbered(all.clone(), out) {
                Ok(found) => Made::Value(Ok(self.program.alike(found))),
                Err(_) => Made::Step(Step::Numbers(Numbers { all, elem: elem(&out.dtype).into(), place: self.call.place.clone() })),
            }];
        }
        if let ([out], [Err(why)]) = (outs, &values[..])
            && (!why.sure || why.way)
            && let Some(other) = self.other(out, why)
        {
            return vec![Made::Step(Step::Other(other))];
        }
        values.into_iter().map(Made::Value).collect()
    }

    fn values(&self, outs: &[&Tensor]) -> Vec<Known> {
        let found = self.found(outs).unwrap_or_else(|e| vec![Err(e); outs.len()]);
        outs.iter().zip(found).map(|(t, found)| {
            let mut pieces = found?;
            pieces.retain(|p| p.shape() == t.shape);
            if pieces.is_empty() {
                return Err(self.unknown(&format!(" to the shape {:?}", t.shape)));
            }
            // the system can have it twice, as (x · 2) ⊙ w and as (x ⊙ w) · 2
            if moves(elem(&t.dtype)) {
                let more = self.numbered(self.chains(&pieces), t).unwrap_or_default();
                pieces.extend(more);
            }
            let mut all = vec![];
            self.program.alike(pieces).into_iter().for_each(|p| if !all.contains(&p) { all.push(p) });
            Ok(all)
        }).collect()
    }

    fn found(&self, outs: &[&Tensor]) -> Result<Vec<Known>, Lost> {
        let whole = |a: &str| self.call.arg(a).whole();
        let op = self.op();
        let same_type = |a: &str| self.call.arg(a).tensor().is_some_and(|x| outs.iter().all(|o| o.dtype == x.dtype));
        if VIEWS.contains(&op) {
            let x = self.call.args.first().map(|a| a.0.as_str()).unwrap_or_default();
            if !same_type(x) {
                return Err(self.unknown(" to another element type"));
            }
            return Ok(vec![self.viewed(self.read(x)?, outs[0])]);
        }
        let plain = op.strip_suffix('_').unwrap_or(op);
        if let Some(done) = outs.first().and_then(|o| norm::last(self, o).or_else(|| rows::last(self, o)).or_else(|| self.hidden(o).map(Ok))) {
            return Ok(vec![done]);
        }
        let one = Arg::Number(1.0);
        Ok(match plain {
            "empty" | "empty_like" | "new_empty" => vec![Err(self.lost(true, "memory that nothing was written to"))],
            "slice" | "select" | "split" | "split_with_sizes" | "unbind" | "narrow" => return self.parts(op, outs),
            "cat" | "stack" => vec![self.cat(outs[0])],
            "expand" | "repeat" if same_type("self") => vec![self.repeated(plain, outs[0])],
            // so does the attention of PyTorch with its scale
            "mul" | "div" if *self.call.arg("other") == one && same_type("self") && *self.call.arg("rounding_mode") == Arg::None => vec![self.read("self")],
            "copy" => {
                let (to, from) = (self.call.arg("self").tensor(), self.call.arg("src").tensor());
                if to.zip(from).is_none_or(|(a, b)| a.shape != b.shape || a.dtype != b.dtype) {
                    return Err(self.unknown(" to another shape or element type"));
                }
                vec![self.read("src")]
            }
            "_to_copy" if same_type("self") => vec![self.read("self")],
            "_to_copy" if outs.iter().copied().chain(self.call.arg("self").tensor().map(|t| &**t)).all(|t| is_whole(elem(&t.dtype))) => {
                let mut all = self.read("self")?;
                let own = self.unary("convert", outs[0], None).unwrap_or_default();
                // the same numbers, if they fit
                all.retain(|p| elem(&outs[0].dtype) == "i64" || self.program.whole.all()[p.of].elem == "i32");
                all.extend(own);
                vec![if all.is_empty() { Err(self.unknown(" to smaller numbers")) } else { Ok(all) }]
            }
            "_to_copy" => vec![self.unary("convert", outs[0], None)],
            "mul" | "div" | "add" | "sub" | "rsub" | "neg" if let Some(all) = self.linear(outs[0]) => vec![self.numbered(all, outs[0])],
            "mul" | "div" | "add" | "sub" | "rsub" if self.number("other").is_some() => {
                let x = self.read("self")?;
                if plain != "mul" && plain != "div" {
                    self.whole_sums("offset", &x)?;
                }
                return Err(self.unknown(" with this number"));
            }
            "sub" if *self.call.arg("alpha") == one => vec![self.elementwise("sub", self.read("self")?, self.read("other")?, outs[0])],
            "mm" => vec![self.binary("matmul", ("self", "mat2"), ["ik", "kj", "ij"], outs[0])],
            "bmm" => vec![self.binary("matmul", ("self", "mat2"), ["bik", "bkj", "bij"], outs[0])],
            "mv" => vec![self.binary("matmul", ("self", "vec"), ["ik", "k", "i"], outs[0])],
            "dot" => vec![self.binary("matmul", ("self", "tensor"), ["k", "k", ""], outs[0])],
            "addmm" if *self.call.arg("alpha") == one && *self.call.arg("beta") == one => {
                let product = self.binary("matmul", ("mat1", "mat2"), ["ik", "kj", "ij"], outs[0])?;
                vec![self.elementwise("add", self.read("self")?, self.program.alike(product), outs[0])]
            }
            "add" if *self.call.arg("alpha") == one => vec![self.elementwise("add", self.read("self")?, self.read("other")?, outs[0])],
            "mul" => vec![self.elementwise("mul", self.read("self")?, self.read("other")?, outs[0])],
            "div" if *self.call.arg("rounding_mode") == Arg::None => vec![self.elementwise("div", self.read("self")?, self.read("other")?, outs[0])],
            "maximum" | "minimum" => vec![self.elementwise(plain, self.read("self")?, self.read("other")?, outs[0])],
            "relu" => vec![self.clamped(&self.read("self")?, &[("clamp_min", 0.0)], outs[0])],
            "clamp" | "clamp_min" | "clamp_max" => vec![self.clamp(outs[0])],
            "sum" => vec![self.sum(outs[0])],
            "amax" => vec![self.largest(outs[0])],
            // the second result says where they are
            "max" if outs.len() == 2 => vec![self.largest(outs[0]), self.argmax(outs[1])],
            "argmax" => vec![self.argmax(outs[0])],
            "square" => vec![self.elementwise("mul", self.read("self")?, self.read("self")?, outs[0])],
            "pow" if *self.call.arg("exponent") == Arg::Number(2.0) => vec![self.elementwise("mul", self.read("self")?, self.read("self")?, outs[0])],
            "pow" if *self.call.arg("exponent") == Arg::Number(0.5) => vec![self.unary("sqrt", outs[0], None)],
            "silu" | "sqrt" | "exp" | "log" | "cos" | "sin" => vec![self.unary(plain, outs[0], None)],
            "softmax" | "_softmax" | "_safe_softmax" => vec![self.unary("softmax", outs[0], Some(whole("dim").ok_or_else(|| self.unknown(""))?))],
            "topk" if *self.call.arg("largest") == Arg::Bool(true) && *self.call.arg("sorted") == Arg::Bool(true) => return self.topk(outs),
            "embedding" => vec![self.lookup("weight", self.call.arg("indices"), 0, outs[0])],
            "index_select" => vec![self.lookup("self", self.call.arg("index"), whole("dim").ok_or_else(|| self.unknown(""))?, outs[0])],
            "index" => {
                let Arg::List(all) = self.call.arg("indices") else { return Err(self.unknown("")) };
                let given: Vec<usize> = (0..all.len()).filter(|k| all[*k] != Arg::None).collect();
                let [k] = given[..] else { return Err(self.unknown(" with several tensors")) };
                vec![self.lookup("self", &all[k], k as i64, outs[0])]
            }
            _ if plain.starts_with("_scaled_dot_product_") && !plain.ends_with("backward") => {
                let mut all = vec![Err(self.unknown(", of which this is not the first result")); outs.len()];
                all[0] = self.attention(outs[0]);
                all
            }
            _ => {
                // what was not understood first says more
                let before = self.call.args.first().and_then(|a| a.1.tensor()).and_then(|t| self.known(t).err()).filter(|e| !e.told);
                return Err(before.map_or_else(|| self.unknown(""), |e| Lost { sure: false, ..e }));
            }
        })
    }

    fn viewed(&self, x: Vec<Piece>, out: &Tensor) -> Known {
        let dim = |a: &str, n: usize| self.call.arg(a).whole().map(|d| d.rem_euclid(n.max(1) as i64) as usize);
        let view = |p: &Piece| {
            let (mut p, n) = (p.clone(), p.dims.len());
            match self.op() {
                "t" => p.dims.reverse(),
                "transpose" => p.dims.swap(dim("dim0", n)?, dim("dim1", n)?),
                "permute" => {
                    let Arg::List(order) = self.call.arg("dims") else { return None };
                    p.dims = order.iter().map(|d| Some(p.dims[d.whole()?.rem_euclid(n as i64) as usize].clone())).collect::<Option<_>>()?;
                }
                _ => p = p.viewed(&out.shape)?,
            }
            Some(p)
        };
        let all: Vec<Piece> = x.iter().filter_map(view).collect();
        if all.is_empty() { Err(self.unknown(&format!(" of {} to {:?}, which cuts an axis", self.program.name(&x[0]), out.shape))) } else { Ok(all) }
    }

    fn parts(&self, op: &str, outs: &[&Tensor]) -> Result<Vec<Known>, Lost> {
        let (x, all) = (self.call.arg("self").tensor().ok_or_else(|| self.unknown(""))?, self.read("self")?);
        let whole = |a: &str| self.call.arg(a).whole();
        let dim = whole("dim").ok_or_else(|| self.unknown(""))?.rem_euclid(x.shape.len().max(1) as i64) as usize;
        let cells = x.shape[dim] as i64;
        let at = |k: i64| (if k < 0 { k + cells } else { k }).clamp(0, cells) as usize;
        let keep = !matches!(op, "select" | "unbind");
        let mut next = match op {
            "slice" if whole("step") != Some(1) => {
                let (start, step) = (at(whole("start").unwrap_or(0)), whole("step").and_then(|s| usize::try_from(s).ok()).unwrap_or(0));
                // only all of them, and not up to an end
                let part: Vec<Piece> = if start < step && x.shape[dim] == step * outs[0].shape[dim] { all.iter().filter_map(|p| p.every(dim, start, step)).collect() } else { vec![] };
                return if part.is_empty() { Err(self.unknown(" with this step")) } else { Ok(vec![Ok(part)]) };
            }
            "slice" => at(whole("start").unwrap_or(0)),
            "narrow" => at(whole("start").ok_or_else(|| self.unknown(""))?),
            "select" => at(whole("index").ok_or_else(|| self.unknown(""))?),
            _ => 0,
        };
        Ok(outs.iter().map(|o| {
            let n = if keep { o.shape[dim] } else { 1 };
            // an equal part of an axis is known as a `cut` by its digits
            let part: Vec<Piece> = all.iter().flat_map(|p| p.taken(dim, next, n, keep).map_or_else(|| self.cut(p, dim, next, n, keep), |p| vec![p])).collect();
            let from = next;
            next += n;
            if part.is_empty() { Err(self.lost(false, format!("cells {from} to {} of {}, which are no equal part of an axis", from + n, self.program.name(&all[0])))) } else { Ok(part) }
        }).collect())
    }

    /// What a `cut` of the system makes of these cells along a dimension.
    fn cut(&self, p: &Piece, dim: usize, first: usize, n: usize, keep: bool) -> Vec<Piece> {
        let Some(axis) = self.axis(p, dim as i64).filter(|_| p.sums.is_empty()) else { return vec![] };
        let all = self.program.whole.all().iter().filter(|e| e.op == "cut" && e.reads == [p.of] && e.attrs[0] == axis && e.attrs[2] == format!("from={first}"));
        all.filter_map(|e| {
            let (name, size) = e.attrs[1].split_once(':')?;
            let mut dims = p.dims.clone();
            if keep { dims[dim] = full(name, n) } else { drop(dims.remove(dim)) }
            (size.parse() == Ok(n)).then_some(Piece { of: self.program.whole.find(e.clone())?, dims, ..p.clone() })
        }).collect()
    }

    /// What a `join` of the system makes of these tensors one after the other along a dimension.
    fn join(&self, parts: &[Vec<Piece>], dim: usize) -> Vec<Piece> {
        let size = |p: &Piece, axis: &str| self.program.axes(p.of).into_iter().find(|(a, _)| *a == axis).map(|a| a.1);
        let all = self.program.whole.all().iter().filter(|e| e.op == "join" && e.reads.len() == parts.len());
        all.filter_map(|e| {
            let (to, from) = e.attrs.split_last()?;
            let whole = |p: &&Piece, of: usize, axis: &str| p.of == of && p.sums.is_empty() && size(p, axis).is_some_and(|n| p.dims[dim] == full(axis, n));
            let each = parts.iter().zip(&e.reads).zip(from).map(|((x, of), axis)| x.iter().find(|p| whole(p, *of, axis)));
            let each: Vec<&Piece> = each.collect::<Option<_>>()?;
            // the other axes are the same in all of them
            let rest = |p: &Piece| (p.fixed.clone(), [&p.dims[..dim], &p.dims[dim + 1..]].concat());
            let mut made = each[0].clone();
            (made.of, made.dims[dim]) = (self.program.whole.find(e.clone())?, full(to, each.iter().zip(from).map(|(p, a)| size(p, a)).sum::<Option<_>>()?));
            each.iter().all(|p| rest(p) == rest(each[0])).then_some(made)
        }).collect()
    }

    fn cat(&self, out: &Tensor) -> Known {
        let Arg::List(all) = self.call.arg("tensors") else { return Err(self.unknown("")) };
        let all: Vec<&Tensor> = all.iter().map(|a| a.tensor().map(|t| &**t)).collect::<Option<_>>().ok_or_else(|| self.unknown(""))?;
        let (new, n) = (self.op() == "stack", out.shape.len());
        let dim = self.call.arg("dim").whole().unwrap_or(0).rem_euclid(n.max(1) as i64) as usize;
        if let (false, Ok(parts)) = (new, all.iter().map(|t| self.known(t)).collect::<Result<Vec<_>, _>>()) {
            let found = self.join(&parts, dim);
            if !found.is_empty() {
                return Ok(found);
            }
        }
        let turned = rotate::joined(self, &all, dim, new, out);
        if let Some(Ok(all)) = &turned {
            let known: Vec<Piece> = all.iter().filter(|(_, l)| *l == Linear::X).map(|(p, _)| p.clone()).collect();
            return if known.is_empty() { Err(self.unknown(" of a rotation with another factor")) } else { Ok(known) };
        }
        let mut parts = all.iter().map(|t| self.known(t)).collect::<Result<Vec<_>, _>>()?;
        if new {
            parts.iter_mut().flatten().for_each(|p| p.dims.insert(dim, vec![]));
        }
        if parts.len() > 1 && parts.iter().all(|p| *p == parts[0]) {
            return Ok(parts[0].iter().map(|p| p.repeated(dim, parts.len())).collect());
        }
        // both halves in their order are the value itself
        joined(self.program, &parts, |p| Some(p.clone()), dim).map_err(|why| turned.and_then(|t| t.err()).unwrap_or_else(|| self.lost(why.0, why.1)))
    }

    /// The same cells several times: `expand` has a dimension of one cell, or a new one in front, that is now longer, and `repeat` begins
    /// each dimension again as often as it says.
    fn repeated(&self, op: &str, out: &Tensor) -> Known {
        let all = self.read("self")?;
        let new = out.shape.len().checked_sub(all[0].dims.len()).ok_or_else(|| self.unknown(""))?;
        let shape = [vec![1; new], all[0].shape()].concat();
        let times: Option<Vec<usize>> = match self.call.arg("repeats") {
            Arg::List(n) if op == "repeat" => n.iter().map(|n| n.whole().and_then(|n| usize::try_from(n).ok())).collect(),
            _ => shape.iter().zip(&out.shape).map(|(a, b)| if a == b { Some(1) } else { (*a == 1).then_some(*b) }).collect(),
        };
        let times = times.filter(|t| t.len() == shape.len()).ok_or_else(|| self.unknown(""))?;
        Ok(all.into_iter().map(|mut p| {
            p.dims.splice(0..0, vec![vec![]; new]);
            times.iter().enumerate().fold(p, |p, (k, n)| p.repeated(k, *n))
        }).collect())
    }

    /// The rows of a table with these numbers, or its cells along another dimension.
    fn lookup(&self, table: &str, ids: &Arg, dim: i64, out: &Tensor) -> Known {
        let numbers = ids.tensor().filter(|t| is_whole(elem(&t.dtype))).ok_or_else(|| self.unknown(" without numbers of cells"))?;
        let (tables, numbers) = (self.read(table)?, self.known(numbers)?);
        self.whole_sums("lookup", &tables)?;
        self.whole_sums("lookup", &numbers)?;
        let at = dim.rem_euclid(tables[0].dims.len().max(1) as i64) as usize;
        let mut found: Vec<Piece> = vec![];
        for t in &tables {
            let Some(axis) = self.axis(t, dim) else { continue };
            for n in numbers.iter().filter(|n| self.shared(t, n).is_empty()) {
                let e = Expr { op: "lookup".into(), attrs: vec![axis.clone()], reads: vec![t.of, n.of], result: 0, elem: elem(&out.dtype).into() };
                let Some(of) = self.program.whole.find(e) else { continue };
                let mut dims = t.dims.clone();
                dims.splice(at..=at, n.dims.iter().cloned());
                let fixed = t.fixed.iter().chain(&n.fixed).map(|(d, k)| (d.clone(), *k)).collect();
                let p = Piece { of, dims, fixed, sums: vec![] };
                if !found.contains(&p) {
                    found.push(p);
                }
            }
        }
        match found.is_empty() {
            false => Ok(found),
            // a program can look up in its piece of the table, and set to 0 what it does not have
            true if tables.iter().all(|t| self.axis(t, dim).is_none()) => Err(self.lost(false, format!("lookup in {}, over cells that are not all of an axis", self.program.name(&tables[0])))),
            true => Err(self.not_there("lookup", &[&tables[0], &numbers[0]], out, 0)),
        }
    }

    /// The operand, if it is one number.
    pub(crate) fn number(&self, arg: &str) -> Option<f64> {
        match self.call.arg(arg) {
            Arg::Number(n) => Some(*n),
            // if the result gets another dimension from it, it no longer has the shape of what is known
            Arg::Tensor { tensor, .. } if tensor.shape.iter().all(|n| *n == 1) => match (self.step)(tensor)? {
                Step::Constant(n) => Some(n),
                Step::Made(c) => c.number(),
                _ => None,
            },
            _ => None,
        }
    }

    /// What this tensor is a value of the system with numbers of.
    pub(crate) fn chain(&self, t: &Tensor) -> Option<Vec<(Piece, Linear)>> {
        if let Some(Step::Numbers(n)) = (self.step)(t) {
            return n.all.iter().all(|(p, _)| p.shape() == t.shape).then_some(n.all);
        }
        Some(self.chains(&self.known(t).ok()?))
    }

    pub(crate) fn chains(&self, all: &[Piece]) -> Vec<(Piece, Linear)> {
        let mut out: Vec<(Piece, Linear)> = vec![];
        for p in all {
            let (from, l) = self.program.chains.from(p.of);
            // a number cannot be taken from a part of a sum
            let (from, l) = if p.sums.is_empty() || l.plus == 0.0 { (from, l) } else { (p.of, Linear::X) };
            for p in self.program.alike(vec![Piece { of: from, ..p.clone() }]) {
                if !out.iter().any(|(q, _)| *q == p) {
                    out.push((p, l));
                }
            }
        }
        out
    }

    /// The result, if it is a value of the system with other numbers: `x / 2`, `1 - x`, and also `x - x * 0.5`.
    fn linear(&self, out: &Tensor) -> Option<Vec<(Piece, Linear)>> {
        let op = self.op().trim_end_matches('_');
        let x = self.call.arg("self").tensor()?;
        // a type that changes rounds as well
        if x.dtype != out.dtype || matches!(op, "add" | "sub" | "rsub") && *self.call.arg("alpha") != Arg::Number(1.0) {
            return None;
        }
        let mut all = self.chain(x)?;
        let Some(n) = (if op == "neg" { Some(-1.0) } else { self.number("other") }) else {
            let other = self.call.arg("other").tensor().filter(|o| matches!(op, "add" | "sub") && o.dtype == x.dtype)?;
            let sign = if op == "sub" { -1.0 } else { 1.0 };
            let others = self.chain(other)?;
            all = all.into_iter().filter_map(|(p, l)| others.iter().find(|(q, _)| *q == p).map(|(_, m)| (p, l.and(m.scaled(sign))))).collect();
            return (!all.is_empty()).then_some(all);
        };
        let made = |l: Linear| Some(match op {
            "mul" | "neg" => l.scaled(n),
            "div" if *self.call.arg("rounding_mode") == Arg::None => l.scaled(1.0 / n),
            "add" => l.offset(n),
            "sub" => l.offset(-n),
            "rsub" => l.scaled(-1.0).offset(n),
            _ => return None,
        });
        all = all.into_iter().map(|(p, l)| made(l).map(|l| (p, l))).collect::<Option<_>>()?;
        // a part of a sum can have a factor, and nothing that is added
        all.iter().all(|(p, l)| p.sums.is_empty() || l.plus == 0.0).then_some(all)
    }

    /// The same with the values at which these start.
    fn started(&self, all: Vec<(Piece, Linear)>) -> Vec<(Piece, Linear)> {
        all.into_iter().flat_map(|(p, l)| self.chains(&[p]).into_iter().filter(|(_, own)| own.is_factor()).map(move |(p, own)| (p, l.times(own)))).collect()
    }

    /// The result, if it is a value of the system with other numbers because of those of the operands: `(q · 0.5) @ k` for `(q @ k) · 0.5`,
    /// `x · 2 + y · 2` for `(x + y) · 2`, and `x - y · -1` for `x + y`.
    fn factors(&self, out: &Tensor) -> Option<Vec<(Piece, Linear)>> {
        let elem = elem(&out.dtype);
        if let (true, "cat" | "stack", Arg::List(parts)) = (moves(elem), self.op(), self.call.arg("tensors")) {
            let parts: Vec<&Tensor> = parts.iter().map(|a| a.tensor().map(|t| &**t)).collect::<Option<_>>()?;
            let dim = self.call.arg("dim").whole().unwrap_or(0).rem_euclid(out.shape.len().max(1) as i64) as usize;
            let all = rotate::joined(self, &parts, dim, self.op() == "stack", out)?.ok()?;
            return Some(self.started(all));
        }
        let last = |t: &Tensor| ('a'..='z').take(out.shape.len()).skip(out.shape.len().saturating_sub(t.shape.len())).collect::<String>();
        let plain = |a: &str, n: Arg| *self.call.arg(a) == n;
        let op = match self.op().trim_end_matches('_') {
            "pow" if plain("exponent", Arg::Number(2.0)) => "square",
            op => op,
        };
        let ((a, b), letters) = match op {
            "square" => (("self", "self"), None),
            "mul" => (("self", "other"), None),
            "div" if plain("rounding_mode", Arg::None) => (("self", "other"), None),
            "add" | "sub" if plain("alpha", Arg::Number(1.0)) => (("self", "other"), None),
            "mm" => (("self", "mat2"), Some(["ik", "kj", "ij"])),
            "bmm" => (("self", "mat2"), Some(["bik", "bkj", "bij"])),
            "mv" => (("self", "vec"), Some(["ik", "k", "i"])),
            "dot" => (("self", "tensor"), Some(["k", "k", ""])),
            _ => return None,
        };
        let (a, b) = (self.call.arg(a).tensor()?, self.call.arg(b).tensor()?);
        if !moves(elem) || a.dtype != out.dtype || b.dtype != out.dtype {
            return None;
        }
        let own = [last(a), last(b), last(out)];
        let letters = letters.unwrap_or([&own[0], &own[1], &own[2]]);
        // each value of the system that this is with a factor
        let all = |t: &Tensor| Some(self.chain(t)?.into_iter().filter(|(_, l)| l.is_factor()).flat_map(|(p, l)| {
            let with = self.program.chains.with(p.of).filter(|(of, own)| own.is_factor() && self.program.whole.all()[*of].elem == elem);
            with.flat_map(|(of, own)| {
                let (p, left) = (Piece { of, ..p.clone() }, l.over(own));
                let turned = rotate::turned(self, &p).into_iter().map(move |(q, sign)| (q, left.times(sign)));
                [(p, left)].into_iter().chain(turned)
            }).collect::<Vec<_>>()
        }).collect::<Vec<_>>());
        let (left, right) = (all(a)?, all(b)?);
        let mut found: Vec<(Piece, Linear)> = vec![];
        for (a, l) in &left {
            for (b, r) in &right {
                let same = |r: Linear| l.compared(elem, &r) == Compared::Same;
                let minus = r.scaled(-1.0);
                // the operation of the system, its operands, and the factor that is left
                let ways = match op {
                    "div" => vec![("div", a, b, l.over(*r))],
                    "add" | "sub" => {
                        let (plus, minus) = if op == "add" { (*r, minus) } else { (minus, *r) };
                        [("add", a, b, *l, same(plus)), ("sub", a, b, *l, same(minus)), ("sub", b, a, plus, same(minus))].into_iter().filter(|w| w.4).map(|w| (w.0, w.1, w.2, w.3)).collect()
                    }
                    "mul" | "square" => vec![("mul", a, b, l.times(*r))],
                    _ => vec![("matmul", a, b, l.times(*r))],
                };
                for (name, x, y, left) in ways {
                    let letters = if std::ptr::eq(x, a) { letters } else { [letters[1], letters[0], letters[2]] };
                    let pieces = self.pairs(name, std::slice::from_ref(x), std::slice::from_ref(y), letters, out).unwrap_or_default();
                    for (p, own) in self.chains(&pieces) {
                        if p.shape() == out.shape && own.is_factor() && !found.iter().any(|(q, _)| *q == p) {
                            found.push((p, left.times(own)));
                        }
                    }
                }
            }
        }
        (!found.is_empty()).then_some(found)
    }

    /// The values of the system that have these numbers.
    fn numbered(&self, all: Vec<(Piece, Linear)>, out: &Tensor) -> Known {
        let elem = elem(&out.dtype);
        let mut found = vec![];
        for (p, l) in &all {
            for (of, own) in self.program.chains.with(p.of) {
                let fits = self.program.whole.all()[of].elem == elem || is_whole(elem);
                if fits && l.compared(elem, &own) == Compared::Same && (p.sums.is_empty() || own.plus == 0.0) {
                    found.push(Piece { of, ..p.clone() });
                }
            }
        }
        if found.is_empty() { Err(self.misread(all, out, Reader::Other)) } else { Ok(found) }
    }

    fn misread(&self, all: Vec<(Piece, Linear)>, out: &Tensor, reader: Reader) -> Lost {
        Numbers { all, elem: elem(&out.dtype).into(), place: self.call.place.clone() }.lost(self.program, reader)
    }

    /// Numbers that the system does not have for this value. Views only give them another shape.
    fn numbers(&self, out: &Tensor) -> Option<Step> {
        let (op, elem) = (self.op(), elem(&out.dtype));
        if is_whole(elem) {
            return None;
        }
        if let Some(all) = self.linear(out) {
            return Some(Step::Numbers(Numbers { all, elem: elem.into(), place: self.call.place.clone() }));
        }
        let x = self.call.args.first()?.1.tensor()?;
        let Some(Step::Numbers(n)) = (self.step)(x).filter(|_| VIEWS.contains(&op) && x.dtype == out.dtype) else { return None };
        let mut all: Vec<(Piece, Linear)> = vec![];
        for (p, l) in n.all {
            for p in self.viewed(vec![p], out).unwrap_or_default() {
                all.extend(self.program.alike(vec![p]).into_iter().map(|p| (p, l)));
            }
        }
        all.retain(|(p, _)| p.shape() == out.shape);
        (!all.is_empty()).then_some(Step::Numbers(Numbers { all, ..n }))
    }

    /// A new tensor with one number in all cells.
    pub(crate) fn constant(&self, out: &Tensor) -> Option<Step> {
        let n = match self.op() {
            "zeros" | "zeros_like" | "new_zeros" | "zero_" => 0.0,
            "ones" | "ones_like" | "new_ones" => 1.0,
            "full" | "full_like" | "new_full" => if let Arg::Number(n) = *self.call.arg("fill_value") { n } else { return None },
            "scalar_tensor" => if let Arg::Number(n) = *self.call.arg("s") { n } else { return None },
            // torch.tensor(0.5), of which the log has the number since it writes `value`
            "lift_fresh" | "fill_" => if let Arg::Number(n) = *self.call.arg("value") { n } else { return None },
            _ => return None,
        };
        match elem(&out.dtype) {
            "f32" => Some(Step::Constant(f64::from(n as f32))),
            "f64" => Some(Step::Constant(n)),
            "i64" | "i32" if n.fract() == 0.0 => Some(Step::Constant(n)),
            // others round it in ways of their own
            _ => (n == 0.0 || n == 1.0).then_some(Step::Constant(n)),
        }
    }

    /// `softmax(query · key · scale) · value`, which PyTorch does at once, in an operation for each kind of device. With a mask it is
    /// understood only as `causal_inf`.
    fn attention(&self, out: &Tensor) -> Known {
        for (name, value) in &self.call.args {
            let plain = match name.as_str() {
                "query" | "key" | "value" | "compute_log_sumexp" | "return_debug_mask" | "enable_gqa" => true,
                "dropout_p" => *value == Arg::Number(0.0),
                "is_causal" | "attn_mask" => true,
                "attn_bias" | "dropout_mask" => *value == Arg::None,
                "scale" => matches!(value, Arg::Number(_) | Arg::None),
                _ => false,
            };
            if !plain {
                return Err(self.unknown(&format!(" with this {name}")));
            }
        }
        // it rounds once to a smaller type, and a system after each of the steps
        if !matches!(elem(&out.dtype), "f32" | "f64") {
            return Err(self.unknown(&format!(" in {}", elem(&out.dtype))));
        }
        let (q, k, v) = (self.read("query")?, self.read("key")?, self.read("value")?);
        let batch: String = ('a'..='h').take(q[0].dims.len().saturating_sub(2)).collect();
        let part = |two: &str| format!("{batch}{two}");
        let (last, before) = (|s: Vec<usize>| s.last().copied().unwrap_or(1), |s: Vec<usize>| s.iter().rev().nth(1).copied().unwrap_or(1));
        let shape = [&q[0].shape()[..batch.len()], &[before(q[0].shape()), before(k[0].shape())]].concat();
        if [&k, &v].iter().any(|x| x[0].dims.len() != q[0].dims.len()) || last(q[0].shape()) != last(k[0].shape()) {
            return Err(self.unknown(" of these shapes"));
        }
        let weights = Tensor { shape, ..out.clone() };
        let mut scores = self.program.alike(self.pairs("matmul", &q, &k, [&part("qd"), &part("kd"), &part("qk")], &weights)?);
        let scale = if let Arg::Number(n) = self.call.arg("scale") { *n } else { 1.0 / (last(q[0].shape()) as f64).sqrt() };
        if scale != 1.0 {
            let all: Vec<_> = self.chains(&scores).into_iter().map(|(p, l)| (p, l.scaled(scale))).collect();
            let known = self.numbered(all.clone(), &weights).map_err(|_| self.misread(all, &weights, Reader::Line("softmax")))?;
            scores = self.program.alike(known);
        }
        let mask = match (self.call.arg("is_causal"), self.call.arg("attn_mask")) {
            (Arg::Bool(false) | Arg::None, Arg::None) => None,
            (Arg::Bool(true), Arg::None) => Some(self.causal(&weights.shape)),
            (Arg::Bool(false) | Arg::None, Arg::Tensor { .. }) => Some(self.attention_mask("attn_mask")),
            _ => Some(None),
        };
        if let Some(mask) = mask {
            let mask = mask.ok_or_else(|| self.unknown(" with this mask"))?;
            scores = self.program.alike(self.masked(&scores, &mask, elem(&out.dtype)));
            if scores.is_empty() {
                return Err(self.unknown(" with a mask that the system does not have here"));
            }
        }
        let weights = self.unary_of("softmax", &scores, &weights, Some(-1))?;
        self.pairs("matmul", &self.program.alike(weights), &v, [&part("qk"), &part("kd"), &part("qd")], out)
    }

    fn unary(&self, name: &str, out: &Tensor, over: Option<i64>) -> Known {
        if let Some(step) = self.call.arg("self").tensor().and_then(|t| (self.step)(t)) {
            let lost = step.lost(self.program, Reader::Line(name), &self.call.place);
            return Err(Lost { sure: lost.sure && (name != "softmax" || self.weighs), ..lost });
        }
        let x = self.read("self").map_err(|e| Lost { sure: e.sure && e.back != Some(name), ..e })?;
        self.unary_of(name, &x, out, over)
    }

    /// `over`: a dimension that the operation needs all of.
    pub(crate) fn unary_of(&self, name: &str, all: &[Piece], out: &Tensor, over: Option<i64>) -> Known {
        self.whole_sums(name, all)?;
        let mut found = vec![];
        for p in all {
            let attrs = match over {
                None => vec![],
                Some(d) => match self.axis(p, d) {
                    Some(axis) => vec![format!("over={axis}")],
                    None => continue,
                },
            };
            let e = Expr { op: name.into(), attrs, reads: vec![p.of], result: 0, elem: elem(&out.dtype).into() };
            found.extend(self.program.whole.find(e).map(|of| Piece { of, ..p.clone() }));
        }
        match over {
            _ if !found.is_empty() => Ok(found),
            Some(d) if all.iter().all(|p| self.axis(p, d).is_none()) => Err(self.not_whole(name, &all[0])),
            _ => Err(self.not_there(name, &[&all[0]], out, 0)),
        }
    }

    /// Along one dimension. Of a rank that has only a piece of the axis, the result is a part of the sum.
    fn sum(&self, out: &Tensor) -> Known {
        let (dim, keep) = self.removed(out)?;
        let all = self.read("self")?;
        let found = self.summed(&all, dim, keep, out);
        if found.is_empty() { Err(self.not_there("sum", &[&all[0]], out, 0)) } else { Ok(found) }
    }

    /// The largest cell along one dimension.
    fn largest(&self, out: &Tensor) -> Known {
        let (dim, keep) = self.removed(out)?;
        let all = self.read("self")?;
        self.whole_sums("amax", &all)?;
        let axes: Vec<_> = all.iter().filter_map(|p| Some((p, self.axis(p, dim as i64)?))).collect();
        if axes.is_empty() {
            // the ranks can still put the largest of each piece together
            return Err(self.lost(false, format!("amax of {}, over cells that are not all of an axis", self.program.name(&all[0]))));
        }
        let mut found = vec![];
        for (p, axis) in axes {
            let e = Expr { op: "amax".into(), attrs: vec![format!("over={axis}")], reads: vec![p.of], result: 0, elem: elem(&out.dtype).into() };
            let mut dims = p.dims.clone();
            if keep { dims[dim].clear() } else { drop(dims.remove(dim)) }
            found.extend(self.program.whole.find(e).map(|of| Piece { of, dims, ..p.clone() }));
        }
        if found.is_empty() { Err(self.not_there("amax", &[&all[0]], out, 0)) } else { Ok(found) }
    }

    /// The only dimension that `sum` or `amax` goes over, and whether the result keeps it with one cell.
    pub(crate) fn removed(&self, out: &Tensor) -> Result<(usize, bool), Lost> {
        let x = self.call.arg("self").tensor().ok_or_else(|| self.unknown(""))?;
        if x.dtype != out.dtype {
            return Err(self.unknown(" in another element type"));
        }
        let dim = match self.call.arg("dim") {
            Arg::List(all) if all.len() == 1 => all[0].whole(),
            // all dimensions
            Arg::List(_) | Arg::None if x.shape.len() == 1 => Some(0),
            n => n.whole(),
        };
        let dim = dim.ok_or_else(|| self.unknown(" along several dimensions"))?.rem_euclid(x.shape.len().max(1) as i64) as usize;
        Ok((dim, *self.call.arg("keepdim") == Arg::Bool(true)))
    }

    /// The sums of the system over the cells of one dimension.
    pub(crate) fn summed(&self, all: &[Piece], dim: usize, keep: bool, out: &Tensor) -> Vec<Piece> {
        let mut found = vec![];
        for p in all {
            let axes: Vec<&str> = self.program.axes(p.of).into_iter().map(|a| a.0).collect();
            for (axis, dims, fixed, sums) in added(p, dim, keep, &axes) {
                let e = Expr { op: "sum".into(), attrs: vec![format!("over={axis}")], reads: vec![p.of], result: 0, elem: elem(&out.dtype).into() };
                let new = self.program.whole.find(e).map(|of| Piece { of, dims, fixed, sums });
                found.extend(new.filter(|p| !found.contains(p)));
            }
        }
        found
    }

    /// The bounds of a `clamp`, the lower one first.
    pub(crate) fn bounds(&self) -> Result<Vec<(&'static str, f64)>, Lost> {
        let mut bounds = vec![];
        for (arg, name) in [("min", "clamp_min"), ("max", "clamp_max")] {
            match self.call.arg(arg) {
                Arg::Number(n) => bounds.push((name, *n)),
                Arg::None => {}
                _ => return Err(self.unknown(" with a tensor")),
            }
        }
        Ok(bounds)
    }

    /// PyTorch does both bounds at once, first the lower one. The other order is the same unless they are the wrong way round.
    fn clamp(&self, out: &Tensor) -> Known {
        let bounds = self.bounds()?;
        let x = self.read("self")?;
        let first = self.clamped(&x, &bounds, out);
        match bounds[..] {
            [low, high] if low.1 <= high.1 => first.or_else(|e| self.clamped(&x, &[high, low], out).map_err(|_| e)),
            _ => first,
        }
    }

    /// One `clamp_min` or `clamp_max` after the other.
    fn clamped(&self, x: &[Piece], bounds: &[(&str, f64)], out: &Tensor) -> Known {
        let mut made = x.to_vec();
        for (name, by) in bounds {
            self.whole_sums(name, &made)?;
            let mut found = vec![];
            for p in &made {
                let same = |e: &&Expr| e.op == *name && e.reads == [p.of] && e.elem == elem(&out.dtype) && number_of(e, "by").is_some_and(|n| compared(&e.elem, n, *by) == Compared::Same);
                found.extend(self.program.whole.all().iter().filter(same).filter_map(|e| Some(Piece { of: self.program.whole.find(e.clone())?, ..p.clone() })));
            }
            if found.is_empty() {
                let near = self.program.whole.all().iter().find(|e| e.op == *name && made.iter().any(|p| e.reads == [p.of])).and_then(|e| number_of(e, "by"));
                // as on a line
                let shown = |n: f64| Decimal::new(n).map_or(n.to_string(), |d| d.to_string());
                let but = near.map_or("which the system does not compute".to_string(), |n| format!("and the system has by={}", shown(n)));
                // an infinite bound does nothing, or makes all cells the same
                let sure = self.program.understood && by.is_finite() && !made.iter().any(|p| self.program.blind[p.of]);
                // a factor can come after the bound: max(x · 2, 1) is max(x, 0.5) · 2
                return Err(Lost { way: true, ..self.lost(sure, format!("{name} of {} by={}, {but}", self.program.name(&made[0]), shown(*by))) });
            }
            made = self.program.alike(found);
        }
        Ok(made)
    }

    fn not_whole(&self, name: &str, x: &Piece) -> Lost {
        self.lost(self.program.understood, format!("{name} of {}, over cells that are not all of an axis", self.program.name(x)))
    }

    fn whole_sums(&self, name: &str, x: &[Piece]) -> Result<(), Lost> {
        if x[0].sums.is_empty() {
            return Ok(());
        }
        let back = match name {
            "exp" => Some("log"),
            "log" => Some("exp"),
            _ => None,
        };
        Err(Lost { back, ..self.lost(true, format!("{name} of {}, before the ranks added up their parts", self.program.name(&x[0]))) })
    }

    /// The axis that this dimension is all of.
    pub(crate) fn axis(&self, p: &Piece, dim: i64) -> Option<String> {
        let d = &p.dims[dim.rem_euclid(p.dims.len().max(1) as i64) as usize];
        let axes = self.program.axes(p.of);
        // of an axis with one cell nothing is left to see
        axes.iter().find(|(a, n)| *n > 1 && *d == full(a, *n)).map(|(a, _)| a.to_string())
    }

    fn topk(&self, outs: &[&Tensor]) -> Result<Vec<Known>, Lost> {
        let all = self.read("self")?;
        self.whole_sums("topk", &all)?;
        let (k, dim) = (self.call.arg("k").whole(), self.call.arg("dim").whole().unwrap_or(-1));
        let found = outs.iter().enumerate().map(|(result, o)| {
            // the numbers of the cells are i64 in PyTorch, whatever the system has
            let elem = if result == 1 { "i32" } else { elem(&o.dtype) };
            let mut found = vec![];
            for (n, p) in all.iter().flat_map(|p| self.chosen(p, dim, result, elem)) {
                if Some(n as i64) == k && !found.contains(&p) {
                    found.push(p);
                }
            }
            found
        });
        let found: Vec<Vec<Piece>> = found.collect();
        if all.iter().all(|p| self.axis(p, dim).is_none()) {
            return Err(self.not_whole("topk", &all[0]));
        }
        let each = found.into_iter().zip(outs).enumerate();
        Ok(each.map(|(k, (f, o))| if f.is_empty() { Err(self.not_there("topk", &[&all[0]], o, k)) } else { Ok(f) }).collect())
    }

    /// A result of each `topk` that the system does along this dimension of the piece, with how many cells that takes.
    fn chosen(&self, p: &Piece, dim: i64, result: usize, elem: &str) -> Vec<(usize, Piece)> {
        let Some(axis) = self.axis(p, dim) else { return vec![] };
        // the system has a name for the new axis, which PyTorch does not
        let names = self.program.whole.all().iter().filter(|e| matches!(e.op.as_str(), "topk" | "top_k") && e.reads == [p.of]).filter_map(|e| Some((&e.op, e.attrs.get(1)?.strip_prefix("k=")?.split_once(':')?)));
        names.filter_map(|(op, (name, size))| {
            let e = Expr { op: op.clone(), attrs: vec![format!("over={axis}"), format!("k={name}:{size}")], reads: vec![p.of], result, elem: elem.into() };
            let (n, mut dims) = (size.parse().ok()?, p.dims.clone());
            let at = dim.rem_euclid(dims.len() as i64) as usize;
            dims[at] = full(name, n);
            Some((n, Piece { of: self.program.whole.find(e)?, dims, ..p.clone() }))
        }).collect()
    }

    /// Where the largest cell along a dimension is: the first number that a `topk` of the system gives, which can be i64 there too.
    fn argmax(&self, out: &Tensor) -> Known {
        let x = self.call.arg("self").tensor().ok_or_else(|| self.unknown(""))?;
        let dim = match self.call.arg("dim") {
            Arg::None if x.shape.len() == 1 => 0,
            d => d.whole().ok_or_else(|| self.unknown(" along several dimensions"))?,
        };
        let (all, keep) = (self.read("self")?, *self.call.arg("keepdim") == Arg::Bool(true));
        self.whole_sums("argmax", &all)?;
        if all.iter().all(|p| self.axis(p, dim).is_none()) {
            return Err(self.lost(false, format!("argmax of {}, over cells that are not all of an axis", self.program.name(&all[0]))));
        }
        let at = dim.rem_euclid(x.shape.len().max(1) as i64) as usize;
        let first: Vec<Piece> = all.iter().flat_map(|p| self.chosen(p, dim, 1, "i32")).filter_map(|(_, p)| p.taken(at, 0, 1, keep)).collect();
        if first.is_empty() {
            return Err(self.unknown(&format!(" of {}, of which the system has no topk", self.program.name(&all[0]))));
        }
        let mut found = self.program.alike(first);
        found.extend(self.unary_of("convert", &found, out, None).unwrap_or_default());
        Ok(found)
    }

    /// Dimensions are counted from the last one.
    pub(crate) fn elementwise(&self, name: &str, a: Vec<Piece>, b: Vec<Piece>, out: &Tensor) -> Known {
        let all: String = ('a'..='z').take(out.shape.len()).collect();
        let last = |n: usize| &all[all.len() - n..];
        let (l, r) = (last(a[0].dims.len()).to_string(), last(b[0].dims.len()).to_string());
        self.pairs(name, &a, &b, [&l, &r, &all], out)
    }

    fn binary(&self, name: &str, (a, b): (&str, &str), letters: [&str; 3], out: &Tensor) -> Known {
        self.pairs(name, &self.read(a)?, &self.read(b)?, letters, out)
    }

    /// `letters`: which dimensions of the operands and of the result belong together. One that the result does not have is summed.
    fn pairs(&self, name: &str, all_a: &[Piece], all_b: &[Piece], letters: [&str; 3], out: &Tensor) -> Known {
        let (a, b) = (&all_a[0], &all_b[0]);
        // the names of the axes do not matter for this
        if !takes_sums(name, !a.sums.is_empty(), !b.sums.is_empty()) {
            let (x, y) = (self.program.name(a), self.program.name(b));
            return Err(self.lost(true, format!("{name} of {x} and {y}, before the ranks added up their parts")));
        }
        let mut found: Vec<Piece> = vec![];
        for a in all_a {
            for b in all_b {
                for made in combined(a, b, letters, &self.shared(a, b)) {
                    let e = Expr { op: name.into(), attrs: made.over, reads: vec![a.of, b.of], result: 0, elem: elem(&out.dtype).into() };
                    let new = self.program.whole.find(e).map(|of| Piece { of, dims: made.dims, fixed: made.fixed, sums: made.sums });
                    if let Some(new) = new.filter(|p| !found.contains(p)) {
                        found.push(new);
                    }
                }
            }
        }
        if found.is_empty() { Err(self.not_there(name, &[a, b], out, 0)) } else { Ok(found) }
    }

    /// The axes that both have.
    fn shared(&self, a: &Piece, b: &Piece) -> Vec<String> {
        let other = self.program.axes(b.of);
        self.program.axes(a.of).iter().filter(|x| other.contains(x)).map(|x| x.0.to_string()).collect()
    }

    fn not_there(&self, name: &str, reads: &[&Piece], out: &Tensor, result: usize) -> Lost {
        let names: Vec<String> = reads.iter().map(|p| self.program.name(p)).collect();
        let sorted = |mut ids: Vec<moonlet_same::Id>| {
            ids.sort_unstable();
            ids
        };
        let near = |e: &&Expr| e.op == name && e.result == result && sorted(e.reads.clone()) == sorted(reads.iter().map(|p| p.of).collect());
        let why = match self.program.whole.all().iter().find(near) {
            Some(e) if e.elem != elem(&out.dtype) && result == 0 => format!("but the result is {}, and {} in the system", elem(&out.dtype), e.elem),
            Some(e) if matches!(name, "sub" | "div") && e.reads.iter().ne(reads.iter().map(|p| &p.of)) => "but the system has them the other way round".into(),
            Some(_) => "but the system does this along other axes".into(),
            None => "which the system does not compute".into(),
        };
        // other numbers of tokens can be the same ones, counted from the end or in a piece of a table
        // a softmax can be written with exp, a rotation in many ways, √(x ⊙ w) as √x ⊙ √w, log(x ⊙ w) as log x + log w, and the
        // sum of x ⊙ w as x @ w, or that of x · 2 as twice that of x. So can the largest, which topk, amax and a sort all give
        let sums = name == "matmul" && self.program.whole.all().iter().any(|e| e.op == "sum");
        let part = sums || matches!(name, "exp" | "log" | "cos" | "sin" | "sqrt" | "sum" | "amax" | "topk") || norm::can_begin(self, name, reads);
        // the system can take one entry first, and a program last: x[-1] @ w and (x @ w)[-1]
        let later = |e: &Expr| e.op == "select" && e.attrs[0].strip_prefix("axis=").is_some_and(|a| reads.iter().any(|p| p.dims.iter().flatten().any(|d| d.axis == a)));
        // a number can come later, x ⊙ w · 2 and (x · 2) ⊙ w, but not after softmax, or whatever reads just this value with a number
        let (all, chains) = (self.program.whole.all(), &self.program.chains);
        let own: Vec<moonlet_same::Id> = reads.iter().map(|p| p.of).collect();
        let numbers = |e: &Expr| {
            let same = matches!(name, "mul" | "matmul" | "add" | "sub" | "div");
            let fits = e.op == name || same && matches!((e.op.as_str(), name), ("add", "sub") | ("sub", "add"));
            fits && chains.read_alike(&e.reads, &own) && sorted(e.reads.clone()) != sorted(own.clone()) && {
                let ((x, l), (y, m)) = (chains.from(e.reads[0]), chains.from(own[0]));
                same || x != y || undone(Reader::Line(name), &all[own[0]].elem, &m, &l)
            }
        };
        // a rotation can be written with the halves of a value, or with complex numbers
        let turned = |p: &&Piece| rotate::rotates(self, p.of) && (name != "matmul" || p.fixed.keys().any(|d| d.count % 2 == 0));
        // numbers can be put together in another order: (x ⊙ cos) ⊙ 2 and x ⊙ (cos ⊙ 2)
        let made = reads.iter().any(|p| self.program.tables.cells(p).is_some());
        // a rank can compute a sum in two steps
        let steps = name == "add" && reads.iter().all(|p| !p.sums.is_empty() && p.of == reads[0].of) && reads[0].sums != reads[1].sums;
        let blind = matches!(name, "mul" | "matmul" | "add" | "sub" | "div" | "maximum" | "minimum") && reads.iter().any(|p| self.program.blind[p.of]);
        let part = part || blind || name == "softmax" && !self.weighs || made || steps || all.iter().any(numbers) || matches!(name, "mul" | "add" | "sub" | "matmul") && reads.iter().any(turned);
        let sure = self.program.understood && !part && !is_whole(elem(&out.dtype)) && !self.program.whole.all().iter().any(later);
        let way = !self.program.whole.all().iter().any(|e| near(&e));
        Lost { way, ..self.lost(sure, format!("{name} of {}, {why}", names.join(" and "))) }
    }
}

/// Whether an operation of two operands gives a part of the sum if each rank does it with its parts. `a` and `b`: which ones are parts.
fn takes_sums(name: &str, a: bool, b: bool) -> bool {
    match name {
        "add" | "sub" => a == b,
        "maximum" | "minimum" => !a && !b,
        "div" => !b,
        _ => !a || !b,
    }
}

/// The number that a line of the system has.
pub(crate) fn number_of(e: &Expr, key: &str) -> Option<f64> {
    e.attrs.iter().find_map(|a| a.strip_prefix(key)?.strip_prefix('=')).and_then(|n| n.parse().ok())
}

/// A piece of a product or of something elementwise.
#[derive(Debug, PartialEq, Eq)]
struct Paired {
    /// The axes that were summed.
    over: Vec<String>,
    dims: Vec<Dim>,
    fixed: Fixed,
    sums: Vec<Fixed>,
}

/// What a sum along a dimension can be: the axis, and the dimensions, the fixed digits and the terms of the result. Of an axis with one cell
/// here nothing says that it is this dimension, so there can be several answers, which are all right.
fn added(p: &Piece, dim: usize, keep: bool, axes: &[&str]) -> Vec<(String, Vec<Dim>, Fixed, Vec<Fixed>)> {
    let mut dims = p.dims.clone();
    let gone = if keep { std::mem::take(&mut dims[dim]) } else { dims.remove(dim) };
    let elsewhere = |axis: &str| dims.iter().flatten().any(|d| d.axis == axis);
    let mut all = vec![];
    for axis in axes.iter().filter(|a| gone.iter().all(|d| d.axis == **a) && !elsewhere(a)) {
        let (terms, fixed): (Fixed, Fixed) = p.fixed.clone().into_iter().partition(|(d, _)| d.axis == **axis);
        let mut sums = p.sums.clone();
        if sums.iter().any(|s| s.keys().any(|d| terms.keys().any(|t| t.axis == d.axis))) {
            continue;
        }
        if sums.is_empty() && !terms.is_empty() {
            sums.push(Fixed::new());
        }
        sums.iter_mut().for_each(|s| s.extend(terms.clone()));
        all.push((axis.to_string(), dims.clone(), fixed, sums));
    }
    all
}

/// What the dimensions mean for the axes `shared`, which both operands have. Several answers are all right: of an axis that both have one
/// cell of, nothing says whether it is summed. None if this is no computation over named axes.
fn combined(a: &Piece, b: &Piece, [la, lb, lo]: [&str; 3], shared: &[String]) -> Vec<Paired> {
    let dim = |p: &Piece, letters: &str, l: char| letters.find(l).map_or(vec![], |k| p.dims[k].clone());
    let has = |d: &Dim, axis: &str| d.iter().any(|x| x.axis == axis);
    let mut letters: Vec<char> = la.chars().chain(lb.chars()).collect();
    letters.sort_unstable();
    letters.dedup();
    let (mut over, mut open) = (vec![], vec![]);
    // what each dimension of the result is, and the axes in it that `a` has too
    let mut kept_dims: Vec<(char, Dim)> = vec![];
    let mut kept_axes: Vec<String> = vec![];
    for l in &letters {
        let (x, y, summed) = (dim(a, la, *l), dim(b, lb, *l), !lo.contains(*l));
        // a sum over cells that are repeated counts them several times
        if summed && (x != y || x.iter().any(Digit::is_copy)) {
            return vec![];
        }
        let Some(parts) = aligned(&x, &y) else { return vec![] };
        // a shared axis has one place, and one that is not shared cannot be in the same dimension of both
        let one_place = |[x, y]: &[Dim; 2]| x.iter().chain(y).all(|d| d.is_copy() || shared.contains(&d.axis) == (has(x, &d.axis) && has(y, &d.axis)));
        if !parts.iter().all(one_place) {
            return vec![];
        }
        if summed {
            over.extend(x.iter().map(|d| d.axis.clone()));
        } else {
            kept_axes.extend(parts.iter().flat_map(|[x, _]| x).map(|d| d.axis.clone()));
            kept_dims.push((*l, merged(parts.into_iter().flat_map(|[x, y]| if x.iter().all(Digit::is_copy) && !y.is_empty() { y } else { x }))));
        }
    }
    let sums_exist = letters.iter().any(|l| !lo.contains(*l));
    for axis in shared {
        let of = |p: &Piece| p.fixed.iter().filter(|(d, _)| d.axis == *axis).map(|(d, n)| (d.clone(), *n)).collect::<Vec<_>>();
        if of(a) != of(b) {
            return vec![];
        }
        let kept = kept_axes.contains(axis);
        let summed = over.contains(axis);
        if kept && summed {
            return vec![];
        }
        if !kept && !summed && sums_exist {
            open.push(axis.clone());
        }
    }
    over.sort_unstable();
    over.dedup();
    let dims: Vec<Dim> = lo.chars().map(|l| kept_dims.iter().find(|(k, _)| *k == l).map_or(vec![], |(_, d)| d.clone())).collect();
    let mut all = vec![];
    for choice in 0..1usize << open.len().min(8) {
        let mut over = over.clone();
        over.extend(open.iter().enumerate().filter(|(k, _)| choice >> k & 1 == 1).map(|(_, a)| a.clone()));
        let of_both = a.fixed.iter().chain(&b.fixed).map(|(d, n)| (d.clone(), *n));
        let (terms, fixed): (Fixed, Fixed) = of_both.partition(|(d, _)| over.contains(&d.axis));
        // a sum of a product with a part of a sum is over both
        let mut sums = if a.sums.is_empty() { b.sums.clone() } else { [a.sums.clone(), b.sums.clone()].concat() };
        if sums.is_empty() && !terms.is_empty() {
            sums.push(Fixed::new());
        }
        if sums.iter().any(|s| s.keys().any(|d: &Digit| terms.keys().any(|t| t.axis == d.axis))) {
            continue;
        }
        sums.iter_mut().for_each(|s| s.extend(terms.clone()));
        all.push(Paired { over, dims: dims.clone(), fixed, sums });
    }
    all
}

/// Joins pieces that are each known in several ways. The error says whether the run does something else, and what.
pub(crate) fn joined(program: &Program, parts: &[Vec<Piece>], shape: impl Fn(&Piece) -> Option<Piece>, dim: usize) -> Result<Vec<Piece>, (bool, String)> {
    use crate::piece::Unjoined;
    let (mut found, mut why) = (vec![], None);
    for first in &parts[0] {
        let fit = |p: &&Piece| p.of == first.of && p.dims == first.dims;
        let Some(all) = parts.iter().map(|x| shape(x.iter().find(fit)?)).collect::<Option<Vec<_>>>() else { continue };
        match Piece::joined(&all.iter().collect::<Vec<_>>(), dim) {
            Ok(p) => found.push(p),
            Err(e) => _ = why.get_or_insert((first, e)),
        }
    }
    if !found.is_empty() {
        return Ok(found);
    }
    // two halves of a table can have the same cells, and then nothing says which one this is
    // and what a system cuts a program can join again, or join first what the system joins later
    let open = program.parted.contains(&true) || parts.iter().any(|x| x.iter().enumerate().any(|(k, p)| x[..k].iter().any(|q| q.of == p.of && q.dims == p.dims)));
    let names: Vec<String> = parts.iter().map(|p| program.name(&p[0])).collect();
    Err(match why {
        Some((p, Unjoined::Order(order))) => (!open, format!("the pieces of {} are joined in the order {order:?}", program.name(p))),
        Some((p, Unjoined::Same)) => (!open, format!("the same piece of {} is joined several times", program.name(p))),
        Some((p, Unjoined::Numbers(n))) => (false, format!("the pieces {n:?} of {} are joined, which are no equal part of it", program.name(p))),
        _ => (!open && names.windows(2).any(|n| n[0] != n[1]), format!("pieces of {} are joined", names.join(" and "))),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    fn piece(dims: &[&[&str]], fixed: &[(&str, usize)]) -> Piece {
        let digit = |a: &&str| Digit::new(a, 1, 4);
        Piece {
            of: 0,
            dims: dims.iter().map(|d| d.iter().map(digit).collect()).collect(),
            fixed: fixed.iter().map(|(a, k)| (Digit::new(a, 4, 2), *k)).collect(),
            sums: vec![],
        }
    }

    fn over(a: &Piece, b: &Piece, shared: &[&str]) -> Vec<String> {
        combined(a, b, ["ik", "kj", "ij"], &shared.iter().map(|s| s.to_string()).collect::<Vec<_>>()).iter().map(|m| format!("{:?} {}", m.over, m.sums.len())).collect()
    }

    #[test_case(&[("h", 0)], &[("h", 0)], &["h"] => vec!["[\"h\"] 1"]; "the same cells of h")]
    #[test_case(&[], &[], &["h"] => vec!["[\"h\"] 0"]; "all cells of h")]
    #[test_case(&[("h", 0)], &[("h", 1)], &["h"] => Vec::<String>::new(); "other cells of h")]
    #[test_case(&[], &[], &["h", "f"] => Vec::<String>::new(); "an axis of both in another place")]
    #[test_case(&[("b", 1)], &[("b", 1)], &["h", "b"] => vec!["[\"h\"] 0", "[\"h\", \"b\"] 1"]; "an axis that nobody sees")]
    fn products(a: &[(&str, usize)], b: &[(&str, usize)], shared: &[&str]) -> Vec<String> {
        over(&piece(&[&["t"], &["h"]], a), &piece(&[&["h"], &["f"]], b), shared)
    }

    /// `a` has h whole, and is repeated along the first dimension. With `b` cut in two there, each half of `b` goes with all of h.
    #[test_case(&["", "t"], &["g", "t"], &["t"] => Some(vec!["g".to_string(), "t".into()]); "repeated for the groups")]
    #[test_case(&["t", ""], &["t", "g"], &["t"] => Some(vec!["t".to_string(), "g".into()]); "the other order")]
    #[test_case(&["t", ""], &["g", "t"], &["t"] => None; "repeated in another order than the groups")]
    #[test_case(&["", "t"], &["t", "g"], &["t"] => None; "the other way round")]
    #[test_case(&["", "t"], &["u", "t"], &["t", "u"] => None; "repeated where both have an axis")]
    #[test_case(&["", "t"], &["", "t"], &["t"] => Some(vec![String::new(), "t".into()]); "both repeated")]
    fn repeated_cells(a: &[&str], b: &[&str], shared: &[&str]) -> Option<Vec<String>> {
        let shared: Vec<String> = shared.iter().map(|s| s.to_string()).collect();
        let made = combined(&piece(&[a, &["h"]], &[]), &piece(&[b, &["h"]], &[]), ["bh", "bh", "bh"], &[&shared[..], &["h".into()]].concat());
        made.first().map(|m| m.dims[0].iter().map(|d| d.axis.clone()).collect())
    }

    /// `x : {t:8, h:8}`, of which a rank has 4 cells of t and the second half of h.
    #[test_case(&[&["t"], &["h"]], 1, false => vec!["h 1 0 1"]; "a part of the sum")]
    #[test_case(&[&["t"], &["h"]], 1, true => vec!["h 2 0 1"]; "the dimension stays")]
    #[test_case(&[&["t"], &["h"]], 0, false => vec!["t 1 1 0"]; "another axis, of which h stays cut")]
    #[test_case(&[&["t", "h"]], 0, false => Vec::<String>::new(); "two axes in one dimension")]
    #[test_case(&[&["h"], &["h"]], 0, false => Vec::<String>::new(); "an axis that is also elsewhere")]
    #[test_case(&[&["t"], &["", "h"]], 1, false => Vec::<String>::new(); "repeated cells")]
    #[test_case(&[&["t"], &[]], 1, false => vec!["h 1 0 1"]; "one cell")]
    fn sums(dims: &[&[&str]], dim: usize, keep: bool) -> Vec<String> {
        let p = piece(dims, &[("h", 1)]);
        added(&p, dim, keep, &["t", "h"]).into_iter().map(|(a, dims, fixed, sums)| format!("{a} {} {} {}", dims.len(), fixed.len(), sums.len())).collect()
    }

    /// Of two whole values, a part and a whole value, a whole value and a part, and two parts.
    #[test_case("add" => [true, false, false, true]; "add")]
    #[test_case("sub" => [true, false, false, true]; "sub")]
    #[test_case("div" => [true, true, false, false]; "div")]
    #[test_case("mul" => [true, true, true, false]; "mul")]
    #[test_case("maximum" => [true, false, false, false]; "maximum")]
    #[test_case("minimum" => [true, false, false, false]; "minimum")]
    fn parts_of_a_sum(name: &str) -> [bool; 4] {
        [(false, false), (true, false), (false, true), (true, true)].map(|(a, b)| takes_sums(name, a, b))
    }

    /// If a piece can be either half of a table, two of them can be the whole table.
    #[test]
    fn halves_with_the_same_cells() {
        let system = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {h:4} f32\n  return x\n";
        let program = Program::of(&moonlet::System::parse("s", system).unwrap(), &moonlet::ops::known()).unwrap();
        let half = |k: usize| Piece { of: 0, dims: vec![vec![Digit::new("h", 1, 2)]], fixed: [(Digit::new("h", 2, 2), k)].into(), sums: vec![] };
        let sure = |parts: &[Vec<Piece>]| joined(&program, parts, |p| Some(p.clone()), 0).map_err(|e| e.0);
        let either = vec![half(0), half(1)];
        assert_eq!(sure(&[vec![half(0)], vec![half(0)]]), Err(true));
        assert_eq!(sure(&[either.clone(), either]), Err(false));
    }

    #[test]
    fn a_sum_over_repeated_cells_is_not_known() {
        let x = piece(&[&["t"], &["", "h"]], &[]);
        assert!(combined(&x, &x, ["ti", "ti", "t"], &["t".into(), "h".into()]).is_empty());
        assert_eq!(combined(&x, &x, ["ti", "ti", "ti"], &["t".into(), "h".into()]).len(), 1);
    }

    #[test]
    fn a_dimension_with_other_axes_is_not_summed() {
        // the sizes are the same
        assert!(over(&piece(&[&["t"], &["h"]], &[]), &piece(&[&["f"], &["h"]], &[]), &["h"]).is_empty());
    }

    const SUM: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load a ← ext → a : {t:6, k:4/chip} f32
  chip:ld2: load b ← ext → b : {k:4/chip} f32
  chip:m1: matmul a[t, k/chip], b[k/chip] contract=k → c.p : {t:6} f32 +chip  after(chip:ld1, chip:ld2)
  chip:e1: scale c.p[t] by=0.5 → d.p : {t:6} f32 +chip  after(chip:m1)
  nvswitch:ar1: all_reduce d.p group=chip op=sum order=[0 1] → d : {t:6} f32 ^  after(chip:e1)
  return d
";

    /// What is said of both ranks if they do this with their part of the sum, `%2`.
    fn sum(run: &str) -> String {
        let log = |r: usize| {
            let text = format!("moonlet log 1\ntorch 2.16.0\nrank {r} of 2\ninput a %0:float32[6,2]&0 at [0,{0}]\ninput b %1:float32[2]&1 at [{0}]\n\
aten::mv(self=%0, vec=%1) -> %2:float32[6]&2 @ f.py:1\n{run}finished\n", 2 * r);
            (format!("rank{r}.log"), text)
        };
        said(SUM, &[log(0), log(1)])
    }

    fn said(system: &str, logs: &[(String, String)]) -> String {
        match crate::follow(&moonlet::System::parse("s", system).unwrap(), logs, &moonlet::ops::known()).unwrap() {
            crate::Answer::Matches(_) => "matches".into(),
            crate::Answer::Different(f) => format!("different: {}", f[0].text),
            crate::Answer::LooksEqual(f) => format!("looks equal: {}", f[0].text),
            crate::Answer::Unclear(f) => format!("unclear: {}", f[0].text),
        }
    }

    /// A run can count the rows of a table from the end, and has the same rows.
    #[test_case("", "add(self=%0, other=-8, alpha=1)" => "unclear: the result is not y: offset by=-8.0 of ids, which the system does not compute (f.py:1)"; "a number")]
    #[test_case("", "add(self=%0, other=%0, alpha=1)" => "other rows"; "numbers of the run")]
    #[test_case("  chip:e2: offset ids[tok] by=1 → next : {tok:3} i64  after(chip:ld1)\n", "add(self=%0, other=-7, alpha=1)"
        => "unclear: the result is not y: offset of ids by=-7.0, and by=1.0 in the system (f.py:1)"; "another number than in the system")]
    fn numbers_of_rows(line: &str, op: &str) -> String {
        let said = rows_and("i64", line, &format!("input ids %0:int64[3]&0\ninput t %1:float32[8,4]&1\naten::{op} -> %2:int64[3]&2 @ f.py:1\n\
aten::embedding(weight=%1, indices=%2) -> %3:float32[3,4]&3 @ f.py:2\nresult %3 @ f.py:3\n"));
        // which cell it is depends on the inputs
        if said.starts_with("different: cell [") { "other rows".into() } else { said }
    }

    /// Both ranks do something with their part of a sum before it is added up. A factor can be there, and a number would be added twice.
    #[test_case("mul" => "matches"; "a factor")]
    #[test_case("add" => "different: all_reduce of something else than the system has: offset of c.p, before the ranks added up their parts (f.py:2)"; "a number that is added")]
    fn a_number_and_a_part_of_a_sum(op: &str) -> String {
        sum(&format!("aten::{op}(self=%2, other=0.5, alpha=1) -> %3:float32[6]&3 @ f.py:2\n\
begin 0 c10d::allreduce_(tensors=[%3]) group 0 [0,1] reduce sum @ f.py:3\nwaited 0\nresult %3 @ f.py:4\n"))
    }

    /// `exp` and `log` take each other back, also on a part of a sum. With the factor of the system the run is right.
    #[test_case("exp", "log", 0.5 => "unclear: all_reduce of something else than the system has: exp of c.p, before the ranks added up their parts (f.py:2)"; "log after exp")]
    #[test_case("log", "exp", 0.5 => "unclear: all_reduce of something else than the system has: log of c.p, before the ranks added up their parts (f.py:2)"; "exp after log")]
    #[test_case("exp", "log", 1.0 => "different: cell [3] of d is 8.7964, and 4.3982 in the system, for random inputs"; "log after exp, and no factor")]
    #[test_case("exp", "exp", 0.5 => "different: all_reduce of something else than the system has: exp of c.p, before the ranks added up their parts (f.py:2)"; "exp twice")]
    #[test_case("sqrt", "log", 0.5 => "different: all_reduce of something else than the system has: sqrt of c.p, before the ranks added up their parts (f.py:2)"; "log after something else")]
    fn a_function_and_its_inverse_on_a_part_of_a_sum(first: &str, then: &str, by: f64) -> String {
        sum(&format!("aten::{first}(self=%2) -> %3:float32[6]&3 @ f.py:2\naten::{then}(self=%3) -> %4:float32[6]&4 @ f.py:2\n\
aten::mul(self=%4, other={by}) -> %5:float32[6]&5 @ f.py:2\n\
begin 0 c10d::allreduce_(tensors=[%5]) group 0 [0,1] reduce sum @ f.py:3\nwaited 0\nresult %5 @ f.py:4\n"))
    }

    /// An exchange writes to a tensor that got another shape after it began.
    #[test]
    fn another_shape_before_the_wait() {
        let said = sum("aten::mul(self=%2, other=0.5) -> %3:float32[6]&3 @ f.py:2\naten::unsqueeze(self=%3, dim=0) -> %4:float32[1,6]&3 @ f.py:3\n\
begin 0 c10d::allreduce_(tensors=[%4]) group 0 [0,1] reduce sum @ f.py:4\naten::squeeze_(self=!%4, dim=0) -> %4:float32[6]&3 @ f.py:5\nwaited 0\nresult %4 @ f.py:6\n");
        assert!(said.starts_with("unclear: ") && said.contains("aten::squeeze_ before it is waited for"), "{said}");
    }

    /// Rows of a table for numbers of the type `system`, and what a run with other numbers says.
    fn rows(system: &str, run: &str) -> String {
        rows_and(system, "", run)
    }

    fn rows_and(system: &str, line: &str, run: &str) -> String {
        let text = format!("topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram
  chip:ld1: load ids ← ext → ids : {{tok:3}} {system}\n  chip:ld2: load t ← ext → t : {{v:8, h:4}} f32
  chip:e1: lookup t[v, h], ids[tok] axis=v → y : {{tok:3, h:4}} f32  after(chip:ld1, chip:ld2)\n{line}  return y\n");
        let log = format!("moonlet log 1\ntorch 2.16.0\nrank 0 of 1\n{run}finished\n");
        said(&text, &[("r".into(), log)])
    }

    #[test_case("i32", "int64", "int32" => "matches"; "long numbers for short ones")]
    #[test_case("i64", "int32", "int64" => "matches"; "short numbers for long ones")]
    #[test_case("i64", "int64", "int32" => "looks equal: the result is not y: _to_copy to smaller numbers, which is not understood here (f.py:1)"; "numbers that may not fit")]
    #[test_case("i32", "float32", "int64" => "different: the input ids is f32, and i32 in the system"; "numbers that are not whole")]
    fn sizes_of_whole_numbers(system: &str, from: &str, to: &str) -> String {
        rows(system, &format!("input ids %0:{from}[3]&0\ninput t %1:float32[8,4]&1\naten::_to_copy(self=%0) -> %2:{to}[3]&2 @ f.py:1\n\
aten::embedding(weight=%1, indices=%2) -> %3:float32[3,4]&3 @ f.py:2\nresult %3 @ f.py:3\n"))
    }

    /// The first number of a `topk` of the system is where the largest cell is.
    #[test_case("argmax(self=%0, dim=-1, keepdim=false) -> %9:int64[2]&9" => "matches"; "of each row")]
    #[test_case("max(self=%0, dim=1, keepdim=false) -> [%8:float32[2]&8, %9:int64[2]&9]" => "matches"; "with the cell itself")]
    #[test_case("argmax(self=%0, dim=1, keepdim=true) -> %7:int64[2,1]&7 @ f.py:2\naten::squeeze(self=%7, dim=1) -> %9:int64[2]&7" => "matches"; "with a dimension that goes later")]
    #[test_case("argmin(self=%0, dim=1, keepdim=false) -> %9:int64[2]&9" => "different"; "the smallest one")]
    #[test_case("argmax(self=%1, dim=0, keepdim=false) -> %9:int64[2]&9" => "different"; "along another dimension")]
    fn where_the_largest_is(line: &str) -> &'static str {
        let system = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {t:2, h:2} f32\n  chip:e1: topk x[t, h] over=h k=best:2 → v : {t:2, best:2} f32, id : {t:2, best:2} i32  after(chip:ld1)
  chip:e2: select id[t, best] axis=best index=0 → a : {t:2} i32  after(chip:e1)\n  chip:e3: convert a[t] → y : {t:2} i64  after(chip:e2)\n  return y\n";
        let log = format!("moonlet log 1\ntorch 2.16.0\nrank 0 of 1\ninput x %0:float32[2,2]&0 at [0,0]\naten::view(self=%0, size=[2, 2]) -> %1:float32[2,2]&0 @ f.py:1\naten::{line} @ f.py:2\nresult %9 @ f.py:3\nfinished\n");
        match crate::follow(&moonlet::System::parse("s", system).unwrap(), &[("r".into(), log)], &moonlet::ops::known()).unwrap() {
            crate::Answer::Matches(_) => "matches",
            crate::Answer::Different(_) => "different",
            crate::Answer::LooksEqual(_) => "looks equal",
            crate::Answer::Unclear(_) => "unclear",
        }
    }

    /// The system takes x apart into 2 and 4 rows, and puts them together the other way round after a `silu` of the second.
    #[test_case("split_with_sizes(self=%0, split_sizes=[2, 4], dim=0) -> [%2:float32[2,3]&0, %3:float32[4,3]&0]", "cat(tensors=[%4, %2], dim=0)" => "matches"; "in one operation")]
    #[test_case("slice(self=%0, dim=0, start=2, end=6, step=1) -> %3:float32[4,3]&0 @ f.py:1\naten::slice(self=%0, dim=0, start=0, end=2, step=1) -> %2:float32[2,3]&0", "cat(tensors=[%4, %2], dim=-2)" => "matches"; "one after the other")]
    #[test_case("split_with_sizes(self=%0, split_sizes=[2, 4], dim=0) -> [%2:float32[2,3]&0, %3:float32[4,3]&0]", "cat(tensors=[%2, %4], dim=0)" => "different"; "joined in the order of x")]
    #[test_case("split_with_sizes(self=%0, split_sizes=[2, 4], dim=0) -> [%2:float32[2,3]&0, %3:float32[4,3]&0] @ f.py:1\naten::cat(tensors=[%2, %3], dim=0) -> %6:float32[6,3]&6 @ f.py:1\naten::slice(self=%6, dim=0, start=0, end=2, step=1) -> %7:float32[2,3]&6", "cat(tensors=[%4, %7], dim=0)" => "looks equal"; "joined again to x")]
    #[test_case("split_with_sizes(self=%0, split_sizes=[4, 2], dim=0) -> [%3:float32[4,3]&0, %2:float32[2,3]&0]", "cat(tensors=[%4, %2], dim=0)" => "different"; "other rows")]
    #[test_case("slice(self=%0, dim=0, start=1, end=6, step=1) -> %5:float32[5,3]&0 @ f.py:1\naten::slice(self=%5, dim=0, start=1, end=5, step=1) -> %3:float32[4,3]&0 @ f.py:1\naten::slice(self=%0, dim=0, start=0, end=2, step=1) -> %2:float32[2,3]&0", "cat(tensors=[%4, %2], dim=0)" => "looks equal"; "rows that are taken in two steps")]
    fn rows_that_are_cut_and_joined(cut: &str, join: &str) -> &'static str {
        let system = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {t:6, h:3} f32\n  chip:e1: cut x[t, h] t→a:2 from=0 → u : {a:2, h:3} f32  after(chip:ld1)
  chip:e2: cut x[t, h] t→b:4 from=2 → v : {b:4, h:3} f32  after(chip:ld1)\n  chip:e3: silu v[b, h] → s : {b:4, h:3} f32  after(chip:e2)\n  chip:e4: join s[b, h], u[a, h] b,a→r → y : {r:6, h:3} f32  after(chip:e1, chip:e3)\n  return y\n";
        let log = format!("moonlet log 1\ntorch 2.16.0\nrank 0 of 1\ninput x %0:float32[6,3]&0 at [0,0]\naten::{cut} @ f.py:1\naten::silu(self=%3) -> %4:float32[4,3]&4 @ f.py:2\naten::{join} -> %9:float32[6,3]&9 @ f.py:3\nresult %9 @ f.py:4\nfinished\n");
        ["matches", "different", "looks equal", "unclear"].into_iter().find(|w| said(system, &[("r".into(), log.clone())]).starts_with(w)).expect("an answer")
    }

    /// Two ranks have half of the tokens each, and gather a part of the 12 features.
    #[test_case("cut x[t/chip, h] h→a:3 from=9 → u : {t:4/chip, a:3} f32", 3, "slice(self=%0, dim=1, start=9, end=12, step=1)" => "matches"; "an equal part")]
    #[test_case("cut x[t/chip, h] h→a:3 from=9 → u : {t:4/chip, a:3} f32", 3, "slice(self=%0, dim=1, start=6, end=9, step=1)" => "different"; "another equal part")]
    #[test_case("cut x[t/chip, h] h→a:5 from=7 → u : {t:4/chip, a:5} f32", 5, "slice(self=%0, dim=1, start=7, end=12, step=1)" => "matches"; "a part of any size")]
    #[test_case("cut x[t/chip, h] h→a:6 from=5 → w : {t:4/chip, a:6} f32  after(chip:ld1)\n  chip:e2: cut w[t/chip, a] a→b:3 from=1 → u : {t:4/chip, b:3} f32", 3, "slice(self=%0, dim=1, start=6, end=9, step=1)" => "looks equal"; "a part of a part")]
    #[test_case("cut x[t/chip, h] h→a:6 from=5 → w : {t:4/chip, a:6} f32  after(chip:ld1)\n  chip:e2: cut w[t/chip, a] a→b:3 from=1 → u : {t:4/chip, b:3} f32", 3, "slice(self=%0, dim=1, start=3, end=6, step=1)" => "different"; "another part than a part of a part")]
    #[test_case("join x[t/chip, h], x[t/chip, h] h,h→a → w : {t:4/chip, a:24} f32  after(chip:ld1)\n  chip:e2: cut w[t/chip, a] a→b:12 from=12 → u : {t:4/chip, b:12} f32", 12, "slice(self=%0, dim=1, start=0, end=12, step=1)" => "matches"; "what was joined")]
    fn a_part_that_is_gathered(cut: &str, n: usize, slice: &str) -> &'static str {
        let (last, axis) = if cut.contains("e2") { ("e2", "b") } else { ("e1", "a") };
        let after = if last == "e2" { "e1" } else { "ld1" };
        let system = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{t:4/chip, h:12}} f32
  chip:e1: {cut}  after(chip:{after})\n  nvswitch:ag1: all_gather u group=chip axis=t order=[0 1] → y : {{t:4, {axis}:{n}}} f32 ^  after(chip:{last})\n  return y\n");
        let log = |r: usize| format!("moonlet log 1\ntorch 2.16.0\nrank {r} of 2\ninput x %0:float32[2,12]&0 at [{},0]\naten::{slice} -> %1:float32[2,{n}]&0 @ f.py:1
begin 1 c10d::_allgather_base_(output_tensor=%2:float32[4,{n}]&2, input_tensor=%1, asyncOp=false, timeout=-1) group 0 [0,1] @ f.py:2\nwaited 1\nresult %2 @ f.py:3\nfinished\n", 2 * r);
        let said = said(&system, &[("r0".into(), log(0)), ("r1".into(), log(1))]);
        ["matches", "different", "looks equal", "unclear"].into_iter().find(|w| said.starts_with(w)).expect("an answer")
    }
}
