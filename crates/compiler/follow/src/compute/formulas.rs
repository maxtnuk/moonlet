//! Operations of PyTorch that are a formula of several others, which a system has as several lines.
//!
//! An operation of a run is taken apart, and what follows is done as if the run had done these steps itself:
//!
//! ```text
//! aten::sigmoid(self=%5) -> %6        1 / (exp(-x) + 1)
//!
//! aten::neg(self=%5) -> %7
//! aten::exp(self=%7) -> %8
//! aten::add(self=%8, other=1, alpha=1) -> %9
//! aten::reciprocal(self=%9) -> %10    which is %6
//! ```
//!
//! So a new operation is one row of the table, and the system can have its numbers in another place. There are other formulas for the same, and
//! nothing is sure if a line is not there. Whether the cells are equal can still be computed, by the same steps.

use std::collections::HashMap;
use std::rc::Rc;
use crate::cells::Cells;
use crate::cells::number::elem;
use crate::compute::{Computer, Known, Lost, Made, Proof, Step};
use crate::log::{Arg, Call, Tensor};
use crate::piece::Piece;
use crate::system::Program;

struct Formula {
    op: &'static str,
    /// `x` is the first operand, and another name an argument of the call. One with a `?` that is not given is left out with its `*` or `+`.
    /// `sum`, `mean`, `amax` and `softmax` go over the dimension of the call, which has `n` cells. A step can get a name first: `a = x * x; a + a`.
    is: &'static str,
    when: fn(&Call) -> bool,
    /// In a smaller type PyTorch rounds once, and a system after each step.
    elems: &'static [&'static str],
    /// How the formula of the plan can still differ, which the answer `matches` does not say.
    note: Option<&'static str>,
}

const LARGE: &[&str] = &["f32", "f64"];

const ANY: fn(&Call) -> bool = |_| true;

const FORMULAS: &[Formula] = &[
    Formula { op: "abs", is: "max(x, -x)", when: ANY, elems: &["f32", "f64", "bf16", "f16"], note: None },
    Formula { op: "rsqrt", is: "1 / sqrt(x)", when: ANY, elems: LARGE, note: None },
    Formula { op: "pow", is: "x * x * x", when: |c| *c.arg("exponent") == Arg::Number(3.0), elems: LARGE, note: None },
    Formula { op: "sigmoid", is: "1 / (exp(-x) + 1)", when: ANY, elems: LARGE, note: None },
    Formula { op: "tanh", is: "sigmoid(x * 2) * 2 - 1", when: ANY, elems: LARGE, note: None },
    // PyTorch gives x itself above the threshold. That is off by 2e-9 at most, and only f64 has that digit next to 20
    Formula { op: "softplus", is: "max(x, 0) + log(exp(min(x, -x)) + 1)", when: |c| [c.arg("beta"), c.arg("threshold")] == [&Arg::Number(1.0), &Arg::Number(20.0)], elems: &["f32"], note: None },
    Formula { op: "gelu", is: "x * (erf(x * 0.7071067811865476) + 1) * 0.5", when: |c| *c.arg("approximate") == Arg::Text("none".into()), elems: LARGE, note: None },
    Formula { op: "gelu", is: "x * sigmoid((x + x * x * x * 0.044715) * 1.5957691216057308)", when: |c| *c.arg("approximate") == Arg::Text("tanh".into()), elems: LARGE, note: None },
    // with a slope above 1 it is the smaller one of the two
    Formula { op: "leaky_relu", is: "max(x, x * negative_slope)", when: |c| c.arg("negative_slope").number().is_some_and(|n| n <= 1.0), elems: &["f32", "f64", "bf16", "f16"], note: None },
    // as a mean it can be a part of an rmsnorm
    Formula { op: "var", is: "c = x - mean(x); mean(c * c)", when: |c| *c.arg("correction") == Arg::Number(0.0), elems: LARGE, note: None },
    Formula { op: "var", is: "c = x - mean(x); sum(c * c) / (n - correction)", when: ANY, elems: LARGE, note: None },
    Formula { op: "std", is: "sqrt(var(x))", when: ANY, elems: LARGE, note: None },
    Formula { op: "_log_softmax", is: "log(softmax(x))", when: ANY, elems: LARGE, note: Some("`log_softmax` is the logarithm of a `softmax` in the plan. That is minus infinity for a cell that is far less than the largest one, by about 100 in `f32`, and `log_softmax` gives the number") },
    Formula { op: "logsumexp", is: "top = amax(x); log(sum(exp(x - top))) + top", when: ANY, elems: LARGE, note: Some("`logsumexp` is written with the largest cell in the plan. If that one is infinite, the plan gives no number, and `logsumexp` gives infinity") },
    Formula { op: "linalg_vector_norm", is: "sqrt(sum(x * x))", when: |c| *c.arg("ord") == Arg::Number(2.0), elems: LARGE, note: None },
    Formula { op: "native_layer_norm", is: "c = x - mean(x); c / sqrt(mean(c * c) + eps) * weight? + bias?", when: ANY, elems: LARGE, note: None },
    // `rms_norm` on a GPU. Without an eps it takes that of the type
    Formula { op: "_fused_rms_norm", is: "x / sqrt(mean(x * x) + eps) * weight?", when: |c| *c.arg("eps") != Arg::None, elems: LARGE, note: None },
    Formula { op: "_fused_rms_norm", is: "x / sqrt(mean(x * x) + 0.00000011920928955078125) * weight?", when: ANY, elems: &["f32"], note: None },
    Formula { op: "_fused_rms_norm", is: "x / sqrt(mean(x * x) + 0.0000000000000002220446049250313) * weight?", when: ANY, elems: &["f64"], note: None },
];

/// The calls that a formula stands for. The last one makes the result.
struct Steps {
    calls: Vec<(Call, Tensor)>,
    note: Option<&'static str>,
}

impl Steps {
    /// `None` if there is no formula for this call.
    fn of(call: &Call, out: &Tensor) -> Option<Steps> {
        let op = call.op.strip_prefix("aten::")?.trim_end_matches('_');
        let Arg::Tensor { tensor: x, .. } = &call.args.first()?.1 else { return None };
        let row = FORMULAS.iter().find(|f| f.op == op && (f.when)(call) && f.elems.contains(&elem(&out.dtype)))?;
        if x.dtype != out.dtype {
            return None;
        }
        // new tensors get numbers that no operand has
        let next = call.args.iter().flat_map(|a| a.1.tensors()).map(|t| t.0.id + 1).max()?;
        let mut w = Writer { call, x, rest: row.is, names: HashMap::new(), next, calls: vec![] };
        let made = w.program()?.tensor()?.clone();
        if made.shape != out.shape {
            if made.shape.iter().product::<usize>() != out.shape.iter().product::<usize>() {
                return None;
            }
            let size = out.shape.iter().map(|n| Arg::Number(*n as f64)).collect();
            w.step("view", vec![("self", made.into()), ("size", Arg::List(size))], out.shape.clone());
        }
        Some(Steps { calls: w.calls, note: row.note })
    }
}

impl From<Rc<Tensor>> for Arg {
    fn from(tensor: Rc<Tensor>) -> Arg {
        Arg::Tensor { tensor, written: false }
    }
}

/// `None` is always that this cannot be done, such as a sum over two dimensions, and then nothing is known of the call. An operand that is not
/// given is `Arg::None`.
struct Writer<'a> {
    call: &'a Call,
    x: &'a Rc<Tensor>,
    rest: &'static str,
    names: HashMap<&'static str, Arg>,
    next: usize,
    calls: Vec<(Call, Tensor)>,
}

impl Writer<'_> {
    /// `a = x * x; a + a`
    fn program(&mut self) -> Option<Arg> {
        while let Some((name, rest)) = self.rest.split_once(" = ") {
            self.rest = rest;
            let made = self.sum()?;
            self.names.insert(name.trim(), made);
            self.eat(";").then_some(())?;
        }
        self.sum().filter(|_| self.rest.is_empty())
    }

    fn eat(&mut self, what: &str) -> bool {
        let found = self.rest.trim_start().strip_prefix(what);
        self.rest = found.unwrap_or(self.rest);
        found.is_some()
    }

    fn sum(&mut self) -> Option<Arg> {
        let mut a = self.product()?;
        loop {
            let op = if self.eat("+") { "add" } else if self.eat("-") { "sub" } else { return Some(a) };
            let b = self.product()?;
            a = self.both(op, a, b)?;
        }
    }

    fn product(&mut self) -> Option<Arg> {
        let mut a = self.one()?;
        loop {
            let op = if self.eat("*") { "mul" } else if self.eat("/") { "div" } else { return Some(a) };
            let b = self.one()?;
            a = self.both(op, a, b)?;
        }
    }

    /// A number, a name, a function of others, or something in brackets.
    fn one(&mut self) -> Option<Arg> {
        if self.eat("-") {
            let a = self.one()?;
            return self.each("neg", a);
        }
        if self.eat("(") {
            let a = self.sum()?;
            return self.eat(")").then_some(a);
        }
        let text = self.rest.trim_start();
        let (word, rest) = text.split_at(text.find(|c: char| !c.is_alphanumeric() && !matches!(c, '.' | '_')).unwrap_or(text.len()));
        self.rest = rest;
        if let Ok(n) = word.parse() {
            return Some(Arg::Number(n));
        }
        if !self.eat("(") {
            let given = match word {
                "x" => self.x.clone().into(),
                "n" => Arg::Number(self.x.shape[self.dim(self.x)?] as f64),
                _ => self.names.get(word).unwrap_or(self.call.arg(word)).clone(),
            };
            let optional = self.eat("?");
            return (optional || given != Arg::None).then_some(given);
        }
        let a = self.sum()?;
        let b = if self.eat(",") { Some(self.sum()?) } else { None };
        self.eat(")").then_some(())?;
        match (word, b) {
            ("max", Some(b @ Arg::Number(_))) => self.like(vec![("self", a), ("min", b)], "clamp_min"),
            ("max", Some(b)) => self.both("maximum", a, b),
            ("min", Some(b @ Arg::Tensor { .. })) => self.both("minimum", a, b),
            ("sum" | "mean" | "amax" | "softmax" | "var", None) => self.along(word, a),
            (_, None) => self.each(word, a),
            _ => None,
        }
    }

    fn each(&mut self, op: &'static str, a: Arg) -> Option<Arg> {
        self.like(vec![("self", a)], op)
    }

    /// A step whose result has the shape of its first operand.
    fn like(&mut self, args: Vec<(&str, Arg)>, op: &str) -> Option<Arg> {
        let shape = args[0].1.tensor()?.shape.clone();
        Some(self.step(op, args, shape))
    }

    fn both(&mut self, op: &'static str, a: Arg, b: Arg) -> Option<Arg> {
        let alpha = || ("alpha", Arg::Number(1.0));
        match (op, &a, &b) {
            ("mul" | "add", _, Arg::None) => Some(a),
            (_, Arg::Tensor { tensor: x, .. }, Arg::Tensor { tensor: y, .. }) => {
                let n = x.shape.len().max(y.shape.len());
                let size = |t: &Tensor, k: usize| (k + t.shape.len()).checked_sub(n).map_or(1, |k| t.shape[k]);
                let shape = (0..n).map(|k| size(x, k).max(size(y, k))).collect();
                Some(self.step(op, vec![("self", a), ("other", b), alpha()], shape))
            }
            (_, Arg::Tensor { .. }, Arg::Number(_)) => self.like(vec![("self", a), ("other", b), alpha()], op),
            ("div", Arg::Number(1.0), Arg::Tensor { .. }) => self.each("reciprocal", b),
            // the variance of a single cell would be divided by `n - correction`, which is 0
            ("sub", Arg::Number(x), Arg::Number(y)) if x > y => Some(Arg::Number(x - y)),
            _ => None,
        }
    }

    /// The dimension of the call, if it is only one.
    fn dim(&self, t: &Tensor) -> Option<usize> {
        let n = t.shape.len();
        let dim = match (self.call.arg("dim"), self.call.arg("normalized_shape")) {
            (Arg::List(all), _) if let [d] = &all[..] => d.whole()?,
            (Arg::None, Arg::List(all)) if all.len() == 1 => -1,
            // all cells of the only dimension
            (Arg::None, Arg::None) if n == 1 => 0,
            (d, _) => d.whole()?,
        };
        Some(dim.rem_euclid(n.max(1) as i64) as usize).filter(|d| *d < n)
    }

    /// Over the dimension of the call, which stays with one cell but for `softmax`.
    fn along(&mut self, op: &str, a: Arg) -> Option<Arg> {
        let mut shape = a.tensor()?.shape.clone();
        let dim = self.dim(a.tensor()?)?;
        let d = Arg::Number(dim as f64);
        if op == "softmax" {
            return Some(self.step(op, vec![("self", a), ("dim", d)], shape));
        }
        shape[dim] = 1;
        let mut args = vec![("self", a), ("dim", Arg::List(vec![d])), ("keepdim", Arg::Bool(true))];
        if op == "var" {
            args.push(("correction", self.call.arg("correction").clone()));
        }
        Some(self.step(op, args, shape))
    }

    fn step(&mut self, op: &str, args: Vec<(&str, Arg)>, shape: Vec<usize>) -> Arg {
        let out = Tensor { id: self.next, memory: self.next, dtype: self.x.dtype.clone(), shape };
        self.next += 1;
        let args = args.into_iter().map(|(n, a)| (n.to_string(), a)).collect();
        self.calls.push((Call { op: format!("aten::{op}"), args, place: self.call.place.clone() }, out.clone()));
        Rc::new(out).into()
    }
}

impl Call {
    pub(crate) fn note(&self, out: &Tensor) -> Option<&'static str> {
        Steps::of(self, out)?.note
    }
}

impl Computer<'_> {
    /// `None` if there is no formula.
    fn last_step(&self, out: &Tensor) -> Option<Made> {
        let steps = Steps::of(self.call, out)?;
        let mut own: HashMap<usize, Made> = HashMap::new();
        for (call, t) in &steps.calls {
            let get = |t: &Tensor| match own.get(&t.id) {
                Some(Made::Value(k)) => k.clone(),
                Some(Made::Step(s)) => Err(s.lost(self.program, crate::system::chains::Reader::Other, &call.place)),
                None => self.known(t),
            };
            let step = |t: &Tensor| match own.get(&t.id) {
                Some(Made::Step(s)) => Some(s.clone()),
                Some(Made::Value(_)) => None,
                None => (self.step)(t),
            };
            let made = Computer { program: self.program, call, rank: self.rank, get: &get, step: &step, weighs: false }.results(&[t]).pop()?;
            own.insert(t.id, made);
        }
        own.remove(&steps.calls.last()?.1.id)
    }

    /// The same if it is on the way to a value: `tanh(x) + 1` is `sigmoid(x * 2) * 2`, and the system does not have to have the tanh.
    pub(super) fn formula_step(&self, out: &Tensor) -> Option<Step> {
        match self.last_step(out)? {
            // these say pieces of the system, and no tensor that is only in the formula
            Made::Step(s @ (Step::Numbers(_) | Step::Norm(_))) => Some(s),
            _ => None,
        }
    }

    /// `None` if there is no formula.
    pub(super) fn formula(&self, out: &Tensor) -> Option<Known> {
        if let Made::Value(Ok(found)) = self.last_step(out)? {
            return Some(Ok(found));
        }
        // it says more why the operand is not known
        let x = self.call.args.first()?.1.tensor()?;
        Some(Err(match (self.known(x), (self.step)(x)) {
            (Ok(all), _) => self.lost(false, format!("`{}` of {}, of which the plan does not have the formula that is known here", self.op(), self.program.name(&all[0]))),
            (Err(e), None) if !e.told => Lost { proof: Proof::Open, ..e },
            _ => self.unknown(""),
        }))
    }

    /// The cells of the result, computed by the formula. `one` does a single step, and gets the cells of the steps before it.
    pub(crate) fn formula_cells(&self, out: &Tensor, one: impl Fn(&Call, &Rc<Tensor>, &HashMap<usize, Cells>) -> Option<Cells>) -> Option<Cells> {
        let mut own = HashMap::new();
        let mut last = None;
        for (call, t) in Steps::of(self.call, out)?.calls {
            let made = one(&call, &Rc::new(t.clone()), &own)?;
            own.insert(t.id, made.clone());
            last = Some(made);
        }
        last
    }

    /// `1 / x`. A system can also divide ones in the shape of x: `exp(x · 0) / x`.
    pub(super) fn inverse(&self, out: &Tensor) -> Known {
        let x = self.read("self")?;
        self.whole_sums("reciprocal", &x)?;
        let all = self.program.whole.all();
        let mut found = vec![];
        for p in &x {
            let same_axes = |id: usize| {
                let sorted = |id| {
                    let mut axes = self.program.axes(id);
                    axes.sort_unstable();
                    axes
                };
                sorted(id) == sorted(p.of)
            };
            let divides = all.iter().enumerate().filter(|(id, e)| {
                let ones = || e.op == "div" && e.reads[1] == p.of && self.program.is_one(e.reads[0]) && same_axes(*id);
                e.elem == elem(&out.dtype) && (e.op == "reciprocal" && e.reads[0] == p.of || ones())
            });
            found.extend(divides.map(|(of, _)| Piece { of, ..p.clone() }));
        }
        if found.is_empty() { Err(self.lost(false, format!("1 / {}, which the plan does not compute", self.program.name(&x[0])))) } else { Ok(found) }
    }

    /// `x` with a new dimension of one cell, as the system makes it for a `join`: ones along an axis of one cell, times x.
    pub(super) fn with_one_cell(&self, x: &[Piece], dim: usize) -> Vec<Piece> {
        let mut found = vec![];
        for p in x.iter().filter(|p| p.sums.is_empty()) {
            let alone = |id: usize| matches!(self.program.axes(id)[..], [(_, 1)]) && self.program.is_one(id);
            let all = self.program.whole.all().iter().enumerate().filter(|(_, e)| e.op == "mul" && (e.reads[1] == p.of && alone(e.reads[0]) || e.reads[0] == p.of && alone(e.reads[1])));
            for (of, _) in all {
                let mut dims = p.dims.clone();
                dims.insert(dim, vec![]);
                found.push(Piece { of, dims, ..p.clone() });
            }
        }
        found
    }
}

impl Program {
    /// Whether every cell of a value is 1, whatever the inputs are: `exp(x · 0)`, `x · 0 + 1`, and a table of ones.
    fn is_one(&self, id: usize) -> bool {
        let numbers = |id| {
            let (_, l) = self.chains.from(id);
            (l.by, l.plus)
        };
        let e = &self.whole.all()[id];
        numbers(id) == (0.0, 1.0) || e.op == "exp" && numbers(e.reads[0]) == (0.0, 0.0) || self.tables.is_one(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{follow, Answer};
    use crate::log::{Event, Log};
    use test_case::test_case;

    const SIGMOID: &str = "scale x[t] by=0 → a; exp a[t] → b; scale x[t] by=-1 → c; exp c[t] → d; offset d[t] by=1 → e; div b[t], e[t] → y";
    const SOFTPLUS: &str = "clamp_min x[t] by=0 → a; scale x[t] by=-1 → b; minimum x[t], b[t] → c; exp c[t] → d; offset d[t] by=1 → e; log e[t] → f; add a[t], f[t] → y";
    const OF_HALF: &str = "scale x[t] by=0.5 → h; scale h[t] by=0 → a; exp a[t] → b; scale h[t] by=-1 → c; exp c[t] → d; offset d[t] by=1 → e; div b[t], e[t] → y";

    const TANH: &str = "scale x[t] by=2 → h; scale h[t] by=0 → a; exp a[t] → b; scale h[t] by=-1 → c; exp c[t] → d; offset d[t] by=1 → e; div b[t], e[t] → f; scale f[t] by=2 → g; offset g[t] by=-1 → y";
    const GELU: &str = "mul x[t], x[t] → a; mul a[t], x[t] → b; scale b[t] by=0.044715 → c; add x[t], c[t] → d; scale d[t] by=1.5957691216057308 → e; scale e[t] by=0 → f; exp f[t] → g; scale e[t] by=-1 → h; exp h[t] → i; offset i[t] by=1 → j; div g[t], j[t] → k; mul x[t], k[t] → y";
    const LEAKY: &str = "scale x[t] by=0.1 → a; maximum x[t], a[t] → y";

    /// `0.5 * x * (tanh((x + x ** 3 * inner) * √(2/π)) + plus)`
    fn by_hand(inner: &str, plus: &str) -> String {
        format!("pow(self=%0, exponent=3) -> %1; mul(self=%1, other={inner}) -> %2; add(self=%0, other=%2, alpha=1) -> %3; mul(self=%3, other=0.7978845608028654) -> %4; tanh(self=%4) -> %5; add(self=%5, other={plus}, alpha=1) -> %6; mul(self=%0, other=0.5) -> %7; mul(self=%7, other=%6) -> %9")
    }

    const EXACT: &str = "scale x[t] by=0.7071067811865476 → a; erf a[t] → b; offset b[t] by=1 → c; mul x[t], c[t] → d; scale d[t] by=0.5 → y";
    const ROOT: &str = "scale x[t] by=0 → a; exp a[t] → b; sqrt x[t] → c; div b[t], c[t] → y";

    /// One device: the lines of the system, and those of the run between the input %0 and the result %9.
    #[test_case(SIGMOID, "f32", "sigmoid(self=%0) -> %9" => "matches"; "sigmoid")]
    #[test_case(SIGMOID, "f32", "neg(self=%0) -> %1; sigmoid(self=%1) -> %9" => "different"; "sigmoid of the negative")]
    #[test_case(SIGMOID, "f32", "neg(self=%0) -> %1; sigmoid(self=%1) -> %2; rsub(self=%2, other=1, alpha=1) -> %9" => "unclear"; "one minus that is the same function, and loses digits")]
    #[test_case(SIGMOID, "f32", "softplus(self=%0, beta=1, threshold=20) -> %9" => "different"; "softplus for sigmoid")]
    #[test_case(OF_HALF, "f32", "mul(self=%0, other=0.5) -> %1; sigmoid(self=%1) -> %9" => "matches"; "sigmoid of a half")]
    #[test_case(OF_HALF, "f32", "sigmoid(self=%0) -> %9" => "different"; "sigmoid without the factor")]
    #[test_case(SIGMOID, "f32", "mul(self=%0, other=0.5) -> %1; sigmoid(self=%1) -> %9" => "different"; "sigmoid with a factor too many")]
    #[test_case(SOFTPLUS, "f32", "softplus(self=%0, beta=1, threshold=20) -> %9" => "matches"; "softplus")]
    #[test_case(SOFTPLUS, "f64", "softplus(self=%0, beta=1, threshold=20) -> %9" => "looks equal"; "softplus in f64, which has digits that PyTorch leaves out")]
    #[test_case(SOFTPLUS, "f32", "softplus(self=%0, beta=2, threshold=20) -> %9" => "unclear"; "softplus with another beta")]
    #[test_case(SOFTPLUS, "f32", "neg(self=%0) -> %1; softplus(self=%1, beta=1, threshold=20) -> %9" => "different"; "softplus of the negative")]
    #[test_case(SOFTPLUS, "f32", "sigmoid(self=%0) -> %9" => "different"; "sigmoid for softplus")]
    #[test_case(TANH, "f32", "tanh(self=%0) -> %9" => "matches"; "tanh")]
    #[test_case(TANH, "bf16", "tanh(self=%0) -> %9" => "unclear"; "tanh in a type in which each step rounds")]
    #[test_case(TANH, "f32", "sigmoid(self=%0) -> %9" => "different"; "sigmoid for tanh")]
    #[test_case(GELU, "f32", "gelu(self=%0, approximate='tanh') -> %9" => "matches"; "gelu with tanh")]
    #[test_case(GELU, "f32", "gelu(self=%0, approximate='none') -> %9" => "different"; "the exact gelu for that with tanh")]
    #[test_case(GELU, "f32", "silu(self=%0) -> %9" => "different"; "silu for gelu")]
    #[test_case(GELU, "f32", &by_hand("0.044715", "1") => "matches"; "gelu by hand, with the numbers of tanh in another place")]
    #[test_case(GELU, "f32", &by_hand("0.04", "1") => "different"; "gelu by hand with another number")]
    #[test_case(GELU, "f32", &by_hand("0.044715", "2") => "different"; "gelu by hand with another number next to the tanh")]
    #[test_case("erf x[t] → y", "f32", "erf(self=%0) -> %9" => "matches"; "the error function")]
    #[test_case("erf x[t] → y", "f32", "tanh(self=%0) -> %9" => "different"; "tanh for the error function")]
    #[test_case("erf x[t] → y", "f32", "neg(self=%0) -> %1; erf(self=%1) -> %2; neg(self=%2) -> %9" => "looks equal"; "minus erf of the negative")]
    #[test_case("erf x[t] → y", "f32", "neg(self=%0) -> %1; erf(self=%1) -> %9" => "different"; "erf of the negative")]
    #[test_case(EXACT, "f32", "silu(self=%0) -> %9" => "different"; "silu for the exact gelu")]
    #[test_case(EXACT, "f32", "erf(self=%0) -> %1; add(self=%1, other=1, alpha=1) -> %2; mul(self=%0, other=%2) -> %3; mul(self=%3, other=0.5) -> %9" => "different"; "without the root of a half")]
    #[test_case(EXACT, "f32", "gelu(self=%0, approximate='none') -> %9" => "matches"; "the exact gelu")]
    #[test_case(EXACT, "f32", "gelu(self=%0, approximate='tanh') -> %9" => "different"; "gelu with tanh for the exact one")]
    #[test_case(LEAKY, "f32", "leaky_relu(self=%0, negative_slope=0.1) -> %9" => "matches"; "leaky_relu")]
    #[test_case(LEAKY, "bf16", "leaky_relu(self=%0, negative_slope=0.1) -> %9" => "matches"; "leaky_relu in a small type")]
    #[test_case(LEAKY, "f32", "leaky_relu(self=%0, negative_slope=0.2) -> %9" => "different"; "another slope")]
    #[test_case("scale x[t] by=2 → a; maximum x[t], a[t] → y", "f32", "leaky_relu(self=%0, negative_slope=2) -> %9" => "unclear"; "a slope above one, where the smaller one is right")]
    #[test_case(ROOT, "f32", "rsqrt(self=%0) -> %9" => "matches"; "one over the root")]
    #[test_case(ROOT, "f32", "sqrt(self=%0) -> %1; reciprocal(self=%1) -> %9" => "matches"; "one over the root in two steps")]
    #[test_case(ROOT, "f32", "sqrt(self=%0) -> %9" => "different"; "the root itself")]
    #[test_case(ROOT, "f32", "reciprocal(self=%0) -> %9" => "different"; "without the root")]
    #[test_case("reciprocal x[t] → y", "f32", "reciprocal(self=%0) -> %9" => "matches"; "one over x")]
    #[test_case("reciprocal x[t] → a; scale a[t] by=2 → y", "f32", "reciprocal(self=%0) -> %1; mul(self=%1, other=2) -> %9" => "matches"; "two over x")]
    #[test_case("reciprocal x[t] → a; scale a[t] by=2 → y", "f32", "reciprocal(self=%0) -> %1; mul(self=%1, other=3) -> %9" => "different"; "three over x")]
    #[test_case("reciprocal x[t] → y", "f32", "neg(self=%0) -> %9" => "different"; "minus x for one over x")]
    #[test_case("sqrt x[t] → a; reciprocal a[t] → y", "f32", "rsqrt(self=%0) -> %9" => "matches"; "one over the root in one step, and two lines")]
    #[test_case("sqrt x[t] → a; reciprocal a[t] → y", "f32", "reciprocal(self=%0) -> %9" => "different"; "without the root, and two lines")]
    #[test_case("scale x[t] by=-1 → a; exp a[t] → b; offset b[t] by=1 → c; reciprocal c[t] → y", "f32", "sigmoid(self=%0) -> %9" => "matches"; "sigmoid with one over")]
    #[test_case("scale x[t] by=0 → a; offset a[t] by=1 → b; div b[t], x[t] → y", "f32", "reciprocal(self=%0) -> %9" => "matches"; "ones that are no exponential")]
    #[test_case("scale x[t] by=0 → a; offset a[t] by=2 → b; div b[t], x[t] → y", "f32", "reciprocal(self=%0) -> %9" => "different"; "a number over x that is not one")]
    #[test_case("scale x[t] by=0.5 → a; exp a[t] → b; div b[t], x[t] → y", "f32", "reciprocal(self=%0) -> %9" => "different"; "an exponential that is not one")]
    #[test_case("scale x[t] by=-1 → a; maximum x[t], a[t] → y", "f32", "abs(self=%0) -> %9" => "matches"; "abs")]
    #[test_case("scale x[t] by=-1 → a; minimum x[t], a[t] → y", "f32", "abs(self=%0) -> %9" => "different"; "abs for its negative")]
    #[test_case("mul x[t], x[t] → a; mul a[t], x[t] → y", "f32", "pow(self=%0, exponent=3) -> %9" => "matches"; "the third power")]
    #[test_case("mul x[t], x[t] → a; mul a[t], x[t] → y", "f32", "pow(self=%0, exponent=4) -> %9" => "different"; "the fourth power")]
    #[test_case("softmax x[t] over=t → a; log a[t] → y", "f32", "_log_softmax(self=%0, dim=-1, half_to_float=false) -> %9" => "matches"; "log_softmax")]
    #[test_case("softmax x[t] over=t → a; log a[t] → y", "f32", "_softmax(self=%0, dim=-1, half_to_float=false) -> %9" => "different"; "without the logarithm")]
    fn one_operation(lines: &str, elem: &str, run: &str) -> &'static str {
        let mut text = format!(r#"topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{t:6}} {elem} ^
"#);
        for (k, l) in lines.split("; ").enumerate() {
            text += &format!("  chip:e{}: {l} : {{t:6}} {elem} ^  after({})\n", k + 1, if k == 0 { "chip:ld1".into() } else { format!("chip:e{k}") });
        }
        let system = moonlet::System::parse("f", &(text + "  return y\n")).unwrap();
        let float = match elem {
            "f64" => "float64",
            "bf16" => "bfloat16",
            _ => "float32",
        };
        let steps: String = run.split("; ").map(|l| {
            let id = l.rsplit('%').next().unwrap();
            format!("aten::{l}:{float}[6]&{id} @ f.py:1\n")
        }).collect();
        let log = format!(r#"moonlet recording 1
torch 2.16.0
rank 0 of 1
input x %0:{float}[6]&0 at [0]
{steps}result %9 @ f.py:2
finished
"#);
        match follow(&system, &[("rank0.rec".into(), log)], &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches",
            Answer::Different(_) => "different",
            Answer::LooksEqual(_) => "looks equal",
            Answer::Unclear(_) => "unclear",
        }
    }

    /// One device. The inputs are `name {axes}`, numbered from %0, and every tensor of the run has its type and shape in the text.
    fn several(inputs: &[&str], lines: &str, run: &str) -> &'static str {
        several_in("f32", inputs, lines, run)
    }

    fn several_in(elem: &str, inputs: &[&str], lines: &str, run: &str) -> &'static str {
        let mut text = r#"topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
"#.to_string();
        let mut log = "moonlet recording 1\ntorch 2.16.0\nrank 0 of 1\n".to_string();
        for (k, input) in inputs.iter().enumerate() {
            let (name, axes) = input.split_once(' ').unwrap();
            let each: Vec<(&str, &str)> = axes.trim_matches(['{', '}']).split(", ").map(|a| a.split_once(':').unwrap()).collect();
            let list = |f: fn(&(&str, &str)) -> String| each.iter().map(f).collect::<Vec<_>>().join(",");
            text += &format!("  chip:ld{k}: load {name} ← ext → {name} : {axes} f32 ^\n");
            log += &format!("input {name} %{k}:float32[{}]&{k} axes {}\n", list(|a| a.1.into()), list(|a| a.0.into()));
        }
        let before: Vec<String> = (0..inputs.len()).map(|k| format!("chip:ld{k}")).collect();
        for (k, l) in lines.split("; ").enumerate() {
            let after = if k == 0 { before.join(", ") } else { format!("chip:e{}, {}", k - 1, before.join(", ")) };
            text += &format!("  chip:e{k}: {l}  after({after})\n");
        }
        let steps: String = run.split("; ").map(|l| format!("aten::{l} @ f.py:1\n")).collect();
        let system = moonlet::System::parse("f", &(text + "  return y\n").replace("f32", elem)).unwrap();
        let log = format!("{log}{steps}result %9 @ f.py:2\nfinished\n").replace("float32", &elem.replace('f', "float"));
        word(&follow(&system, &[("rank0.rec".into(), log)], &moonlet::ops::known()).unwrap())
    }

    fn word(a: &Answer) -> &'static str {
        match a {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches",
            Answer::Different(_) => "different",
            Answer::LooksEqual(_) => "looks equal",
            Answer::Unclear(_) => "unclear",
        }
    }

    const CENTERED: &str = "sum x[t, h] over=h → a : {t:3} f32 ^; scale a[t] by=0.25 → b : {t:3} f32 ^; sub x[t, h], b[t] → c : {t:3, h:4} f32 ^; rmsnorm c[t, h] over=h eps=1e-5 → n : {t:3, h:4} f32 ^; mul n[t, h], w[h] → o : {t:3, h:4} f32 ^; add o[t, h], b1[h] → y : {t:3, h:4} f32 ^";

    #[test_case("[4], weight=%1, bias=%2, eps=1e-05" => "matches"; "as in the system")]
    #[test_case("[4], weight=%1, bias=%2, eps=1e-06" => "different"; "another eps")]
    #[test_case("[4], weight=%2, bias=%1, eps=1e-05" => "different"; "weight and bias exchanged")]
    #[test_case("[4], weight=%1, bias=none, eps=1e-05" => "different"; "without the bias")]
    #[test_case("[4], weight=none, bias=%2, eps=1e-05" => "different"; "without the weight")]
    #[test_case("[3, 4], weight=%1, bias=%2, eps=1e-05" => "unclear"; "over two dimensions, which the formula does not have")]
    fn a_layer_norm(args: &str) -> &'static str {
        several(&["x {t:3, h:4}", "w {h:4}", "b1 {h:4}"], CENTERED, &format!("native_layer_norm(input=%0, normalized_shape={args}) -> [%9:float32[3,4]&9, %10:float32[3,1]&10, %11:float32[3,1]&11]"))
    }

    #[test_case("1e-5", "f32", "[4], weight=%1, eps=1e-05" => "matches"; "as in the system")]
    #[test_case("1e-5", "f32", "[4], weight=%1, eps=1e-06" => "different"; "another eps")]
    #[test_case("1e-5", "f32", "[4], weight=none, eps=1e-05" => "different"; "without the weight")]
    #[test_case("1.1920928955078125e-7", "f32", "[4], weight=%1, eps=none" => "matches"; "the eps of f32")]
    #[test_case("2.220446049250313e-16", "f64", "[4], weight=%1, eps=none" => "matches"; "the eps of f64")]
    #[test_case("1e-5", "f32", "[4], weight=%1, eps=none" => "different"; "no eps, and one in the system")]
    #[test_case("1e-5", "f32", "[3, 4], weight=%1, eps=1e-05" => "unclear"; "over two dimensions, which the formula does not have")]
    fn an_rms_norm_on_a_gpu(eps: &str, elem: &str, args: &str) -> &'static str {
        let lines = format!("rmsnorm x[t, h] over=h eps={eps} → n : {{t:3, h:4}} f32 ^; mul n[t, h], w[h] → y : {{t:3, h:4}} f32 ^");
        several_in(elem, &["x {t:3, h:4}", "w {h:4}"], &lines, &format!("_fused_rms_norm(input=%0, normalized_shape={args}) -> [%9:float32[3,4]&9, %10:float32[3,1]&10]"))
    }

    /// The same with `var`, and an rmsnorm in the system.
    #[test_case("0", "%0" => "matches"; "as in the system")]
    #[test_case("1", "%0" => "different"; "divided by one less")]
    #[test_case("0", "%3" => "different"; "the variance of something else")]
    fn a_norm_with_a_variance(correction: &str, of: &str) -> &'static str {
        let lines = CENTERED.split("; mul").next().unwrap().replace("→ n", "→ y");
        several(&["x {t:3, h:4}"], &lines, &format!("mean(self=%0, dim=[-1], keepdim=true, dtype=none) -> %1:float32[3,1]&1; sub(self=%0, other=%1, alpha=1) -> %2:float32[3,4]&2; exp(self=%0) -> %3:float32[3,4]&3; var(self={of}, dim=[-1], correction={correction}, keepdim=true) -> %4:float32[3,1]&4; add(self=%4, other=1e-05, alpha=1) -> %5:float32[3,1]&5; sqrt(self=%5) -> %6:float32[3,1]&6; div(self=%2, other=%6) -> %9:float32[3,4]&9"))
    }

    const VARIANCE: &str = "sum x[t, h] over=h → a : {t:3} f32 ^; scale a[t] by=0.25 → b : {t:3} f32 ^; sub x[t, h], b[t] → c : {t:3, h:4} f32 ^; mul c[t, h], c[t, h] → d : {t:3, h:4} f32 ^; sum d[t, h] over=h → e : {t:3} f32 ^; scale e[t] by=0.3333333333333333 → y : {t:3} f32 ^";

    #[test_case("var", "1" => "matches"; "as in the system")]
    #[test_case("var", "0" => "different"; "divided by the number of cells")]
    #[test_case("std", "1" => "different"; "the root of it")]
    fn a_variance(op: &str, correction: &str) -> &'static str {
        several(&["x {t:3, h:4}"], VARIANCE, &format!("{op}(self=%0, dim=[-1], correction={correction}, keepdim=false) -> %9:float32[3]&9"))
    }

    const LENGTH: &str = "mul x[t, h], x[t, h] → a : {t:3, h:4} f32 ^; sum a[t, h] over=h → b : {t:3} f32 ^; sqrt b[t] → y : {t:3} f32 ^";

    #[test_case("ord=2, dim=[-1]" => "matches"; "as in the system")]
    #[test_case("ord=1, dim=[-1]" => "different"; "the sum of the sizes")]
    #[test_case("ord=2, dim=?SymInt" => "unclear"; "a dimension that the recording does not have")]
    fn a_length(args: &str) -> &'static str {
        several(&["x {t:3, h:4}"], LENGTH, &format!("linalg_vector_norm(self=%0, {args}, keepdim=false, dtype=none) -> %9:float32[3]&9"))
    }

    #[test]
    fn a_length_along_another_dimension() {
        let along = |run: &str| several(&["x {t:4, h:4}"], &LENGTH.replace("t:3", "t:4"), &format!("linalg_vector_norm(self=%0, ord=2, dim=[{run}], keepdim=false, dtype=none) -> %9:float32[4]&9"));
        assert_eq!((along("1"), along("0")), ("matches", "different"));
    }

    const LOG_OF_SUM: &str = "amax x[t, h] over=h → top : {t:4} f32 ^; sub x[t, h], top[t] → a : {t:4, h:4} f32 ^; exp a[t, h] → b : {t:4, h:4} f32 ^; sum b[t, h] over=h → c : {t:4} f32 ^; log c[t] → d : {t:4} f32 ^; add top[t], d[t] → y : {t:4} f32 ^";

    #[test_case("f32", "logsumexp(self=%0, dim=[1], keepdim=false) -> %9:float32[4]&9" => "matches"; "over the last dimension")]
    #[test_case("f64", "logsumexp(self=%0, dim=[-1], keepdim=false) -> %9:float32[4]&9" => "matches"; "in f64")]
    #[test_case("f32", "logsumexp(self=%0, dim=[1], keepdim=true) -> %1:float32[4,1]&1; view(self=%1, size=[4]) -> %9:float32[4]&1" => "matches"; "the dimension stays")]
    #[test_case("f32", "logsumexp(self=%0, dim=[0], keepdim=false) -> %9:float32[4]&9" => "different"; "over the other dimension")]
    #[test_case("f32", "amax(self=%0, dim=[1], keepdim=false) -> %9:float32[4]&9" => "different"; "only the largest cell")]
    #[test_case("f32", "mul(self=%0, other=2) -> %1:float32[4,4]&1; logsumexp(self=%1, dim=[1], keepdim=false) -> %9:float32[4]&9" => "different"; "a factor too many")]
    #[test_case("f32", "logsumexp(self=%0, dim=[1], keepdim=false) -> %1:float32[4]&1; neg(self=%1) -> %9:float32[4]&9" => "different"; "its negative")]
    fn a_log_of_a_sum(elem: &str, run: &str) -> &'static str {
        several_in(elem, &["x {t:4, h:4}"], LOG_OF_SUM, run)
    }

    /// The system adds up t first, and then h. PyTorch does not say in which order it does.
    #[test_case("[0, 1]", "[2]" => "matches"; "the same")]
    #[test_case("[1, 0]", "[2]" => "matches"; "in the other order")]
    #[test_case("[0, 2]", "[2]" => "different"; "another dimension")]
    #[test_case("[0]", "[2,2]" => "unclear"; "only one")]
    fn a_sum_along_two_dimensions(dims: &str, shape: &str) -> &'static str {
        several(&["x {t:2, h:2, k:2}"], "sum x[t, h, k] over=t → a : {h:2, k:2} f32 ^; sum a[h, k] over=h → y : {k:2} f32 ^", &format!("sum(self=%0, dim={dims}, keepdim=false, dtype=none) -> %9:float32{shape}&9"))
    }

    const STACK: &str = "position axis=one → p : {one:1} i32 ^; scale p[one] by=0 → q : {one:1} i32 ^; offset q[one] by=ONE → r : {one:1} i32 ^; convert r[one] → s : {one:1} f32 ^; mul s[one], x[t] → a : {one:1, t:3} f32 ^; mul s[one], w[t] → b : {one:1, t:3} f32 ^; join a[one, t], b[one, t] one,one→two → y : {two:2, t:3} f32 ^";

    #[test_case("1", "stack(tensors=[%0, %1], dim=0) -> %9:float32[2,3]&9" => "matches"; "as in the system")]
    #[test_case("1", "stack(tensors=[%1, %0], dim=0) -> %9:float32[2,3]&9" => "different"; "in the other order")]
    #[test_case("1", "stack(tensors=[%0, %0], dim=0) -> %9:float32[2,3]&9" => "different"; "the same twice")]
    #[test_case("1", "stack(tensors=[%0, %1], dim=1) -> %9:float32[3,2]&9" => "different"; "along another dimension")]
    #[test_case("2", "stack(tensors=[%0, %1], dim=0) -> %9:float32[2,3]&9" => "different"; "a system with another number than one")]
    fn a_stack(one: &str, run: &str) -> &'static str {
        several(&["x {t:3}", "w {t:3}"], &STACK.replace("ONE", one), run)
    }

    const MASKED: &str = "matmul q[t, h], k[z, h] contract=h → a : {t:4, z:4} f32 ^; scale a[t, z] by=0.5 → b : {t:4, z:4} f32 ^; add b[t, z], m[t, z] → c : {t:4, z:4} f32 ^; softmax c[t, z] over=z → d : {t:4, z:4} f32 ^; matmul d[t, z], v[z, h] contract=z → y : {t:4, h:4} f32 ^";

    /// `%7` is the mask with a dimension for the batch.
    #[test_case("view(self=%3, size=[1, 4, 4]) -> %7:float32[1,4,4]&3", "is_causal=false, attn_mask=%7, scale=none" => "matches"; "as in the system")]
    #[test_case("view(self=%3, size=[1, 4, 4]) -> %7:float32[1,4,4]&3", "is_causal=true, attn_mask=%7, scale=none" => "unclear"; "the later tokens hidden too")]
    #[test_case("view(self=%3, size=[1, 4, 4]) -> %7:float32[1,4,4]&3", "is_causal=false, attn_mask=%7, scale=1.0" => "different"; "another scale")]
    #[test_case("view(self=%3, size=[1, 4, 4]) -> %7:float32[1,4,4]&3", "is_causal=false, attn_mask=none, scale=none" => "different"; "without the mask")]
    #[test_case("t(self=%3) -> %8:float32[4,4]&3 @ f.py:1\naten::view(self=%8, size=[1, 4, 4]) -> %7:float32[1,4,4]&3", "is_causal=false, attn_mask=%7, scale=none" => "different"; "the mask with its dimensions exchanged")]
    #[test_case("neg(self=%3) -> %8:float32[4,4]&8 @ f.py:1\naten::view(self=%8, size=[1, 4, 4]) -> %7:float32[1,4,4]&8", "is_causal=false, attn_mask=%7, scale=none" => "different"; "the negative mask")]
    fn a_mask_that_is_an_input(mask: &str, args: &str) -> &'static str {
        let batch = |k: usize| format!("view(self=%{k}, size=[1, 4, 4]) -> %2{k}:float32[1,4,4]&{k}");
        let run = [batch(0), batch(1), batch(2), mask.into(), format!("_scaled_dot_product_flash_attention_for_cpu(query=%20, key=%21, value=%22, dropout_p=0.0, {args}) -> [%30:float32[1,4,4]&30, %31:float32[1,4]&31]"), "view(self=%30, size=[4, 4]) -> %9:float32[4,4]&30".into()];
        several(&["q {t:4, h:4}", "k {z:4, h:4}", "v {z:4, h:4}", "m {t:4, z:4}"], MASKED, &run.join("; "))
    }

    /// The steps of a call, and nothing if a part of the formula cannot be written.
    #[test_case("sigmoid(self=%4)", "[2,3]" => "neg %4 → %5; exp %5 → %6; add %6 1 1 → %7; reciprocal %7 → %8"; "numbers after those of the operands")]
    #[test_case("linalg_vector_norm(self=%4, ord=2, dim=[1])", "[2]" => "mul %4 %4 1 → %5; sum %5 [1] true → %6; sqrt %6 → %7; view %7 [2] → %8"; "a dimension that goes")]
    #[test_case("linalg_vector_norm(self=%4, ord=2, dim=[0, 1])", "[]" => ""; "two dimensions")]
    #[test_case("native_layer_norm(input=%4, normalized_shape=[2, 3], weight=%4, bias=%4, eps=1)", "[2,3]" => ""; "a mean over two dimensions")]
    #[test_case("native_layer_norm(input=%4, normalized_shape=[3], weight=%4, bias=%4)", "[2,3]" => ""; "no eps")]
    #[test_case("softplus(self=%4, beta=2, threshold=20)", "[2,3]" => ""; "a formula for other arguments")]
    #[test_case("var(self=%4, dim=[0], correction=2, keepdim=true)", "[1,3]" => ""; "a division by nothing")]
    fn steps(call: &str, shape: &str) -> String {
        let shown = |a: &Arg| {
            let one = |a: &Arg| a.tensor().map_or_else(|| a.number().map_or(String::new(), |n| if *a == Arg::Bool(true) { "true".into() } else { n.to_string() }), |t| format!("%{}", t.id));
            if let Arg::List(all) = a { format!("[{}]", all.iter().map(one).collect::<Vec<_>>().join(",")) } else { one(a) }
        };
        let log = Log::parse("r", &format!(r#"moonlet recording 1
rank 0 of 1
input x %4:float32[2,3]&4
aten::{call} -> %9:float32{shape}&9 @ f.py:1
"#)).unwrap();
        let Event::Op { call, out } = &log.events[1] else { panic!() };
        let all = Steps::of(call, out.tensor().unwrap()).map_or(vec![], |s| s.calls);
        all.iter().map(|(c, t)| format!("{} {} → %{}", &c.op[6..], c.args.iter().map(|a| shown(&a.1)).collect::<Vec<_>>().join(" "), t.id)).collect::<Vec<_>>().join("; ")
    }
}
