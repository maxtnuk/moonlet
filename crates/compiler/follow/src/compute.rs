//! What an operation of a run computes: the expression of the system that does the same with the same, found by [`Whole::find`].
//!
//! PyTorch counts dimensions and the system names axes. The names of the operands say which axes are multiplied, summed and kept, so there is
//! at most one expression to ask for, and nothing is guessed from shapes.
//!
//! [`Whole::find`]: moonlet_same::Whole::find

use crate::ir::{full, Program};
use crate::log::{Arg, Call, Tensor};
use crate::piece::{Digit, Dim, Fixed, Piece};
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

/// Operations that give the same cells with another shape.
const VIEWS: [&str; 17] = [
    "view", "_unsafe_view", "reshape", "t", "transpose", "permute", "unsqueeze", "squeeze", "clone", "contiguous", "detach", "alias", "flatten", "lift_fresh", "_reshape_alias", "wait_tensor",
    "_wrap_tensor_autograd",
];

/// Whether an operation only makes another tensor for cells, so that it does not matter when they are written.
pub(crate) fn only_views(op: &str) -> bool {
    matches!(op, "view" | "_unsafe_view" | "t" | "transpose" | "permute" | "unsqueeze" | "squeeze" | "detach" | "alias" | "_reshape_alias" | "slice" | "select" | "split" | "split_with_sizes" | "unbind")
}

pub(crate) struct Computer<'a> {
    pub(crate) program: &'a Program,
    pub(crate) call: &'a Call,
    /// What is known of a tensor.
    pub(crate) get: &'a dyn Fn(&Tensor) -> Known,
}

impl Computer<'_> {
    fn lost(&self, sure: bool, why: impl Into<String>) -> Lost {
        Lost { why: why.into(), place: self.call.place.clone(), sure, told: false }
    }

    fn unknown(&self, what: &str) -> Lost {
        self.lost(false, format!("{}{what}, which is not understood here", self.op()))
    }

    fn op(&self) -> &str {
        self.call.op.split_once("::").map_or(&self.call.op, |x| x.1)
    }

    fn read(&self, arg: &str) -> Known {
        match self.call.arg(arg) {
            Arg::Tensor { tensor, .. } => (self.get)(tensor),
            Arg::Number(_) => Err(self.lost(self.program.understood, format!("{} with a number, which the system does not compute", self.op()))),
            _ => Err(self.unknown("")),
        }
    }

    /// The results, of which `outs` are the tensors.
    pub(crate) fn results(&self, outs: &[&Tensor]) -> Vec<Known> {
        let found = self.found(outs).unwrap_or_else(|e| vec![Err(e); outs.len()]);
        outs.iter().zip(found).map(|(t, found)| {
            let mut pieces = found?;
            pieces.retain(|p| p.shape() == t.shape);
            if pieces.is_empty() { Err(self.unknown(&format!(" to the shape {:?}", t.shape))) } else { Ok(self.program.alike(pieces)) }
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
        let one = Arg::Number(1.0);
        Ok(match plain {
            "empty" | "empty_like" | "new_empty" => vec![Err(self.lost(true, "memory that nothing was written to"))],
            "slice" | "select" | "split" | "split_with_sizes" | "unbind" | "narrow" => return self.parts(op, outs),
            "cat" => vec![self.cat()],
            "copy" => {
                let (to, from) = (self.call.arg("self").tensor(), self.call.arg("src").tensor());
                if to.zip(from).is_none_or(|(a, b)| a.shape != b.shape || a.dtype != b.dtype) {
                    return Err(self.unknown(" to another shape or element type"));
                }
                vec![self.read("src")]
            }
            "_to_copy" if same_type("self") => vec![self.read("self")],
            "_to_copy" => vec![self.unary("convert", outs[0], None)],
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
            "silu" => vec![self.unary("silu", outs[0], None)],
            "softmax" | "_softmax" => vec![self.unary("softmax", outs[0], Some(whole("dim").ok_or_else(|| self.unknown(""))?))],
            "topk" if *self.call.arg("largest") == Arg::Bool(true) && *self.call.arg("sorted") == Arg::Bool(true) => return self.top_k(outs),
            _ => return Err(self.unknown("")),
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
            "slice" if whole("step") != Some(1) => return Err(self.unknown(" with a step")),
            "slice" => at(whole("start").unwrap_or(0)),
            "narrow" => at(whole("start").ok_or_else(|| self.unknown(""))?),
            "select" => at(whole("index").ok_or_else(|| self.unknown(""))?),
            _ => 0,
        };
        Ok(outs.iter().map(|o| {
            let n = if keep { o.shape[dim] } else { 1 };
            let part: Vec<Piece> = all.iter().filter_map(|p| p.taken(dim, next, n, keep)).collect();
            let from = next;
            next += n;
            if part.is_empty() { Err(self.lost(false, format!("cells {from} to {} of {}, which are no equal part of an axis", from + n, self.program.name(&all[0])))) } else { Ok(part) }
        }).collect())
    }

    fn cat(&self) -> Known {
        let Arg::List(all) = self.call.arg("tensors") else { return Err(self.unknown("")) };
        let parts = all.iter().map(|a| (self.get)(a.tensor().ok_or_else(|| self.unknown(""))?)).collect::<Result<Vec<_>, _>>()?;
        let n = parts[0][0].dims.len();
        let dim = self.call.arg("dim").whole().unwrap_or(0).rem_euclid(n.max(1) as i64) as usize;
        joined(self.program, &parts, |p| Some(p.clone()), dim).map_err(|why| self.lost(why.0, why.1))
    }

    /// `over`: a dimension that the operation needs all of.
    fn unary(&self, name: &str, out: &Tensor, over: Option<i64>) -> Known {
        let all = self.read("self")?;
        self.whole_sums(name, &all)?;
        let mut found = vec![];
        for p in &all {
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

    fn not_whole(&self, name: &str, x: &Piece) -> Lost {
        self.lost(self.program.understood, format!("{name} of {}, over cells that are not all of an axis", self.program.name(x)))
    }

    fn whole_sums(&self, name: &str, x: &[Piece]) -> Result<(), Lost> {
        if x[0].sums.is_empty() {
            return Ok(());
        }
        Err(self.lost(true, format!("{name} of {}, before the ranks added up their parts", self.program.name(&x[0]))))
    }

    /// The axis that this dimension is all of.
    fn axis(&self, p: &Piece, dim: i64) -> Option<String> {
        let d = &p.dims[dim.rem_euclid(p.dims.len().max(1) as i64) as usize];
        let axes = self.program.axes(p.of);
        // of an axis with one cell nothing is left to see
        axes.iter().find(|(a, n)| *n > 1 && *d == full(a, *n)).map(|(a, _)| a.to_string())
    }

    fn top_k(&self, outs: &[&Tensor]) -> Result<Vec<Known>, Lost> {
        let all = self.read("self")?;
        self.whole_sums("top_k", &all)?;
        let (k, dim) = (self.call.arg("k").whole(), self.call.arg("dim").whole().unwrap_or(-1));
        let mut found: Vec<Vec<Piece>> = vec![vec![]; outs.len()];
        for p in &all {
            let Some(axis) = self.axis(p, dim) else { continue };
            // the system has a name for the new axis, which PyTorch does not
            let names = self.program.whole.all().iter().filter(|e| e.op == "top_k" && e.reads == [p.of]).filter_map(|e| e.attrs.get(1)?.strip_prefix("k="));
            for (name, size) in names.filter_map(|n| n.split_once(':')) {
                let Some(n) = size.parse::<usize>().ok().filter(|n| Some(*n as i64) == k) else { continue };
                for (result, o) in outs.iter().enumerate() {
                    // the numbers of the cells are i64 in PyTorch, whatever the system has
                    let elem = if result == 1 { "i32" } else { elem(&o.dtype) };
                    let e = Expr { op: "top_k".into(), attrs: vec![format!("over={axis}"), format!("k={name}:{size}")], reads: vec![p.of], result, elem: elem.into() };
                    let mut dims = p.dims.clone();
                    let at = dim.rem_euclid(dims.len() as i64) as usize;
                    dims[at] = full(name, n);
                    let new = self.program.whole.find(e).map(|of| Piece { of, dims, ..p.clone() });
                    let found = &mut found[result];
                    if let Some(new) = new.filter(|p| !found.contains(p)) {
                        found.push(new);
                    }
                }
            }
        }
        if all.iter().all(|p| self.axis(p, dim).is_none()) {
            return Err(self.not_whole("top_k", &all[0]));
        }
        let each = found.into_iter().zip(outs).enumerate();
        Ok(each.map(|(k, (f, o))| if f.is_empty() { Err(self.not_there("top_k", &[&all[0]], o, k)) } else { Ok(f) }).collect())
    }

    /// Dimensions are counted from the last one.
    fn elementwise(&self, name: &str, a: Vec<Piece>, b: Vec<Piece>, out: &Tensor) -> Known {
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
        let sums_fit = match name {
            "add" => a.sums.is_empty() == b.sums.is_empty(),
            "div" => b.sums.is_empty(),
            _ => a.sums.is_empty() || b.sums.is_empty(),
        };
        if !sums_fit {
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
        let near = |e: &&Expr| e.op == name && e.result == result && e.reads.len() == reads.len() && reads.iter().all(|r| e.reads.contains(&r.of));
        let why = match self.program.whole.all().iter().find(near) {
            Some(e) if e.elem != elem(&out.dtype) && result == 0 => format!("but the result is {}, and {} in the system", elem(&out.dtype), e.elem),
            Some(_) => "but the system does this along other axes".into(),
            None => "which the system does not compute".into(),
        };
        self.lost(self.program.understood, format!("{name} of {}, {why}", names.join(" and ")))
    }
}

/// A piece of a product or of something elementwise.
#[derive(Debug, PartialEq, Eq)]
struct Made {
    /// The axes that were summed.
    over: Vec<String>,
    dims: Vec<Dim>,
    fixed: Fixed,
    sums: Vec<Fixed>,
}

/// What the dimensions mean for the axes `shared`, which both operands have. Several answers are all right: of an axis that both have one
/// cell of, nothing says whether it is summed. None if this is no computation over named axes.
fn combined(a: &Piece, b: &Piece, [la, lb, lo]: [&str; 3], shared: &[String]) -> Vec<Made> {
    let dim = |p: &Piece, letters: &str, l: char| letters.find(l).map_or(vec![], |k| p.dims[k].clone());
    let has = |d: &Dim, axis: &str| d.iter().any(|x| x.axis == axis);
    let mut letters: Vec<char> = la.chars().chain(lb.chars()).collect();
    letters.sort_unstable();
    letters.dedup();
    let (mut over, mut open) = (vec![], vec![]);
    for l in &letters {
        let (x, y, summed) = (dim(a, la, *l), dim(b, lb, *l), !lo.contains(*l));
        if !x.is_empty() && !y.is_empty() && x != y || summed && x != y {
            return vec![];
        }
        // a shared axis has one place, and one that is not shared cannot be in the same dimension of both
        if x.iter().chain(&y).any(|d| shared.contains(&d.axis) != (has(&x, &d.axis) && has(&y, &d.axis))) {
            return vec![];
        }
        over.extend(x.iter().filter(|_| summed).map(|d| d.axis.clone()));
    }
    let sums_exist = letters.iter().any(|l| !lo.contains(*l));
    for axis in shared {
        let of = |p: &Piece| p.fixed.iter().filter(|(d, _)| d.axis == *axis).map(|(d, n)| (d.clone(), *n)).collect::<Vec<_>>();
        if of(a) != of(b) {
            return vec![];
        }
        let kept = letters.iter().filter(|l| lo.contains(**l)).any(|l| has(&dim(a, la, *l), axis));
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
    let dims: Vec<Dim> = lo.chars().map(|l| Some(dim(a, la, l)).filter(|d| !d.is_empty()).unwrap_or_else(|| dim(b, lb, l))).collect();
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
        all.push(Made { over, dims: dims.clone(), fixed, sums });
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
    let names: Vec<String> = parts.iter().map(|p| program.name(&p[0])).collect();
    Err(match why {
        Some((p, Unjoined::Order(order))) => (true, format!("the pieces of {} are joined in the order {order:?}", program.name(p))),
        Some((p, Unjoined::Same)) => (true, format!("the same piece of {} is joined several times", program.name(p))),
        Some((p, Unjoined::Numbers(n))) => (false, format!("the pieces {n:?} of {} are joined, which are no equal part of it", program.name(p))),
        _ => (names.windows(2).any(|n| n[0] != n[1]), format!("pieces of {} are joined", names.join(" and "))),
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

    #[test]
    fn a_dimension_with_other_axes_is_not_summed() {
        // the sizes are the same
        assert!(over(&piece(&[&["t"], &["h"]], &[]), &piece(&[&["f"], &["h"]], &[]), &["h"]).is_empty());
    }
}
