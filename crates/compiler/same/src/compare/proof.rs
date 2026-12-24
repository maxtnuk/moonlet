//! Whether two expressions are certainly not equal for all inputs. That they are written in another way says nothing: `a + (b + c)` is not
//! the expression `(a + b) + c`, and a model computed in pieces has none of the expressions of the whole one.
//!
//! ```text
//! silu(x · w)    silu(x · v)     different: one of them does not read w
//! norm(x, 1e-5)  norm(x, 1e-6)   different: another `eps`, and the rest is the same
//! x + silu(x)    x + exp(x)      not proven: nothing here says that silu is not exp
//! softmax(x + 2) softmax(x + 3)  not proven, and the same
//! ```
//!
//! That an input is read says nothing either: `y` cancels out in `(x + y) - y`, and so does a value without the axis of a softmax that is added to
//! what the softmax reads. So an input counts only if the result was seen to change with it, see [`Probe`], and if no line on the way to it can
//! drop it.

use super::probe::Probe;
use super::stacked::STACK;
use crate::expr::{Expr, Exprs, Id};
use std::collections::{BTreeSet, HashMap, HashSet};

/// An input, and the entries of its axes if only these are read.
type Leaf<'a> = (&'a str, Vec<(&'a str, i64)>);

/// Instructions that put cells in another place. Their attributes are names and sizes, and other ones can give the same cells in the end.
const PLACES: [&str; 10] = ["matmul", "position", "rename", "flatten", "unflatten", "cut", "join", "select", "lookup", "update"];

/// Sums, products, and what only moves or drops cells.
pub(super) const LINEAR: [&str; 21] = [
    "add", "sub", "mul", "div", "matmul", "scale", "offset", "sum", "convert", "rename", "flatten", "unflatten", "cut", "select", "join", "lookup", "update", "rotate_half", "causal_inf", "causal_zero", STACK,
];

/// How many pairs of values are looked at. There can be more than lines, and nobody waits for a proof.
const MOST: usize = 1_000_000;

pub(super) struct Proof<'a> {
    pub(super) exprs: &'a Exprs,
    /// Instructions of which it is known what they compute.
    pub(super) known: &'a HashSet<String>,
    /// The sizes of the axes.
    pub(super) sizes: &'a [(String, usize)],
    /// How many axes a value has, if that is known.
    pub(super) axes: &'a HashMap<Id, usize>,
}

/// What the lines between a value and the result do with it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
struct Way {
    /// Only some of the cells are looked at.
    part: bool,
    /// A softmax reads it, and only sums and products are in between.
    soft: bool,
    /// It is summed, and only sums and products are in between.
    summed: bool,
}

impl<'a> Proof<'a> {
    /// Why `here`, of the plan, is not `want`, of the model. `None` if that is not certain.
    pub(super) fn differ(&self, here: Id, want: Id) -> Option<String> {
        self.other_inputs(here, want).or_else(|| self.other_step(here, want))
    }

    /// An input that one of them needs and the other never reads.
    fn other_inputs(&self, here: Id, want: Id) -> Option<String> {
        let only = |a: Id, b: Id| {
            let read: Vec<_> = self.behind(b, |_, _, _| Some(Way::default())).into_iter().filter_map(|id| self.leaf(id)).collect();
            let probe = self.probe(a);
            let moves = |x: &Leaf| probe.moves(&|id| self.leaf(id).is_some_and(|y| !apart(x, &y)));
            self.sure(a).into_iter().find(|x| read.iter().all(|y| apart(x, y)) && moves(x))
        };
        let model = only(want, here).map(|x| format!("the result does not depend on {}, and in the model it does", shown(&x)));
        model.or_else(|| only(here, want).map(|x| format!("the result depends on {}, and in the model it does not", shown(&x))))
    }

    /// The only place in which they differ, if that is another input or another attribute of the same instruction. The value there can be read
    /// several times, as in a residual.
    fn other_step(&self, here: Id, want: Id) -> Option<String> {
        let (x, y) = self.only_other(here, want)?;
        let needed = |of: Id, id: Id| self.behind(of, |e, k, way| self.needs(e, k, way)).contains(&id) && self.probe(of).moves(&|other| other == id);
        (needed(here, x) && needed(want, y)).then(|| Some(format!("the only difference is that {}", self.other_value(x, y)?)))?
    }

    fn probe(&self, of: Id) -> Probe<'_> {
        Probe::new(self.exprs, of, self.sizes, self.axes)
    }

    /// The two values that are certainly different and that all other differences come from.
    fn only_other(&self, here: Id, want: Id) -> Option<(Id, Id)> {
        let mut found: HashMap<(Id, Id), Option<(Id, Id)>> = HashMap::new();
        let mut next = vec![(here, want)];
        while let Some((x, y)) = next.pop() {
            if found.contains_key(&(x, y)) {
                continue;
            }
            if found.len() == MOST {
                return None;
            }
            let (a, b) = (self.exprs.get(x), self.exprs.get(y));
            let alike = (&a.op, &a.attrs, a.result, &a.elem, a.reads.len()) == (&b.op, &b.attrs, b.result, &b.elem, b.reads.len());
            if self.leaf(x).is_some() || !alike {
                found.insert((x, y), self.other_value(x, y).map(|_| (x, y)));
                continue;
            }
            let ways = ways(a, b);
            let open: Vec<_> = ways.iter().flatten().copied().filter(|p| !found.contains_key(p)).collect();
            if !open.is_empty() {
                // again when these are known
                next.push((x, y));
                next.extend(open);
                continue;
            }
            let one = |pairs: &Vec<(Id, Id)>| {
                let mut all = pairs.iter().map(|p| found[p]);
                let first = all.next()??;
                all.all(|o| o == Some(first)).then_some(first)
            };
            let only = ways.iter().find_map(one);
            found.insert((x, y), only);
        }
        found[&(here, want)]
    }

    /// Another input, or the same instruction with the same operands and another attribute.
    fn other_value(&self, here: Id, want: Id) -> Option<String> {
        if let (Some(x), Some(y)) = (self.leaf(here), self.leaf(want)) {
            return apart(&x, &y).then(|| format!("{} is read here and {} in the model", shown(&x), shown(&y)));
        }
        let (a, b) = (self.exprs.get(here), self.exprs.get(want));
        // an input has other cells at every place
        let cells = a.op == "cut" && self.leaf(a.reads[0]).is_some() && a.attrs[..2] == b.attrs[..2];
        let known = cells || !PLACES.contains(&a.op.as_str()) && self.known.contains(&a.op);
        let one = (&a.op, a.result, &a.elem, &a.reads) == (&b.op, b.result, &b.elem, &b.reads);
        let certain = known && one && self.other_attrs(a, b) && a.reads.iter().any(|r| !self.sure(*r).is_empty());
        certain.then(|| format!("{} has {} here and {} in the model", a.op, a.attrs.join(", "), b.attrs.join(", ")))
    }

    /// Whether an attribute has another value in `a` than in `b`, so that the results are not the same.
    fn other_attrs(&self, a: &Expr, b: &Expr) -> bool {
        // `outer(x, x)` is the same along both of its axes, but an input that has all axes is not
        let full = |id: &Id| self.leaf_ids(*id).iter().any(|l| self.axes.contains_key(l) && self.axes.get(l) == self.axes.get(id));
        let long = |axis: &str| self.sizes.iter().any(|(x, n)| x == axis && *n > 1);
        let other = |(x, y): (&String, &String)| {
            let ((k, x), (l, y)) = (x.split_once('=')?, y.split_once('=')?);
            Some(k == l && match (x.parse::<f64>(), y.parse::<f64>()) {
                // a softmax is the same for `x + 2` and `x + 3`, and `cos` for `2 x` and `-2 x`
                (Ok(x), Ok(y)) => ["eps", "from"].contains(&k) && x != y,
                // along an axis of one entry, a `softmax` is 1 for both
                _ => x != y && long(x) && long(y) && ["softmax", "rmsnorm"].contains(&a.op.as_str()) && full(&a.reads[0]),
            })
        };
        a.attrs.len() == b.attrs.len() && a.attrs.iter().zip(&b.attrs).any(|p| other(p) == Some(true))
    }

    /// The inputs on which the value depends, unless they cancel out.
    fn sure(&self, id: Id) -> BTreeSet<Leaf<'a>> {
        self.leaf_ids(id).into_iter().filter_map(|id| self.leaf(id)).collect()
    }

    fn leaf_ids(&self, id: Id) -> Vec<Id> {
        self.behind(id, |e, k, way| self.needs(e, k, way)).into_iter().filter(|id| self.leaf(*id).is_some()).collect()
    }

    /// The value and those that it is computed from, down to the inputs. `through`: `None` if it does not go on to an operand, and else the way
    /// to that.
    fn behind(&self, id: Id, through: impl Fn(&Expr, usize, Way) -> Option<Way>) -> HashSet<Id> {
        let (mut seen, mut next) = (HashSet::new(), vec![(id, Way::default())]);
        while let Some((id, way)) = next.pop() {
            if seen.insert((id, way)) && self.leaf(id).is_none() {
                let e = self.exprs.get(id);
                next.extend((0..e.reads.len()).filter_map(|k| Some((e.reads[k], through(e, k, way)?))));
            }
        }
        seen.into_iter().map(|(id, _)| id).collect()
    }

    /// The input that `id` is, or an entry of one.
    fn leaf(&self, mut id: Id) -> Option<Leaf<'a>> {
        let mut entries = vec![];
        loop {
            let e = self.exprs.get(id);
            if let Some(name) = e.input_name() {
                return Some((name, entries));
            }
            entries.push(e.selected()?);
            id = e.reads[0];
        }
    }

    fn reads_inputs(&self, id: Id) -> bool {
        let (mut seen, mut next) = (HashSet::new(), vec![id]);
        while let Some(id) = next.pop() {
            if self.leaf(id).is_some() {
                return true;
            }
            next.extend(self.exprs.get(id).reads.iter().filter(|r| seen.insert(**r)));
        }
        false
    }

    /// Whether some or all cells can be 0 whatever the inputs are, such as those of the first entry times its number. What is multiplied by them
    /// has no effect.
    fn can_vanish(&self, id: Id) -> bool {
        const FACTORS: [&str; 11] = ["mul", "matmul", "scale", "convert", "rename", "flatten", "unflatten", "cut", "select", "lookup", "join"];
        let factors = self.behind(id, |e, _, _| FACTORS.contains(&e.op.as_str()).then_some(Way::default()));
        factors.into_iter().any(|id| {
            let e = self.exprs.get(id);
            let nothing = e.op == "sub" && e.reads[0] == e.reads[1];
            nothing || self.exprs.number(id) == Some(0) || ["position", "causal_zero"].contains(&e.op.as_str())
        })
    }

    /// Whether `e` needs its operand `k`: `None` if it could give the same with another one. `way`: from `e` to the result. The answer
    /// is that from the operand.
    fn needs(&self, e: &Expr, k: usize, way: Way) -> Option<Way> {
        let op = e.op.as_str();
        // the entries of a softmax are 1 in sum, and the squares of a norm are the size
        if way.summed && ["softmax", "rmsnorm"].contains(&op) {
            return None;
        }
        // what follows a function of the sums and products is no longer the same for all entries
        let way = if LINEAR.contains(&op) { way } else { Way { soft: false, summed: false, ..way } };
        let some = Some(Way { part: true, ..way });
        let axes = |id: &Id| self.axes.get(id);
        let twice = || e.reads.iter().enumerate().any(|(j, r)| j != k && *r == e.reads[k]);
        match op {
            _ if !self.known.contains(op) && op != STACK => None,
            // the part can be one that this does not make
            "join" | "update" | STACK if way.part => None,
            // all rows can be written, and the same row twice
            "update" => some.filter(|_| k == 2),
            "cut" | "select" => some,
            "lookup" => some.filter(|_| k == 0),
            "causal_inf" | "causal_zero" => some.filter(|_| k == 0),
            // the same for all entries that a softmax reads, if it does not have their axis
            "add" | "sub" if way.soft && e.reads.iter().any(|r| axes(r).is_none_or(|n| Some(n) > axes(&e.reads[k]))) => None,
            // the larger of `x` and what is larger than `x`
            "maximum" | "minimum" | "clamp_min" | "clamp_max" => None,
            "sub" | "div" if twice() => None,
            "scale" if e.attrs.iter().any(|a| a.strip_prefix("by=").and_then(|n| n.parse::<f64>().ok()).is_none_or(|n| n == 0.0)) => None,
            "mul" | "matmul" if (0..e.reads.len()).any(|j| j != k && self.can_vanish(e.reads[j])) => None,
            "softmax" if e.attrs.iter().any(|a| self.sizes.iter().any(|(x, n)| a.strip_prefix("over=") == Some(x) && *n == 1)) => None,
            // the same for `x` and `2 x`
            "rmsnorm" if e.attrs.iter().filter_map(|a| a.strip_prefix("eps=")).any(|n| n.parse::<f64>().is_ok_and(|n| n == 0.0)) => None,
            "softmax" => Some(Way { soft: true, ..way }),
            "sum" | "sumsq" => Some(Way { summed: true, ..way }),
            // and so they are if all that they are multiplied by is the same
            "matmul" if !e.reads.iter().enumerate().any(|(j, r)| j != k && self.reads_inputs(*r)) => Some(Way { summed: true, ..way }),
            _ => Some(way),
        }
    }
}

/// The operands that differ, in pairs, in every way in which they can belong together.
fn ways(a: &Expr, b: &Expr) -> Vec<Vec<(Id, Id)>> {
    let both = || a.reads.iter().copied().zip(b.reads.iter().copied());
    let in_order: Vec<_> = both().filter(|(x, y)| x != y).collect();
    let mut all = vec![in_order];
    if let ([a0, a1], [b0, b1], true) = (&a.reads[..], &b.reads[..], a.any_order()) {
        all.push([(*a0, *b1), (*a1, *b0)].into_iter().filter(|(x, y)| x != y).collect());
    }
    // the same value on both sides leaves the fewest open
    all.sort_by_key(|w| w.len());
    all
}

/// Whether two inputs have no cell in common.
fn apart(a: &Leaf, b: &Leaf) -> bool {
    a.0 != b.0 || a.1.iter().any(|(axis, n)| b.1.iter().any(|(other, m)| axis == other && n != m))
}

/// `w[layer=2]`
fn shown((name, entries): &Leaf) -> String {
    let all: Vec<String> = entries.iter().map(|(axis, n)| format!("{axis}={n}")).collect();
    if all.is_empty() { name.to_string() } else { format!("{name}[{}]", all.join(", ")) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::Model;
    use moonlet::ops::Instructions;
    use test_case::test_case;

    const NORM: &str = "rmsnorm(x, over=h, eps=1e-5)";

    /// The reason, for two models with the same inputs. `t` and `h` have several entries and `k` and `l` one.
    #[test_case("x * w", "x * v", "the result does not depend on v, and in the model it does"; "another input")]
    #[test_case("x * w", "x", "the result depends on w, and in the model it does not"; "an input more")]
    #[test_case("(x + w) + w", "(x + w) + x", "the only difference is that w is read here and x in the model"; "an input again")]
    #[test_case("silu(x + w) - v * x", "silu(x + v) - v * w", ""; "two places")]
    #[test_case("exp(x + w) * w * v", "exp(x + v) * w * v", "the only difference is that w is read here and v in the model"; "one place")]
    #[test_case(NORM, "rmsnorm(x, over=h, eps=1e-6)", "the only difference is that rmsnorm has over=h, eps=1e-5 here and over=h, eps=1e-6 in the model"; "another number")]
    #[test_case("silu(rmsnorm(x, over=h, eps=1)) + rmsnorm(x, over=h, eps=1)", "silu(rmsnorm(x, over=h, eps=2)) + rmsnorm(x, over=h, eps=2)", "the only difference is that rmsnorm has over=h, eps=1 here and over=h, eps=2 in the model"; "a value that is read twice")]
    #[test_case("rmsnorm(rmsnorm(x, over=h, eps=1), over=h, eps=2)", "rmsnorm(rmsnorm(x, over=h, eps=2), over=h, eps=1)", ""; "two numbers that can make up for each other")]
    #[test_case("cos(x * 2)", "cos(x * -2)", ""; "a sign that a later line can drop")]
    #[test_case("softmax(x, over=t)", "softmax(x, over=h)", "the only difference is that softmax has over=t here and over=h in the model"; "another axis")]
    #[test_case("softmax(outer(c, rename(c, h -> t)), over=t)", "softmax(outer(c, rename(c, h -> t)), over=h)", ""; "axes along which a value is the same")]
    #[test_case("sum(x, over=t) *[h] c", "rename(sum(x, over=h), t -> h) *[h] c", ""; "a sum over another axis")]
    #[test_case("softmax(one, over=k)", "softmax(one, over=l)", ""; "axes of one entry")]
    #[test_case("x + (w + v)", "(x + w) + v", ""; "the same in another order")]
    #[test_case("silu(x)", "exp(x)", ""; "another instruction")]
    #[test_case("x + w * 0", "x", ""; "times 0")]
    #[test_case("x + (w - w)", "x", ""; "without itself")]
    #[test_case("maximum(x, minimum(x, w))", "x", ""; "the larger of x and what is not larger")]
    #[test_case("join(x, w, h, h -> all)[all=1]", "x[h=1]", ""; "a part that is not read")]
    #[test_case("silu(x)[h=1]", "silu(w)[h=1]", "the result does not depend on w, and in the model it does"; "a part of all cells")]
    #[test_case("x[h=1] * 2", "x[h=2] * 2", "the result does not depend on x[h=2], and in the model it does"; "another entry")]
    #[test_case("x[h=1] * silu(x)[h=1]", "x[h=2] * silu(x)[h=1]", "the only difference is that x[h=1] is read here and x[h=2] in the model"; "another entry of an input that is read whole")]
    #[test_case("x + w * convert(position(h) * 0, to=f32)", "x", ""; "times a value that is 0")]
    #[test_case("(x - x) * w", "(x - x) * v", ""; "times nothing")]
    #[test_case("a, b = cut(x * convert(position(h), to=f32), h -> p:1, q:3); a * w[h=1]", "a, b = cut(x * convert(position(h), to=f32), h -> p:1, q:3); a * v[h=1]", ""; "times the number of the first entry")]
    #[test_case("cos(convert(position(h), to=f32)) * w", "cos(convert(position(h), to=f32)) * v", "the result does not depend on v, and in the model it does"; "times the cosine of a number")]
    #[test_case("softmax(x + 2, over=h)", "softmax(x + 3, over=h)", ""; "a sum that a softmax drops")]
    #[test_case("join(x, w, h, h -> all)[all=1]", "join(x, v, h, h -> all)[all=1]", ""; "another input in a part that is not read")]
    #[test_case("join(x, w, h, h -> all)[all=position(h)]", "x * 1", ""; "rows that are not read")]
    #[test_case("x[t=position(t) <- v]", "w[t=position(t) <- v]", ""; "rows that are all written")]
    #[test_case("rmsnorm(convert(position(h) * 0, to=f32), over=h, eps=1)", "rmsnorm(convert(position(h) * 0, to=f32), over=h, eps=2)", ""; "another number for zeros")]
    #[test_case("softmax(one * 2, over=k)", "softmax(one * 3, over=k)", ""; "along one entry")]
    #[test_case("a, b = cut(join(x, x, h, h -> all), all -> p:4, q:4); rename(a, p -> h)", "a, b = cut(join(x, x, h, h -> all), all -> q:4, p:4); rename(b, p -> h)", ""; "two parts that are equal")]
    #[test_case("a, b = cut(x, h -> p:2, q:2); a", "a, b = cut(x, h -> q:2, p:2); b", "the only difference is that cut has h, p:2, from=0 here and h, p:2, from=2 in the model"; "two parts of an input")]
    #[test_case("w * 0.5", "((w + v) - v) * 0.5", ""; "a value that is added and taken away")]
    #[test_case("x", "x + (w * 2 - w - w)", ""; "a value that is taken away twice")]
    #[test_case("x", "x + w * v - v * w", ""; "a product that is taken away")]
    #[test_case("x", "x + (w * (x + v) - w * x - v * w)", ""; "a product of a sum that is taken away")]
    #[test_case("x", "x + (cos(w) - cos(w * -1))", ""; "the same for w and -w")]
    #[test_case("x", "x * w / w", ""; "a factor that is divided by")]
    #[test_case("x", "x + rmsnorm(w, over=h, eps=1) + rmsnorm(w * -1, over=h, eps=1)", ""; "a norm of w and of -w")]
    #[test_case("x", "a, b = cut(join(w, v, h, h -> all), all -> p:4, q:4); x + (w - rename(a, p -> h))", ""; "a part that is taken away")]
    #[test_case("x", "x + ((w + v * 1000000) - v * 1000000 - w) * 1000000000", ""; "what rounding leaves over")]
    #[test_case("(rmsnorm(x, over=h, eps=1) + w) - rmsnorm(x, over=h, eps=1)", "(rmsnorm(x, over=h, eps=2) + w) - rmsnorm(x, over=h, eps=2)", ""; "another number in a value that is taken away")]
    #[test_case("x", "x + (w + rotate_half(rotate_half(w, axis=h), axis=h))", ""; "two halves of a turn")]
    #[test_case("x", "x + (rmsnorm(w * 2, over=h, eps=0) - rmsnorm(w, over=h, eps=0))", ""; "a norm without eps of twice the value")]
    #[test_case("x", "x * (softmax(w, over=h) *[h] (convert(position(h) * 0, to=f32) + 1))", ""; "a sum of all of a softmax with a number")]
    #[test_case("x", "w0, w1 = cut(w, h -> p:1, q:3); c0, c1 = cut(c, h -> p:1, q:3); x * ((w *[h] c) - (w0 *[p] c0) - (w1 *[q] c1) + 1)", ""; "a product that is taken away in parts")]
    #[test_case("softmax(silu(x + w), over=t)", "softmax(silu(x + c), over=t)", "the result does not depend on c, and in the model it does"; "a sum of which a softmax reads a function")]
    #[test_case("x", "x + exp(exp(exp(w * 1000)))", ""; "a number that is too large")]
    #[test_case("softmax(x, over=h)", "softmax(x + d, over=h)", ""; "a sum that a softmax drops for every row")]
    #[test_case("softmax(x, over=h)", "softmax(x * 2 - d * 2, over=h)", ""; "a difference that a softmax drops")]
    #[test_case("softmax(x *[h] rename(w, t -> s), over=t)", "softmax((x + c) *[h] rename(w, t -> s), over=t)", ""; "a sum that a softmax drops after a product")]
    #[test_case("softmax(x, over=h)", "softmax(x, over=h) + softmax(w + 2, over=h) - softmax(w, over=h)", ""; "two softmaxes that are equal")]
    #[test_case("x", "x * sum(softmax(w, over=h), over=h)", ""; "all of a softmax")]
    #[test_case("x", "x * sum(softmax(w, over=h) * 2, over=h)", ""; "all of a softmax times 2")]
    #[test_case("softmax(x + c, over=h)", "softmax(x + v, over=h)", "the result does not depend on v, and in the model it does"; "a sum that a softmax does not drop")]
    #[test_case("softmax(x *[h] rename(w, t -> s), over=s) *[s] rename(v, t -> s)", "softmax(x *[h] rename(v, t -> s), over=s) *[s] rename(v, t -> s)", "the result depends on w, and in the model it does not"; "attention with other keys")]
    #[test_case("(x + w) - v * x", "(x + w) - w * x", "the result depends on v, and in the model it does not"; "a difference that stays")]
    fn why(here: &str, want: &str, reason: &str) {
        // `lines; value`
        let flat = |e: &str| {
            let (lines, e) = e.rsplit_once("; ").map_or((String::new(), e), |(l, e)| (format!("  {}\n", l.replace("; ", "\n  ")), e));
            let text = format!("f(x : {{t:4, h:4}}, w : {{t, h}}, v : {{t, h}}, one : {{k:1, l:1}}, d : {{t}}, c : {{h}}):\n{lines}  return {e}\n");
            moonlet_logical::flatten(&text.parse().unwrap(), Default::default()).unwrap_or_else(|e| panic!("{e:?}")).0
        };
        let (here, want, mut exprs) = (flat(here), flat(want), Exprs::default());
        let (a, b) = (Model::read(&mut exprs, &here, "f").unwrap(), Model::read(&mut exprs, &want, "f").unwrap());
        let axes = a.origins.iter().chain(&b.origins).map(|(id, o)| (*id, o.value.axes.len())).collect();
        let (a, b) = (a.returned[0].0, b.returned[0].0);
        let known = Instructions::standard().names().into_iter().map(String::from).collect();
        assert_eq!(Proof { exprs: &exprs, known: &known, sizes: &want.sizes, axes: &axes }.differ(a, b).unwrap_or_default(), reason);
    }

    /// `op` of `x` and `w`, and `x`. The mask can hide every cell of a part, and nothing is known of an instruction that the model does not have.
    #[test_case("add", 1 => true; "a sum needs both")]
    #[test_case("causal_inf", 1 => false; "the numbers of the entries")]
    #[test_case("both", 1 => false; "an instruction that is not known")]
    fn what_is_needed(op: &str, k: usize) -> bool {
        let mut exprs = Exprs::default();
        let mut e = |op: &str, attrs: &[&str], reads: Vec<Id>| exprs.add(Expr { op: op.into(), attrs: crate::expr::text(attrs), reads, result: 0, elem: "f32".into() });
        let inputs = [e("input", &["x"], vec![]), e("input", &["w"], vec![])];
        let made = e(op, &[], inputs.to_vec());
        let known = Instructions::standard().names().into_iter().map(String::from).collect();
        let proof = Proof { exprs: &exprs, known: &known, sizes: &[], axes: &HashMap::new() };
        proof.needs(exprs.get(made), k, Way::default()).is_some()
    }

    /// `y = f(x + f(x + …))` with another number at the beginning: every value is read twice, and there are more ways to pair them than lines.
    #[test]
    fn many_lines() {
        let chain = |exprs: &mut Exprs, eps: &str, n: usize| {
            let mut e = |op: &str, attrs: &[&str], reads: Vec<Id>| exprs.add(Expr { op: op.into(), attrs: crate::expr::text(attrs), reads, result: 0, elem: "f32".into() });
            let x = e("input", &["x"], vec![]);
            let first = e("rmsnorm", &["over=h", eps], vec![x]);
            (0..n).fold(first, |y, _| {
                let s = e("rmsnorm", &["over=h", "eps=1"], vec![y]);
                e("add", &[], vec![y, s])
            })
        };
        let differ = |n: usize| {
            let mut exprs = Exprs::default();
            let (a, b) = (chain(&mut exprs, "eps=2", n), chain(&mut exprs, "eps=3", n));
            let known = Instructions::standard().names().into_iter().map(String::from).collect();
            Proof { exprs: &exprs, known: &known, sizes: &[], axes: &HashMap::new() }.differ(a, b).is_some()
        };
        assert!(differ(20_000));
    }
}
