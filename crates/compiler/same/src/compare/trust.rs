//! Instructions that are taken for a value of the model on somebody's word, and what they must compute for that.
//!
//! `attention q[…], k[…], v[…] … → attn@0` is taken for the value `attn@0` of the model. What the model does from the values that the
//! line reads to that one is written as a function, for a person to compare with the kernel. If the model needs something else for it, the word
//! is wrong whatever the kernel does.

use crate::expr::{Exprs, Id};
use crate::expr::model::{Made, Model, INPUT};
use moonlet_logical::flat::Compute;
use moonlet_logical::syntax::{self, AxisSize, Condition, Expr, ExprKind, Named, NamedValue};
use moonlet_logical::{Decimal, Ident};
use moonlet::{Attr, Elem};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;

/// What the model does from `reads`, which have these names, to `made`: a function in the language of the model. An error is one of
/// `made` and a value that the model needs for it and that does not follow from `reads`.
pub(crate) fn function(name: &str, names: &[String], reads: &[Id], made: &[Id], model: &Model, exprs: &Exprs) -> Result<String, (Id, Id)> {
    let given: HashSet<Id> = reads.iter().copied().collect();
    let between = between(&given, made, exprs);
    for id in made {
        if let Some(needs) = missing(&given, *id, &between, exprs) {
            return Err((*id, needs));
        }
    }
    let mut w = Writer { model, exprs, taken: names.iter().cloned().chain([String::from("inf")]).collect(), written: HashMap::new() };
    let mut lines = String::new();
    for (n, id) in names.iter().zip(reads) {
        if let Some(first) = w.written.get(id) {
            // two operands with the same value
            lines += &format!("  # {n} is the same as {first}\n");
        } else {
            w.written.insert(*id, path(n));
        }
    }
    let mut uses: HashMap<Id, usize> = HashMap::new();
    let inner: Vec<Id> = between.iter().copied().filter(|id| !given.contains(id)).collect();
    // all results of a step are written in one line
    let first = |id: &&Id| w.made(**id).and_then(|m| m.ids.iter().find(|i| inner.contains(i))).is_none_or(|i| i == *id);
    inner.iter().filter(first).flat_map(|id| &exprs.get(*id).reads).for_each(|r| *uses.entry(*r).or_default() += 1);
    for (n, id) in names.iter().zip(reads) {
        if !uses.contains_key(id) && !made.contains(id) {
            lines += &format!("  # the model does not need {n} for this\n");
        }
    }
    // an expression reads only what has a lower number
    for id in inner {
        if w.written.contains_key(&id) {
            continue;
        }
        let e = w.expression(id);
        let ids = w.made(id).map(|m| m.ids.clone()).filter(|ids| ids.len() > 1);
        if let Some(ids) = ids {
            let names: Vec<String> = ids.iter().map(|i| w.name(*i)).collect();
            lines += &format!("  {} = {e}\n", names.join(", "));
            ids.into_iter().zip(&names).for_each(|(i, n)| {
                w.written.entry(i).or_insert_with(|| path(n));
            });
        } else if uses.get(&id).is_some_and(|n| *n > 1) {
            let n = w.name(id);
            lines += &format!("  {n} = {e}\n");
            w.written.insert(id, path(&n));
        } else {
            w.written.insert(id, e);
        }
    }
    let results: Vec<String> = made.iter().map(|id| w.written[id].to_string()).collect();
    Ok(format!("{name}({}):\n{lines}  return {}\n", names.join(", "), results.join(", ")))
}

/// What the model computes for `made`, without what is only needed for `given`. In the order of the computation.
fn between(given: &HashSet<Id>, made: &[Id], exprs: &Exprs) -> BTreeSet<Id> {
    let (mut all, mut next) = (BTreeSet::new(), made.to_vec());
    while let Some(id) = next.pop() {
        if all.insert(id) && !given.contains(&id) {
            next.extend(&exprs.get(id).reads);
        }
    }
    all
}

/// If `made` does not follow from what is given: the value nearest to that which is missing, or `made` itself if nothing is there.
fn missing(given: &HashSet<Id>, made: Id, between: &BTreeSet<Id>, exprs: &Exprs) -> Option<Id> {
    let mut follows = given.clone();
    for id in between {
        let e = exprs.get(*id);
        // an input follows from nothing, but `position` reads nothing either
        if e.op != INPUT && e.reads.iter().all(|r| follows.contains(r)) {
            follows.insert(*id);
        }
    }
    if follows.contains(&made) {
        return None;
    }
    // down as long as the other inputs of the computation are there
    let (mut at, mut missing) = (made, made);
    loop {
        let (there, not): (Vec<Id>, Vec<Id>) = exprs.get(at).reads.iter().partition(|r| follows.contains(r));
        match not[..] {
            [only] if there.is_empty() => at = only,
            [first, ..] if !there.is_empty() => (at, missing) = (first, first),
            _ => return Some(missing),
        }
    }
}

struct Writer<'a> {
    model: &'a Model<'a>,
    exprs: &'a Exprs,
    /// Names that mean something in the function. `inf` is a number there.
    taken: HashSet<String>,
    written: HashMap<Id, Expr>,
}

fn ident(name: &str) -> Ident {
    // names of the model are valid, and so are those that `parameters` gives
    Ident::new(name).expect("a name of the model")
}

fn path(name: &str) -> Expr {
    Expr::new(ExprKind::Path(vec![ident(name)]))
}

impl Writer<'_> {
    fn made(&self, id: Id) -> Option<&Rc<Made<'_>>> {
        self.model.origins.get(&id)?.made.as_ref()
    }

    /// That of the model, without the number of the layer: the function is then the same in every layer.
    fn name(&mut self, id: Id) -> String {
        let mut name = self.model.origins.get(&id).map_or("a", |o| o.value.name.as_str()).to_string();
        while !self.taken.insert(name.clone()) {
            name.push('_');
        }
        name
    }

    /// As the model has it, with what it reads written out.
    fn expression(&self, id: Id) -> Expr {
        let Some(m) = self.made(id) else {
            // an entry of an axis, such as the weights of one layer
            let Some((axis, index)) = &self.model.origins[&id].entry else { unreachable!("an input follows from nothing") };
            let value = Box::new(self.written[&self.exprs.get(id).reads[0]].clone());
            return Expr::new(ExprKind::Entry { value, axis: ident(axis), index: i64::try_from(*index).expect("an axis has fewer entries") });
        };
        let read = |k: usize| self.written[&m.reads[k]].clone();
        let one = || Box::new(read(0));
        let two = || Box::new(read(1));
        let idents = |all: &[String]| all.iter().map(|a| ident(a)).collect();
        Expr::new(match &m.step.compute {
            Compute::Contract { over, .. } => ExprKind::Contract { left: one(), right: two(), over: idents(over) },
            Compute::Mul(..) => ExprKind::Mul(one(), two()),
            Compute::Add(..) => ExprKind::Add(one(), two()),
            Compute::Position { axis } => ExprKind::Call { function: ident("position"), args: vec![path(axis)], named: vec![] },
            Compute::Outer(..) => ExprKind::Call { function: ident("outer"), args: vec![read(0), read(1)], named: vec![] },
            Compute::Op { def, attrs, .. } if let Some(kind) = unnamed(def.name(), attrs, one, two) => kind,
            Compute::Op { def, attrs, .. } => {
                let named = def.attributes().zip(attrs).filter_map(|((key, _), a)| Named::new(key, named(a)?)).collect();
                ExprKind::Call { function: ident(def.name()), args: (0..m.reads.len()).map(read).collect(), named }
            }
            Compute::Convert { to, .. } => ExprKind::Convert { value: one(), to: elem(to) },
            Compute::Rename { from, to, .. } => ExprKind::Rename { value: one(), from: ident(from), to: ident(to), only: Condition::default() },
            Compute::Unflatten { from, to, .. } => ExprKind::Unflatten { value: one(), from: ident(from), to: sizes(to) },
            Compute::Cut { from, to, .. } => ExprKind::Cut { value: one(), from: ident(from), to: sizes(to) },
            Compute::Join { from, to, .. } => ExprKind::Join { values: (0..m.reads.len()).map(read).collect(), from: idents(from), to: ident(to) },
            Compute::Flatten { from, to, .. } => ExprKind::Flatten { value: one(), from: idents(from), to: ident(to) },
            Compute::Lookup { axis, .. } => ExprKind::Lookup { table: one(), axis: Some(ident(axis)), ids: two() },
            Compute::Update { axis, .. } => ExprKind::Update { table: one(), axis: Some(ident(axis)), ids: two(), value: Box::new(read(2)) },
            Compute::Entry { .. } | Compute::Repeat { .. } => unreachable!("these are not kept as steps"),
        })
    }
}

/// The instructions that a model does not write with their name: with a sign, or `maximum(x, 0)`.
fn unnamed(name: &str, attrs: &[Attr], one: impl Fn() -> Box<Expr>, two: impl Fn() -> Box<Expr>) -> Option<ExprKind> {
    let number = || if let [Attr::Decimal(by)] = attrs { Some(Box::new(Expr::new(ExprKind::Number(*by)))) } else { None };
    let call = |name| Some(ExprKind::Call { function: ident(name), args: vec![*one(), *number()?], named: vec![] });
    Some(match name {
        "clamp_min" => call("maximum")?,
        "clamp_max" => call("minimum")?,
        "sub" => ExprKind::Sub(one(), two()),
        "div" => ExprKind::Div(one(), two()),
        "scale" => ExprKind::Mul(one(), number()?),
        "offset" => ExprKind::Add(one(), number()?),
        _ => return None,
    })
}

fn elem(e: &Elem) -> syntax::Elem {
    syntax::Elem { dtype: ident(e.dtype.name()), along: e.along.as_ref().map(|a| ident(a.as_str())) }
}

fn sizes(to: &[(String, Option<usize>)]) -> Vec<AxisSize> {
    to.iter().map(|(a, n)| AxisSize { axis: ident(a), size: *n }).collect()
}

/// `None` for what a call in a model cannot say.
fn named(a: &Attr) -> Option<NamedValue> {
    Some(match a {
        Attr::Axis(axis) => NamedValue::Axis(ident(axis.as_str())),
        Attr::NewAxis { name, size } => NamedValue::NewAxis { axis: ident(name.as_str()), size: *size },
        Attr::Decimal(d) => NamedValue::Decimal(*d),
        Attr::Number(n) => NamedValue::Decimal(Decimal::new(*n as f64)?),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use crate::expr::Exprs;
    use crate::expr::model::read;
    use crate::{same, Answer};
    use moonlet::ops::Instructions;
    use moonlet::System;
    use moonlet_logical::{flatten, File, Flat, Options};
    use test_case::test_case;

    fn flat(text: &str) -> Flat {
        flatten(&File::parse(text).unwrap_or_else(|e| panic!("{e:?}\n{text}")), Options::default()).unwrap_or_else(|e| panic!("{e:?}\n{text}")).0
    }

    const INPUTS: &str = "x : {t:4, h:4}, w : {h}, b : {t, h}";

    const TOP_K: &str = "op top_k x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over\n\n";

    /// What `fused`, which reads all three inputs, must compute for the result, or why it cannot be that.
    fn fused(body: &str, op: &str, reads: &str) -> Result<String, String> {
        let text = format!("topology
  level chip device
  level node = chip × 1  nvswitch bw=900

op fused {op}

program
  chip:ld1: load x ← ext → x : {{t:4, h:4}} f32 ^
  chip:ld2: load w ← ext → w : {{h:4}} f32 ^
  chip:ld3: load b ← ext → b : {{t:4, h:4}} f32 ^
  chip:f1: fused {reads} → y : {{t:4, h:4}} f32 ^  after(chip:ld1, chip:ld2, chip:ld3)
  return y
");
        let system = System::parse("s", &text).unwrap_or_else(|e| panic!("{e}"));
        match same(&flat(&format!("{TOP_K}f({INPUTS}):\n{body}")), "f", &system, &Instructions::standard(), &["fused"]) {
            Ok(Answer::Same(all)) => Ok(all.trusted[0].function.clone()),
            Ok(Answer::Different(d)) => Err(d.problem.message),
            Err(e) => Err(e.to_string()),
        }
    }

    const ALL: (&str, &str) = ("p{*}, q{*}, r{*} → {*}", "x[t, h], w[h], b[t, h]");

    #[test_case("  return x * w + b\n", "  return p * q + r\n"; "a line")]
    #[test_case("  return (x - w) * 0.5 / (b + 2) - 1\n", "  return (p - q) * 0.5 / (r + 2) + -1\n"; "signs and numbers")]
    #[test_case("  return maximum(minimum(x * w, 2), -1) + sqrt(maximum(b, x))\n", "  return maximum(minimum(p * q, 2), -1) + sqrt(maximum(r, p))\n"; "extremes and a root")]
    #[test_case("  return amax(x * w, over=h) * b\n", "  return amax(p * q, over=h) * r\n"; "a largest cell")]
    #[test_case("  v, i = topk(x * w, over=h, k=best:2)\n  return v *[best] v + b\n", "  v, i = topk(p * q, over=h, k=best:2)\n  return v *[best] v + r\n"; "the largest two")]
    #[test_case("  return sum(x * w, over=h) * b\n", "  return sum(p * q, over=h) * r\n"; "a sum")]
    #[test_case("  return outer(b[h=0], x[t=0]) + x * w\n", "  return outer(r[h=0], p[t=0]) + p * q\n"; "a product of all cells")]
    #[test_case("  return outer(x, rename(b, h -> k))[k=1] * w\n", "  return outer(p, rename(r, h -> k))[k=1] * q\n"; "a product of all cells that match along an axis")]
    #[test_case("  return x * w + outer(convert(position(t), to=f32), w) + b\n", "  return p * q + outer(convert(position(t), to=f32), q) + r\n"; "the numbers of an axis")]
    #[test_case("  return b + w * x\n", "  return r + q * p\n"; "in the order of the model")]
    #[test_case("  return x * (w + b)\n", "  return p * (q + r)\n"; "parentheses")]
    #[test_case("  s = silu(x * w)\n  return s * s + b\n", "  s = silu(p * q)\n  return s * s + r\n"; "a value that is read twice")]
    #[test_case("  return maximum(x * w, -inf) + minimum(b, inf)\n", "  return maximum(p * q, -inf) + minimum(r, inf)\n"; "infinite numbers")]
    #[test_case("  p = silu(x * w)\n  return p * p + b\n", "  p_ = silu(p * q)\n  return p_ * p_ + r\n"; "a name that is taken")]
    #[test_case("  return rmsnorm(x * w, over=h, eps=1e-6)\n", "  # the model does not need r for this\n  return rmsnorm(p * q, over=h, eps=1e-6)\n"; "a value that is not needed")]
    #[test_case("  u = unflatten(x * w, h -> a:2, c)\n  return flatten(rename(u, a -> d), d, c -> h) + b\n", "  return flatten(rename(unflatten(p * q, h -> a:2, c:2), a -> d), d, c -> h) + r\n"; "axes")]
    #[test_case("  return convert(convert(x * w, to=f64), to=f32) + b\n", "  return convert(convert(p * q, to=f64), to=f32) + r\n"; "element types")]
    #[test_case("  return x * w[h=1] + b\n", "  return p * q[h=1] + r\n"; "an entry")]
    #[test_case("  v, i = top_k(x * w, over=h, k=best:2)\n  return v *[best] v + b\n", "  v, i = top_k(p * q, over=h, k=best:2)\n  return v *[best] v + r\n"; "several results")]
    #[test_case("  u, v = cut(x * w, h -> a:1, c)\n  return join(v, silu(u), c, a -> h) + b\n", "  u, v = cut(p * q, h -> a:1, c:3)\n  return join(v, silu(u), c, a -> h) + r\n"; "parts and their join")]
    fn functions(body: &str, want: &str) {
        let function = fused(body, ALL.0, ALL.1).unwrap();
        assert_eq!(function, format!("fused(p, q, r):\n{want}"));
        // it can be read, and computes what the model computes
        let inputs = "p : {t:4, h:4}, q : {h}, r : {t, h}";
        let (model, again) = (format!("{TOP_K}g({INPUTS}):\n{body}\nf({inputs}):\n  return g(p, q, r)\n"), TOP_K.to_string() + &function.replace("fused(p, q, r)", &format!("f({inputs})")));
        let mut exprs = Exprs::default();
        let [a, b] = [&model, &again].map(|m| read(&mut exprs, &flat(m), "f").unwrap().returned);
        assert_eq!(a, b);
    }

    #[test_case("  return x * w + b\n", "p{*}, q{*} → {*}", "x[t, h], w[h]", "f of the model, but does not read b, from which this is computed"; "an input")]
    #[test_case("  return softmax(x * w, over=h) + b\n", "p{*}, q{*} → {*}", "x[t, h], b[t, h]", "but does not read w, from which this is computed"; "an input further back")]
    #[test_case("  return silu(x)\n", "p{*}, q{*} → {*}", "b[t, h], w[h]", "but reads nothing that this is computed from"; "nothing")]
    fn what_is_missing(body: &str, op: &str, reads: &str, want: &str) {
        let e = fused(body, op, reads).unwrap_err();
        assert!(e.ends_with(want), "{e}");
    }

    /// Both names are for the same value.
    #[test]
    fn a_value_twice() {
        assert_eq!(fused("  return x * x\n", "p{*}, q{*} → {*}", "x[t, h], x[t, h]").unwrap(), "fused(p, q):\n  # q is the same as p\n  return p * p\n");
    }
}
