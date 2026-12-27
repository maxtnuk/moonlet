//! What an operation takes and gives is asked of its definition, with the function that the verifier uses.

use super::body::{Scope, Work};
use super::numbers::INFINITY;
use super::value::{Made, Tensor, Val};
use super::{Checker, Reported, Res};
use crate::error::{shape, some, Problem};
use crate::flat::Compute;
use crate::ops;
use crate::syntax::signs::signed;
use crate::syntax::{Expr, ExprKind, Ident, Named, NamedValue, Pos};
use moonlet::ops::{AttrKind, Instructions};
use moonlet::verify::{Rule, Stored};
use moonlet::{codes, nearest, Attr, Axis, Decimal, Name, OpDef, Placement, Size, Type};
use std::sync::Arc;

/// 2^53: a decimal can be every whole number up to here, and not every larger one.
const WHOLE: f64 = 9007199254740992.0;

fn axis(a: &str) -> Name {
    Name::new(a).expect("the names of axes are names in the IR too")
}

/// `The value is {t, h}`, or `The values are {t, h}, {h}`.
fn values(all: &[Tensor]) -> String {
    let each: Vec<String> = all.iter().map(|t| shape(&t.axes)).collect();
    if let [one] = &each[..] { format!("The value is `{one}`") } else { format!("The values are {}", codes(each)) }
}

impl<'a> Checker<'a> {
    pub(super) fn no_operation(&mut self, name: &Ident, args: &[Expr], named: &[Named], sc: &Scope) -> Reported {
        let message = format!("there is no function or operation `{name}`");
        // before a search for a name like it, which would find another computation: `cos` for `dot`
        if let Some(help) = signed(name.as_str(), args, named) {
            return self.report(Problem::error(name.pos, message).help(help), &sc.calls);
        }
        if let Some(line) = ops::line(name.as_str()) {
            return self.report(Problem::error(name.pos, message).help(format!("add the line: `op {line}`")), &sc.calls);
        }
        if let Some(f) = ops::formula(name.as_str()) {
            let problem = Problem::error(name.pos, message).help(format!("write a function `{name}(x):` with the line `return {}`", f.is));
            return self.report(f.only.into_iter().fold(problem, Problem::help), &sc.calls);
        }
        let example = match (args, named) {
            ([_], []) => format!(", such as `op {name} x{{*}} -> {{*}}`,"),
            ([_], [n]) if n.name.as_str() == "over" => format!(", such as `op {name} x{{*, over}} -> {{*, over}} whole over`,"),
            _ => String::new(),
        };
        let own = ["write it as a function, with a formula of the operations that there are".to_string(), format!("an `op` line{example} is only for what a device program of yours computes")];
        if ops::is_another(name.as_str()) {
            return self.report(own.into_iter().fold(Problem::error(name.pos, message), Problem::help), &sc.calls);
        }
        let mut operations: Vec<&str> = self.operations.keys().copied().chain(["outer", "position"]).collect();
        operations.sort_unstable();
        let all: Vec<&str> = self.functions.keys().copied().chain(operations.iter().copied()).collect();
        let problem = Problem::error(name.pos, message);
        // two other letters make `sum` of `bmm`
        let most = if name.as_str().len() > 5 { 2 } else { 1 };
        let problem = match nearest(name.as_str(), all.into_iter(), most) {
            Some(like) => problem.help(format!("did you mean `{like}`?")),
            None => problem.help(format!("the operations are {}", some(operations.into_iter()))),
        };
        // no op line can define what a plan has already
        let own = own.into_iter().filter(|_| Instructions::standard().find(name.as_str()).is_none());
        self.report(own.fold(problem, Problem::help), &sc.calls)
    }

    pub(super) fn operation(&mut self, name: &Ident, def: Arc<OpDef>, args: &[Expr], named: &[Named], w: &mut Work) -> Res<Vec<Val>> {
        let sc = w.scope;
        let takes = def.operands().count();
        if args.len() != takes {
            let takes = if takes == 1 { "one value".to_string() } else { format!("{takes} values") };
            return Err(self.fail(sc, name.pos, format!("`{name}` takes {takes}, but gets {}. It is called as `{}`", args.len(), ops::usage(&def))));
        }
        let read = args.iter().map(|a| self.one(a, w)).collect::<Res<Vec<Tensor>>>()?;
        if let [x, y] = &read[..]
            && self.is_extreme(name)
            && let Some(p) = x.apart(y, name.as_str(), name.pos)
        {
            return Err(self.report(p, &sc.calls));
        }
        let attrs = self.attributes(name, &def, &read, named, sc)?;
        let made = self.results(name.pos, &def, &read, &attrs, sc)?;
        let ids = read.iter().map(|t| t.id).collect();
        self.make_all(w, name.as_str(), name.pos, made, ids, move |_, r| Compute::Op { def: def.clone(), inputs: r.to_vec(), attrs: attrs.clone() })
    }

    /// `which` has no definition, and the file can have a function with this name.
    pub(super) fn built_in(&self, name: &Ident, which: &str) -> bool {
        name.as_str() == which && !self.functions.contains_key(which) && !self.operations.contains_key(which)
    }

    /// `position(tok)`: the number of each entry of an axis, from 0. The name in brackets is that of an axis, as in `size(tok)`.
    pub(super) fn position(&mut self, name: &Ident, args: &[Expr], named: &[Named], w: &mut Work) -> Res<Val> {
        let sc = w.scope;
        let ([Expr { kind: ExprKind::Path(p), .. }], []) = (args, named) else {
            return Err(self.fail(sc, name.pos, "`position` takes the name of an axis and nothing else. It is called as `position(<axis>)`"));
        };
        let [a] = &p[..] else { return Err(self.fail(sc, p[0].pos, "`position` takes the name of an axis")) };
        let axis = sc.axis(a);
        if !self.sizes.contains_key(&axis) && !self.bounds.contains_key(&axis) {
            let problem = Problem::error(a.pos, format!("the size of `{axis}` is not known here"));
            return Err(self.report(problem.help(format!("write `dim {axis}:<number>`, if it is an axis")), &sc.calls));
        }
        self.make(w, "position", name.pos, (vec![axis.clone()], moonlet::dtype::i32()), vec![], move |_, _| Compute::Position { axis: axis.clone() })
    }

    /// `outer(a, b)`: each cell of `a` with each of `b` that matches it along the axes that both have. It has a name of its own, because `*` for this is mostly a forgotten axis.
    pub(super) fn outer(&mut self, name: &Ident, args: &[Expr], named: &[Named], w: &mut Work) -> Res<Val> {
        let sc = w.scope;
        let ([a, b], []) = (args, named) else {
            return Err(self.fail(sc, name.pos, "`outer` takes two values and nothing else. It is called as `outer(a, b)`"));
        };
        let (x, y) = (self.one(a, w)?, self.one(b, w)?);
        let elem = self.computed(sc, name.pos, &[&x, &y])?;
        self.make(w, "outer", name.pos, (x.all_axes(&y), elem), vec![x.id, y.id], |_, r| Compute::Outer(r[0].clone(), r[1].clone()))
    }

    /// All attributes of the operation, in the order of its definition.
    fn attributes(&mut self, name: &Ident, def: &OpDef, read: &[Tensor], named: &[Named], sc: &Scope) -> Res<Vec<Attr>> {
        let keys: Vec<(&str, AttrKind)> = def.attributes().collect();
        let mut found: Vec<Option<Attr>> = vec![None; keys.len()];
        for n in named {
            let at = keys.iter().position(|(k, _)| *k == n.name.as_str()).filter(|k| found[*k].is_none());
            let attr = match (at.map(|k| keys[k].1), &n.value) {
                (Some(kind @ (AttrKind::Axis | AttrKind::Axes)), NamedValue::Axis(a)) => {
                    let here = sc.axis(a);
                    if let Some((_, t)) = read.iter().enumerate().find(|(k, t)| def.has_axis(*k, n.name.as_str()) && !t.axes.contains(&here)) {
                        return Err(self.no_axis(sc, a, "the value", &t.axes));
                    }
                    if kind == AttrKind::Axis { Attr::Axis(axis(&here)) } else { Attr::Axes(vec![axis(&here)]) }
                }
                (Some(AttrKind::NewAxis), NamedValue::NewAxis { axis: new, size }) => {
                    let here = sc.axis(new);
                    self.size(new, &here, *size)?;
                    if let Some(t) = read.iter().find(|t| t.axes.contains(&here)) {
                        return Err(self.fail(sc, new.pos, format!("the value has an axis `{here}` already: `{}`", shape(&t.axes))));
                    }
                    Attr::NewAxis { name: axis(&here), size: *size }
                }
                (Some(AttrKind::Decimal), NamedValue::Decimal(d)) => Attr::Decimal(self.decimal(sc, def, n, *d)?),
                (Some(AttrKind::Decimal), NamedValue::Axis(a)) if a.as_str() == INFINITY && n.name.as_str() != "eps" => {
                    Attr::Decimal(self.decimal(sc, def, n, Decimal::new(f64::INFINITY).expect("a number"))?)
                }
                (Some(AttrKind::Number), NamedValue::Decimal(d)) if d.get().fract() == 0.0 && d.get() < WHOLE => Attr::Number(d.get() as u64),
                (Some(AttrKind::Number), v) => {
                    let v = if let NamedValue::Decimal(d) = v { d.to_string() } else { n.axis().map(|a| a.to_string()).unwrap_or_default() };
                    return Err(self.fail(sc, n.name.pos, format!("`{}` has to be a whole number that is at least 0, such as 2, not `{v}`", n.name)));
                }
                (Some(AttrKind::Decimal), NamedValue::Axis(a)) => {
                    return Err(self.fail(sc, a.pos, format!("`{}` has to be a number{}, such as 1e-5, not `{a}`", n.name, if n.name.as_str() == "eps" { " that is at least 0" } else { "" })));
                }
                _ => return Err(self.fail(sc, n.name.pos, format!("`{name}` does not take `{n}`. It is called as `{}`", ops::usage(def)))),
            };
            found[at.expect("it has a kind")] = Some(attr);
        }
        let usual = |(attr, (key, _)): (Option<Attr>, &(&str, AttrKind))| attr.or_else(|| ops::usual(def.name(), key).map(Attr::Decimal));
        found.into_iter().zip(&keys).map(usual).collect::<Option<Vec<_>>>().ok_or_else(|| {
            let p = Problem::error(name.pos, format!("`{name}` needs more: `{}`. {}", ops::usage(def), values(read)));
            self.report(p, &sc.calls)
        })
    }

    fn decimal(&mut self, sc: &Scope, def: &OpDef, named: &Named, n: Decimal) -> Res<Decimal> {
        if def.takes(n) { Ok(n) } else { Err(self.fail(sc, named.name.pos, format!("`{}` has to be finite, because the `op` line of `{}` says `linear`", named.name, def.name()))) }
    }

    /// The axes and element types of the results, as if one device had all of every value.
    fn results(&mut self, pos: Pos, def: &Arc<OpDef>, read: &[Tensor], attrs: &[Attr], sc: &Scope) -> Res<Vec<Made>> {
        // what a standard operation says about sizes, such as an odd one, the compiler says too, and with the placement
        let sizes = !ops::standard().contains_key(def.name());
        let types: Vec<Type> = read.iter().map(|t| self.whole_type(t, sizes)).collect();
        let done = ops::results(def, &types, attrs.to_vec()).map_err(|(rule, message)| {
            // a function that is looked at by itself can be meant for other element types
            if self.assumed && rule == Some(Rule::DT5) { Reported } else { self.fail(sc, pos, message) }
        })?;
        let mut made = vec![];
        for s in done {
            let elem = if let Stored::As(e) = s.elem { e } else { self.computed(sc, pos, &read.iter().collect::<Vec<_>>())? };
            made.push((s.axes.iter().map(|a| a.name.to_string()).collect(), elem));
        }
        Ok(made)
    }

    /// The type in the IR of a value that is not divided. Without `sizes`, no size is said.
    fn whole_type(&self, t: &Tensor, sizes: bool) -> Type {
        // whether an operation can work on an axis with an upper bound is for the compiler to say
        let size = |a: &String| self.sizes.get(a).filter(|_| sizes).map_or(Size::Unknown, |n| Size::Exact(*n));
        let axes = t.axes.iter().map(|a| Axis { name: axis(a), size: size(a), split: vec![] }).collect();
        Type { axes, elem: t.stored().clone(), placement: Placement::Full(vec![]), owner: vec![], memory: None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flatten::tests::{checker, input, ok, read};
    use crate::flatten::body::Body;
    use moonlet::Decimal;
    use test_case::test_case;

    /// Beyond 2^53 a decimal is not every whole number, so the one that was written could be another.
    #[test_case(0.0 => Some("0".to_string()); "zero")]
    #[test_case(9007199254740991.0 => Some("9007199254740991".to_string()); "the largest")]
    #[test_case(WHOLE => None; "too large")]
    #[test_case(2.5 => None; "a part")]
    fn whole_numbers(n: f64) -> Option<String> {
        let file = read("dim a:4\n");
        let mut c = checker(&file);
        let name = |n| Ident::new(n).unwrap();
        let def = OpDef::read_ascii("clip x{*} n=number -> {*}", &moonlet::ops::known()).unwrap();
        let named = [Named { name: name("n"), value: NamedValue::Decimal(Decimal::new(n).unwrap()) }];
        let sc = c.scope("f");
        c.attributes(&name("clip"), &def, &[input(&mut Body::default(), "x", &["a"])], &named, &sc).ok().map(|a| a[0].to_string())
    }

    /// The axis is that of the call, a value can have the same name, and the text can be read again.
    #[test]
    fn numbers_of_an_axis() {
        let text = "dim t:8, h:4, b: ..6\n\ng(x):\n  return x * convert(position(k), to=f32)\n\nf(t : {t, h} f32, y : {b} f32):\n  return g(t, k=h) + g(t, k=t) + outer(convert(position(b), to=f32), t) *[b] y\n";
        let flat = |text: &str| crate::flatten(&read(text), crate::Options::default()).unwrap().0.to_string();
        let made = flat(text);
        for line in ["position(h)", "position(t)", "position(b)"] {
            assert!(made.contains(line), "{made}");
        }
        assert_eq!(flat(&made), made);
    }

    /// The axes of the first value, then the others of the second one.
    #[test_case("x : {t}", "w : {h}" => "{t, h}"; "no common axis")]
    #[test_case("x : {t, h}", "w : {t, k}" => "{t, h, k}"; "matching along one")]
    #[test_case("x : {h, t, l}", "w : {k, l, t}" => "{h, t, l, k}"; "matching along two in another order")]
    #[test_case("x : {t}", "w : {h, t}" => "{t, h}"; "one has all axes of the other")]
    #[test_case("x : {t, h}", "w : {h, t}" => "{t, h}"; "the same axes")]
    fn axes_of_all_cells(x: &str, w: &str) -> String {
        let f = crate::flatten(&read(&format!("dim t:8, h:4, k:3, l:2\n\nf({x}, {w}):\n  return outer(x, w)\n")), crate::Options::default()).unwrap().0;
        let made = &f.functions[0].steps[0].outputs[0];
        format!("{{{}}}", made.axes.iter().map(|a| a.0.as_str()).collect::<Vec<_>>().join(", "))
    }

    /// The order is that of the definition, and what is not said has its usual value.
    #[test]
    fn attributes_in_order() {
        let file = read("dim a:4, b:2\n");
        let mut c = checker(&file);
        let name = |n| Ident::new(n).unwrap();
        let def = ops::standard()["rmsnorm"].clone();
        let x = [input(&mut Body::default(), "x", &["a", "b"])];
        let over = Named { name: Ident::read("over", 0), value: NamedValue::Axis(name("b")) };
        let eps = Named { name: name("eps"), value: NamedValue::Decimal(Decimal::new(0.5).unwrap()) };
        let sc = c.scope("f");
        let mut said = |named: &[Named]| ok(c.attributes(&name("rmsnorm"), &def, &x, named, &sc)).iter().map(|a| a.to_string()).collect::<Vec<_>>();
        assert_eq!(said(&[eps, over.clone()]), ["b", "0.5"]);
        assert_eq!(said(&[over]), ["b", "1e-5"]);
    }
}
