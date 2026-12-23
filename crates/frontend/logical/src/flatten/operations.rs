//! Calls of operations. What one takes and gives is asked of its definition, with the function that the verifier uses.

use super::{Checker, Reported, Res, Scope, Tensor, Val, Work};
use crate::flat::Compute;
use crate::ops;
use crate::problem::{shape, some, Problem};
use crate::syntax::{Expr, Ident, Named, NamedValue, Pos};
use moonlet::ops::AttrKind;
use moonlet::verify::{transfer, Expected, Rule, Stored};
use moonlet::{near, Attr, Axis, Name, Op, OpDef, Operand, OperandAxis, Placement, Size, Type, ValueName};
use std::sync::Arc;

/// The largest whole number below which a decimal has all others too.
const WHOLE: f64 = 9007199254740992.0;

/// The name of an axis in the IR.
fn axis(a: &str) -> Name {
    Name::new(a).expect("the names of axes are names in the IR too")
}

/// `the value is {t, h}`, or all of them.
fn values(all: &[Tensor]) -> String {
    let each: Vec<String> = all.iter().map(|t| shape(&t.axes)).collect();
    if let [one] = &each[..] { format!("The value is {one}") } else { format!("The values are {}", each.join(", ")) }
}

impl<'a> Checker<'a> {
    /// There is neither a function nor an operation with this name.
    pub(super) fn no_operation(&mut self, name: &Ident, sc: &Scope) -> Reported {
        let message = format!("there is no function or operation {name}");
        if let Some(line) = ops::line(name.as_str()) {
            return self.report(Problem::error(name.pos, message).help(format!("add the line: op {line}")), &sc.calls);
        }
        let operations: Vec<&str> = self.operations.keys().copied().collect();
        let all: Vec<&str> = self.functions.keys().copied().chain(operations.iter().copied()).collect();
        if near(name.as_str(), all.iter().copied()).is_none() {
            let help = format!("the operations are {}. An op line defines another one", some(operations.into_iter()));
            return self.report(Problem::error(name.pos, message).help(help), &sc.calls);
        }
        self.unknown(&sc.calls, name.pos, message, name.as_str(), all.into_iter())
    }

    pub(super) fn operation(&mut self, name: &Ident, def: Arc<OpDef>, args: &[Expr], named: &[Named], w: &mut Work) -> Res<Vec<Val>> {
        let sc = w.scope;
        let takes = def.operands().count();
        if args.len() != takes {
            let takes = if takes == 1 { "one value".to_string() } else { format!("{takes} values") };
            return Err(self.fail(sc, name.pos, format!("{name} takes {takes}, but gets {}. It is called as {}", args.len(), ops::usage(&def))));
        }
        let read = args.iter().map(|a| self.one(a, w)).collect::<Res<Vec<Tensor>>>()?;
        let attrs = self.attributes(name, &def, &read, named, sc)?;
        let made = self.results(name.pos, &def, &read, &attrs, sc)?;
        let ids = read.iter().map(|t| t.id).collect();
        self.make_all(w, name.as_str(), name.pos, made, ids, move |_, r| Compute::Op { def: def.clone(), inputs: r.to_vec(), attrs: attrs.clone() })
    }

    /// What the call says by name, in the order of the definition.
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
                        return Err(self.fail(sc, new.pos, format!("the value has an axis {here} already: {}", shape(&t.axes))));
                    }
                    Attr::NewAxis { name: axis(&here), size: *size }
                }
                (Some(AttrKind::Decimal), NamedValue::Decimal(d)) => Attr::Decimal(*d),
                (Some(AttrKind::Number), NamedValue::Decimal(d)) if d.get().fract() == 0.0 && d.get() < WHOLE => Attr::Number(d.get() as u64),
                (Some(AttrKind::Number), v) => {
                    let v = if let NamedValue::Decimal(d) = v { d.to_string() } else { n.axis().map(|a| a.to_string()).unwrap_or_default() };
                    return Err(self.fail(sc, n.name.pos, format!("{} has to be a whole number that is at least 0, such as 2, not {v}", n.name)));
                }
                (Some(AttrKind::Decimal), NamedValue::Axis(a)) => {
                    return Err(self.fail(sc, a.pos, format!("{} has to be a number that is at least 0, such as 1e-5, not {a}", n.name)));
                }
                _ => return Err(self.fail(sc, n.name.pos, format!("{name} does not take {n}. It is called as {}", ops::usage(def)))),
            };
            found[at.expect("it has a kind")] = Some(attr);
        }
        let usual = |(attr, (key, _)): (Option<Attr>, &(&str, AttrKind))| attr.or_else(|| ops::usual(def.name(), key).map(Attr::Decimal));
        found.into_iter().zip(&keys).map(usual).collect::<Option<Vec<_>>>().ok_or_else(|| {
            let p = Problem::error(name.pos, format!("{name} needs more: {}. {}", ops::usage(def), values(read)));
            self.report(p, &sc.calls)
        })
    }

    /// What the definition says of the results, if one device has all of every value.
    fn results(&mut self, pos: Pos, def: &Arc<OpDef>, read: &[Tensor], attrs: &[Attr], sc: &Scope) -> Res<Vec<super::Made>> {
        // what a standard operation says about sizes, such as an odd one, the compiler says too, and with the placement
        let sizes = !ops::standard().contains_key(def.name());
        let types: Vec<Type> = read.iter().map(|t| self.whole_type(t, sizes)).collect();
        let operand = |(name, t): (&Name, &Type)| Operand {
            value: ValueName { base: name.clone(), layer: None, suffix: vec![] },
            axes: t.axes.iter().map(|a| OperandAxis { name: a.name.clone(), split: vec![] }).collect(),
        };
        let op = Op::of(def.clone().into(), def.operands().zip(&types).map(operand).collect(), attrs.to_vec()).map_err(|e| self.fail(sc, pos, e.to_string()))?;
        let done = transfer(&op, &types.iter().collect::<Vec<_>>());
        if let Some(r) = done.broken.into_iter().next() {
            // a function that is looked at by itself can be meant for other element types
            return Err(if self.assumed && r.rule == Rule::DT5 { Reported } else { self.fail(sc, pos, format!("{}: {}", def.name(), r.detail)) });
        }
        let Some(Expected::Exact(first)) = done.expected else {
            return Err(self.fail(sc, pos, format!("the definition of {} does not say what its result is", def.name())));
        };
        let mut made = vec![];
        for s in [first].into_iter().chain(done.more) {
            let elem = if let Stored::As(e) = s.elem { e } else { self.computed(sc, pos, &read.iter().collect::<Vec<_>>())? };
            made.push((s.axes.iter().map(|a| a.name.to_string()).collect(), elem));
        }
        Ok(made)
    }

    /// The type of a value in the IR if nothing is divided, with the sizes that are known or without them.
    fn whole_type(&self, t: &Tensor, sizes: bool) -> Type {
        // whether an operation can work on an axis with an upper bound is for the compiler to say
        let size = |a: &String| self.sizes.get(a).filter(|_| sizes).map_or(Size::Unknown, |n| Size::Exact(*n));
        let axes = t.axes.iter().map(|a| Axis { name: axis(a), size: size(a), split: vec![] }).collect();
        Type { axes, elem: t.stored().clone(), placement: Placement::Full, owner: vec![], memory: None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flatten::tests::{checker, input, ok, read};
    use crate::flatten::Body;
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
