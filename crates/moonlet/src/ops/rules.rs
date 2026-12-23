//! The results of an instruction, from the rules of its definition.

use super::{Attr, AttrKind, AxisRule, Elems, Op, OpDef, PartialInputs, REST};
use crate::rule::Rule;
use crate::types::{Axis, Operand, Size, Type};
use crate::verify::{Expected, State, Stored, Transfer};

/// The element type of the results.
pub(super) fn elem(which: Elems, op: &Op, made: &[&Type], t: &mut Transfer) -> Stored {
    let computes = match which {
        Elems::Written => return Stored::Any,
        Elems::Kept => {
            let mut elem = made[0].elem.clone();
            if let [Attr::Renaming { from, to, .. }] = op.attrs() {
                elem.along.iter_mut().filter(|a| *a == from).for_each(|a| *a = to.clone());
            }
            return Stored::As(elem);
        }
        Elems::Regrouped => return super::regroup::elem(op, made[0], t),
        Elems::Computed => made.len(),
        Elems::Before(k) => k,
    };
    let mut adds = op.operands().iter().zip(made).take(computes).filter(|(_, m)| m.elem.dtype.adds());
    let Some((x, first)) = adds.next() else { return Stored::Adds };
    if let Some((y, other)) = adds.find(|(_, m)| m.elem != first.elem) {
        t.bad(Rule::DT5, format!("the operands must have one element type, but {} is {} and {} is {}; convert one of them before", x.value, first.elem, y.value, other.elem));
        return Stored::Any;
    }
    Stored::As(first.elem.clone())
}

/// The results that the definition demands for inputs of the types `made`.
pub(super) fn infer(def: &OpDef, c: &Op, made: &[&Type], t: &mut Transfer) -> Option<Expected> {
    let mut all = by_rules(def, c, made, t)?.into_iter();
    let first = all.next()?;
    t.more = all.collect();
    Some(Expected::Exact(first))
}

fn by_rules(def: &OpDef, c: &Op, made: &[&Type], t: &mut Transfer) -> Option<Vec<State>> {
    let rule = def.broken.0;
    let read = |t: &mut Transfer, (x, m): (&Operand, &&Type)| if def.partial == PartialInputs::Refused { t.whole(x, m) } else { t.read(x, m) };
    // all operands are looked at, also if the first one is wrong
    let inputs: Vec<Option<State>> = c.operands.iter().zip(made).map(|x| read(t, x)).collect();
    let inputs: Vec<State> = inputs.into_iter().collect::<Option<_>>()?;
    let mut partial = match (def.partial, &inputs[..]) {
        (PartialInputs::Multiplied, [a, b]) => t.products(a, b, rule),
        (PartialInputs::Added, [a, b]) => Some(t.sums(a, b, rule)?),
        _ => {
            for (i, a) in inputs.iter().enumerate() {
                inputs[i + 1..].iter().for_each(|b| t.match_axes(a, b, rule));
            }
            Some(vec![])
        }
    };
    let mut add = |axis: &Axis| {
        if let Some(p) = &mut partial {
            p.extend(axis.split.iter().filter(|d| !p.contains(d)).cloned().collect::<Vec<_>>());
        }
    };
    let show = || inputs.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ");

    for (at, (d, _)) in def.syntax.attrs.iter().zip(&c.attrs).enumerate().filter(|(_, (d, _))| matches!(d.kind, AttrKind::Axis | AttrKind::Axes)) {
        let having: Vec<bool> = def.operands.iter().map(|o| o.pattern.has(d.key)).collect();
        for n in c.axes(d.key).expect("the kind is that of axes") {
            if def.syntax.attrs[..at].iter().any(|e| c.axes(e.key).is_ok_and(|ns| ns.contains(n))) {
                t.bad(rule, format!("two attributes name the axis {n}: {c}"));
                return None;
            }
            if let Some((_, s)) = having.iter().zip(&inputs).find(|(h, s)| !**h && s.axis(n).is_some()) {
                t.bad(rule, format!("{} axis {n} must not be in an operand that the definition gives no {}: {s}", d.key, d.key));
                return None;
            }
            let of: Vec<_> = having.iter().zip(&inputs).filter(|(h, _)| **h).map(|(_, s)| s).collect();
            let whole = def.rule_of(d.key) == AxisRule::Whole;
            if of.iter().any(|s| s.axis(n).is_none()) {
                match (&of[..], whole) {
                    ([s], true) => t.bad(rule, format!("axis {n} must exist and be neither split nor padded: {s}")),
                    ([s], false) => t.bad(rule, format!("{} axis {n} must be in the input: {s}", d.key)),
                    (all, _) => t.bad(rule, format!("{} axis {n} must be in {} inputs: {}", d.key, if all.len() == 2 { "both" } else { "all" }, show())),
                }
                if whole && def.replaced(d.key).is_none() {
                    continue;
                }
                return None;
            }
            // inputs that split it differently are reported above, so the first one says how it is split
            for (k, (s, a)) in of.iter().filter_map(|s| Some((s, s.axis(n)?))).enumerate() {
                match def.rule_of(d.key) {
                    AxisRule::Whole if !a.is_whole() => t.bad(rule, format!("axis {n} must exist and be neither split nor padded: {s}")),
                    AxisRule::Sum if k == 0 => add(a),
                    _ => {}
                }
            }
        }
    }
    for (o, s) in def.operands.iter().zip(&inputs) {
        for a in s.axes.iter().filter(|a| c.key_of(&a.name) == REST) {
            match def.rule_of(REST) {
                _ if !o.pattern.rest => t.bad(rule, format!("the definition of {} allows no axis {} in {}: {s}", def.syntax.name, a.name, o.name)),
                AxisRule::Whole if !a.is_whole() => t.bad(rule, format!("{} works only if no axis is split or padded: {s}", def.syntax.name)),
                AxisRule::Sum => add(a),
                _ => {}
            }
        }
    }

    let mut rest = inputs.iter();
    let mut whole = rest.next()?.clone();
    for s in rest {
        whole.owner = t.owners(&whole, s);
        whole.axes = append(whole.axes, s.axes.clone());
    }
    whole.partial = partial?;
    let new = |key: &'static str| c.new_axis(key).expect("the kind is that of a new axis");
    for a in &whole.axes {
        let Some((name, size)) = def.replaced(c.key_of(&a.name)).map(new) else { continue };
        if whole.axis(name).is_some() {
            t.bad(rule, format!("the new axis must have another name than the axes of the input, found {name}: {}", show()));
            return None;
        }
        if matches!(a.size, Size::Exact(n) if size > n) {
            t.bad(rule, format!("the new axis {name}:{size} must not be longer than {a}"));
        }
        if a.size.bound().is_some() {
            t.bad(rule, format!("the new axis {name}:{size} could be longer than {a}, whose size is known only when the program starts"));
        }
    }
    let results = def.results.iter().map(|r| {
        let axis = |a: &Axis| {
            let key = c.key_of(&a.name);
            if r.has(key) {
                return Some(a.clone());
            }
            let (name, size) = def.replaced(key).filter(|k| r.has(k)).map(new)?;
            Some(Axis { name: name.clone(), size: Size::Exact(size), split: vec![] })
        };
        State { axes: whole.axes.iter().filter_map(axis).collect(), elem: Stored::Any, partial: whole.partial.clone(), owner: whole.owner.clone() }
    });
    Some(results.collect())
}

/// The axes of `a`, then those only in `b`.
pub(super) fn append(mut a: Vec<Axis>, b: Vec<Axis>) -> Vec<Axis> {
    for x in b {
        if a.iter().all(|y| y.name != x.name) {
            a.push(x);
        }
    }
    a
}
