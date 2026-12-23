//! Calls and repeats.

use super::{leaves, led, map, Callee, Checker, Claim, Repeat, Reported, Res, Scope, Tensor, Val, Wish, Work, MAX_CALLS};
use crate::ops;
use crate::flat::Compute;
use moonlet::near;
use crate::problem::{shape, some, Problem};
use crate::syntax::{Expr, Function, Ident, Named, NamedValue, Pos, StatementKind};
use moonlet::dtype;
use std::collections::HashMap;
use std::rc::Rc;

impl<'a> Checker<'a> {
    pub(super) fn call(&mut self, name: &'a Ident, args: &'a [Expr], named: &[Named], w: &mut Work) -> Res<Vec<Val>> {
        let sc = w.scope;
        if let Some(g) = self.functions.get(name.as_str()).copied() {
            self.can_call(g, name.pos, args.len(), sc)?;
            let args = self.arguments(args, w)?;
            let callee = self.bind(g, name.pos, named, sc)?;
            let base = format!("{}{name}", sc.prefix);
            let n = w.body.prefixes.entry(base.clone()).and_modify(|n| *n += 1).or_insert(1);
            let base = if *n == 1 { base } else { format!("{base}_{n}") };
            let wish = w.wish.take().or(Some(Wish { name: base.clone(), claim: Claim::Called }));
            let inner = self.inside(&callee, args, base + "_", sc)?;
            return self.body(g, w.body, inner, wish);
        }
        let Some(op) = ops::find(name.as_str()) else {
            let all: Vec<&str> = self.functions.keys().copied().chain(ops::all().iter().map(|o| o.name)).collect();
            let message = format!("there is no function or operation {name}");
            if near(name.as_str(), all.iter().copied()).is_none() {
                let p = Problem::error(name.pos, message).help(format!("the operations are {}", some(ops::all().iter().map(|o| o.name))));
                return Err(self.report(p, &sc.calls));
            }
            return Err(self.unknown(&sc.calls, name.pos, message, name.as_str(), all.into_iter()));
        };
        let [arg] = args else {
            return Err(self.fail(sc, name.pos, format!("{name} takes one value, but gets {}. It is called as {}", args.len(), op.usage())));
        };
        let t = self.one(arg, w)?;
        let (mut axis, mut new_axis, mut decimal) = (None, None, None);
        for n in named {
            let (is_axis, is_new) = (Some(n.name.as_str()) == op.axis, Some(n.name.as_str()) == op.new_axis);
            let is_decimal = op.decimal.is_some_and(|(k, _)| k == n.name.as_str());
            match &n.value {
                NamedValue::Axis(a) if is_axis && axis.is_none() => {
                    if !t.axes.contains(&sc.axis(a)) {
                        return Err(self.no_axis(sc, a, "the value", &t.axes));
                    }
                    axis = Some(sc.axis(a));
                }
                NamedValue::NewAxis { axis: new, size } if is_new && new_axis.is_none() => {
                    let a = sc.axis(new);
                    self.size(new, &a, *size)?;
                    new_axis = Some((a, *size, new.pos));
                }
                NamedValue::Decimal(d) if is_decimal && decimal.is_none() => decimal = Some(*d),
                NamedValue::Axis(a) if is_decimal => {
                    return Err(self.fail(sc, a.pos, format!("{} has to be a number that is at least 0, such as 1e-5, not {a}", n.name)));
                }
                _ => return Err(self.fail(sc, n.name.pos, format!("{name} does not take {n}. It is called as {}", op.usage()))),
            }
        }
        if axis.is_some() != op.axis.is_some() || new_axis.is_some() != op.new_axis.is_some() {
            let p = Problem::error(name.pos, format!("{name} needs more: {}. The value is {}", op.usage(), shape(&t.axes)));
            return Err(self.report(p, &sc.calls));
        }
        let mut axes = t.axes.clone();
        if let (Some(a), Some((new, _, pos))) = (&axis, &new_axis) {
            if t.axes.contains(new) {
                return Err(self.fail(sc, *pos, format!("the value has an axis {new} already: {}", shape(&t.axes))));
            }
            axes.iter_mut().filter(|x| *x == a).for_each(|x| x.clone_from(new));
        }
        let new_axis = new_axis.map(|(a, n, _)| (a, n));
        let decimal = op.decimal.map(|(k, usual)| (k.to_string(), decimal.unwrap_or(usual)));
        let elem = self.computed(sc, name.pos, &[&t])?;
        let mut made = vec![(axes, elem); op.results];
        made.last_mut().into_iter().filter(|_| op.positions).for_each(|m| m.1 = dtype::i32());
        let name_ = name.to_string();
        self.make_all(w, name.as_str(), name.pos, made, vec![t.id], move |_, r| Compute::Op { name: name_.clone(), input: r[0].clone(), axis: axis.clone(), new_axis: new_axis.clone(), decimal: decimal.clone() })
    }

    /// Checks a call before its arguments are looked at.
    fn can_call(&mut self, g: &Function, pos: Pos, given: usize, sc: &Scope) -> Res<()> {
        if sc.calls.iter().any(|c| c.0 == g.name.as_str()) {
            let path: Vec<&str> = sc.calls.iter().map(|c| c.0.as_str()).chain([g.name.as_str()]).collect();
            let p = Problem::error(pos, format!("a function calls itself: {}", path.join(" -> "))).help("use repeat for layers");
            return Err(self.report(p, &sc.calls));
        }
        if sc.calls.len() > MAX_CALLS {
            return Err(self.fail(sc, pos, format!("calls are nested more than {MAX_CALLS} deep")));
        }
        if g.inputs.len() != given {
            return Err(self.fail(sc, pos, format!("{} takes {} ({}), but gets {given}", g.name, g.inputs.len(), some(g.inputs.iter().map(|x| x.name.as_str())))));
        }
        Ok(())
    }

    /// The scope inside of a call.
    fn inside(&mut self, callee: &Callee, args: Vec<Val>, prefix: String, sc: &Scope) -> Res<Scope> {
        let (g, pos, axes) = (callee.function, callee.pos, callee.axes.clone());
        let mut calls = sc.calls.clone();
        calls.push((g.name.to_string(), pos));
        let led = led(&calls).collect();
        let mut inner = Scope { vars: HashMap::new(), prefix, line: String::new(), axes, calls, led, called: true, layers: sc.layers.clone() };
        for (x, v) in g.inputs.iter().zip(args) {
            if let Some(t) = &x.ty {
                let want = self.val(t, &inner, 0)?;
                self.fits(&want, &v, pos, &format!("the input {} of {}", x.name, g.name), sc)?;
            }
            inner.vars.insert(x.name.to_string(), v);
        }
        Ok(inner)
    }

    /// Calls a function for every layer.
    pub(super) fn repeat(&mut self, r: &Repeat, w: &mut Work) -> Res<Vec<Val>> {
        let Repeat { pos, function, layers, carried, rest, .. } = *r;
        let sc = w.scope;
        let Some(g) = self.functions.get(function.as_str()).copied() else {
            let all: Vec<&str> = self.functions.keys().copied().collect();
            return Err(self.unknown(&sc.calls, function.pos, format!("there is no function {function} to repeat"), function.as_str(), all.into_iter()));
        };
        self.can_call(g, function.pos, carried.len() + rest.len(), sc)?;
        let axis = sc.axis(&layers.axis);
        let (first_layer, to) = self.range(layers, sc)?;
        let callee = self.bind(g, function.pos, r.named, sc)?;
        let (cur, others) = (self.arguments(carried, w), self.arguments(rest, w));
        let (mut cur, others) = (cur?, others?);
        for (v, e) in cur.iter().zip(carried) {
            match v {
                Val::Tensor(t) if t.axes.contains(&axis) => return Err(self.fail(sc, e.pos, format!("a value that goes from layer to layer cannot have the axis {axis}: {}", shape(&t.axes)))),
                Val::Tensor(_) => {}
                Val::Unknown => return Err(Reported),
                _ => {
                    let p = Problem::error(e.pos, "only tensors go from layer to layer").help("write a ; before the first value that is the same for all layers");
                    return Err(self.report(p, &sc.calls));
                }
            }
        }
        let from = first_layer;
        for (v, e) in others.iter().zip(rest) {
            let mut all = vec![];
            leaves(v, "", &mut |_, t| all.push(t.clone()));
            all.iter().try_for_each(|t| self.can_divide(sc, e.pos, t, &axis))?;
        }
        // each layer needs its own entry of everything with this axis
        let mut plain = true;
        for (v, e) in others.iter().zip(rest) {
            let mut missing = None;
            leaves(v, "", &mut |_, t| {
                let part = t.parts.iter().find(|p| p.0 == axis).map(|p| p.1);
                missing = missing.or(part.filter(|p| from < p.0 || to > p.1));
                plain &= t.parts.is_empty() && (!t.axes.contains(&axis) || w.body.input_of.contains_key(&t.id));
            });
            if let Some((a, z)) = missing {
                return Err(self.fail(sc, e.pos, format!("this has only {axis} {a} to {z}, but the layers are {from} to {to}")));
            }
            if let Val::Stacked(first, all) = v {
                plain = false;
                if from < *first || to >= first + all.len() {
                    return Err(self.fail(sc, e.pos, format!("this has only the layers {first} to {}, but the layers are {from} to {to}", first + all.len() - 1)));
                }
            }
        }
        let returns = g.body.iter().find_map(|s| if let StatementKind::Return { values, .. } = &s.kind { Some(values.len()) } else { None });
        let full = self.sizes.get(&axis) == Some(&(to - from + 1));
        let keep = !self.options.unroll && !w.body.repeated && full && plain && cur.len() == 1 && returns == Some(1);
        if keep {
            return self.keep(r, &callee, to, &cur[0], &others, w);
        }
        let mut weights = 1;
        others.iter().for_each(|v| leaves(v, "", &mut |_, _| weights += 1));
        let (mut results, mut extra): (Vec<Val>, Vec<Vec<Val>>) = (vec![], vec![]);
        for l in from..=to {
            self.spend(weights, sc, pos)?;
            let mut args = cur.clone();
            for v in &others {
                args.push(match v {
                    Val::Stacked(first, all) => all[l - first].clone(),
                    v => map(v, "", &mut |_, t| if t.axes.contains(&axis) { self.entry(sc, w.body, t, &axis, l, pos) } else { Ok(t.clone()) })?,
                });
            }
            let prefix = format!("{}{function}_l{l}", sc.prefix);
            let n = w.body.prefixes.entry(prefix.clone()).and_modify(|n| *n += 1).or_insert(1);
            let prefix = if *n == 1 { prefix } else { format!("{prefix}_{n}") };
            let wish = Wish { name: prefix.clone(), claim: Claim::Called };
            let mut inner = self.inside(&callee, args, prefix + "_", sc)?;
            inner.layers.push((axis.clone(), l));
            let mut made = self.body(g, w.body, inner, Some(wish))?;
            if made.len() < cur.len() {
                return Err(self.fail(sc, pos, format!("{function} returns {}, but {} go from layer to layer", made.len(), cur.len())));
            }
            let more = made.split_off(cur.len());
            for (want, v) in cur.iter().zip(&made) {
                self.fits(want, v, pos, &format!("what {function} returns for the next layer"), sc)?;
            }
            extra.push(more);
            results.extend(made.first().cloned());
            cur = made;
        }
        if r.stacked {
            return Ok(vec![Val::Stacked(from, Rc::new(results))]);
        }
        for k in 0..extra[0].len() {
            cur.push(Val::Stacked(from, Rc::new(extra.iter().map(|v| v[k].clone()).collect())));
        }
        Ok(cur)
    }

    /// A repeated function that stays a function.
    fn keep(&mut self, r: &Repeat, callee: &Callee<'a>, last: usize, first: &Val, others: &[Val], w: &mut Work) -> Res<Vec<Val>> {
        let (pos, sc, g) = (r.pos, w.scope, callee.function);
        let axis = sc.axis(&r.layers.axis);
        let wish = w.wish.take().unwrap_or_else(|| Wish { name: format!("{}{}", sc.prefix, g.name), claim: Claim::Called });
        let Val::Tensor(first) = first else { return Err(Reported) };
        self.whole(sc, w.body, first, pos)?;
        let mut given = vec![];
        others.iter().for_each(|v| leaves(v, "", &mut |_, t| given.push(t.clone())));
        let one_layer = |v: &Val| map(v, "", &mut |_, t| Ok(Tensor { axes: t.axes.iter().filter(|a| **a != axis).cloned().collect(), ..t.clone() }));
        let mut args = vec![Val::Tensor(first.clone())];
        for v in others {
            args.push(one_layer(v)?);
        }
        // checks the types of the inputs
        let mut inner = self.inside(callee, args.clone(), String::new(), sc)?;
        (inner.called, inner.vars) = (false, HashMap::new());
        let (name, results, parts) = self.function(g, args, inner, true)?;
        // a repeat in `g` gives its layers single entries. These are inputs of their own, so they are given one by one
        let mut reads = vec![first.id];
        for (t, parts) in given.iter().zip(&parts[1..]) {
            for part in parts {
                reads.push(match part {
                    None => {
                        self.whole(sc, w.body, t, pos)?;
                        t.id
                    }
                    Some((axis, n)) => self.entry(sc, w.body, t, axis, *n, pos)?.id,
                });
            }
        }
        let result = Val::Tensor(results.into_iter().next().ok_or(Reported)?);
        self.fits(&Val::Tensor(first.clone()), &result, pos, &format!("what {} returns for the next layer", g.name), sc)?;
        let all_axes: Vec<String> = std::iter::once(axis.clone()).chain(first.axes.iter().cloned()).collect();
        w.wish = Some(if r.stacked { wish.clone() } else { Wish { name: format!("{}_layers", wish.name), claim: Claim::Made } });
        let a = axis.clone();
        let all = self.make(w, "", pos, (all_axes, first.stored().clone()), reads, move |_, r| Compute::Repeat { function: name.clone(), axis: a.clone(), first: r[0].clone(), args: r[1..].to_vec() })?;
        let (Val::Tensor(t), false) = (&all, r.stacked) else { return Ok(vec![all]) };
        self.whole(sc, w.body, t, pos)?;
        w.wish = Some(wish);
        Ok(vec![self.make(w, "", pos, (first.axes.clone(), first.stored().clone()), vec![t.id], move |_, r| Compute::Entry { input: r[0].clone(), axis: axis.clone(), index: last })?])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flatten::tests::{checker, expression, input, ok, read, wish, wishes};
    use crate::flatten::Body;
    use test_case::test_case;

    const MODEL: &str = "dim n:4, h:2\nnext(x):\n  return silu(x)\n";

    /// Only a repeat over all layers stays a function.
    #[test_case("repeat next over n[1..3] (x)"; "without the first layer")]
    #[test_case("repeat next over n[0..2] (x)"; "without the last layer")]
    fn some_of_the_layers(text: &str) {
        let (file, e) = (read(MODEL), expression(text));
        let mut c = checker(&file);
        let (mut b, mut sc) = (Body::default(), c.scope("f"));
        sc.vars.insert("x".into(), Val::Tensor(input(&mut b, "x", &["h"])));
        ok(c.eval(&e, &mut b, &sc, None));
        assert!(c.flat.functions.is_empty());
        assert_eq!(b.steps.len(), 3);
    }

    /// The line names the value that it is about: the last layer, or all layers in the older form. Without a line it is the function.
    #[test_case(false, Some("y") => vec![("y_layers".to_string(), Claim::Made), ("y".into(), Claim::Own)]; "the last layer")]
    #[test_case(true, Some("y") => vec![("y".to_string(), Claim::Own)]; "all layers")]
    #[test_case(false, None => vec![("g_next_layers".to_string(), Claim::Made), ("g_next".into(), Claim::Called)]; "in a call, without a line")]
    fn who_gets_the_wish(stacked: bool, name: Option<&str>) -> Vec<(String, Claim)> {
        let (file, x) = (read(MODEL), [expression("x")]);
        let mut c = checker(&file);
        let (mut b, mut sc) = (Body::default(), c.scope("f"));
        sc.prefix = "g_".into();
        let parts = vec![Ok(vec![Val::Tensor(input(&mut b, "x", &["h"]))])].into_iter();
        let axis = |a| Ident::new(a).unwrap();
        let (function, layers) = (axis("next"), crate::syntax::Layers { axis: axis("n"), range: None });
        let r = Repeat { pos: Pos::NONE, function: &function, layers: &layers, carried: &x, rest: &[], named: &[], stacked };
        ok(c.repeat(&r, &mut Work { parts, body: &mut b, scope: &sc, wish: name.map(|n| wish(n, Claim::Own)) }));
        wishes(&b, 1).into_iter().map(|(n, c)| (n.to_string(), c)).collect()
    }

    #[test_case(MAX_CALLS => true; "the deepest")]
    #[test_case(MAX_CALLS + 1 => false; "deeper")]
    fn calls_in_calls(n: usize) -> bool {
        let file = read(MODEL);
        let mut c = checker(&file);
        let mut sc = c.scope("f");
        sc.calls = (0..n).map(|n| (format!("f{n}"), Pos::NONE)).collect();
        c.can_call(c.functions["next"], Pos::NONE, 1, &sc).is_ok()
    }
}
