use super::body::{led, Callee, Claim, Part, Repeat, Scope, Wish, Work};
use super::functions::Layer;
use super::stack::Stack;
use super::value::{Tensor, Val};
use super::{Checker, Reported, Res, MAX_CALLS};
use crate::error::{some, Problem};
use crate::flat::Compute;
use crate::syntax::{Expr, Function, Ident, Named, Pos, StatementKind};
use moonlet::shapes::Row;
use std::collections::HashMap;
use std::rc::Rc;

/// Where a value that goes from layer to layer is compared: it has the axes that the first layer got.
const CARRIED: [&str; 2] = ["got", "returned"];

impl<'a> Checker<'a> {
    pub(super) fn call(&mut self, name: &'a Ident, args: &'a [Expr], named: &[Named], w: &mut Work) -> Res<Vec<Val>> {
        let sc = w.scope;
        if let Some(g) = self.functions.get(name.as_str()).copied() {
            self.can_call(g, name.pos, args.len(), sc)?;
            let mut given = self.arguments(args, w)?;
            for ((v, x), e) in given.iter_mut().zip(&g.inputs).zip(args) {
                if x.ty.is_some() {
                    *v = self.solid(v.clone(), w.body, sc, e.pos)?;
                }
            }
            let callee = self.bind(g, name.pos, named, sc)?;
            let base = format!("{}{name}", sc.prefix);
            let n = w.body.prefixes.entry(base.clone()).and_modify(|n| *n += 1).or_insert(1);
            let base = if *n == 1 { base } else { format!("{base}_{n}") };
            let wish = w.wish.take().or(Some(Wish { name: base.clone(), claim: Claim::Called }));
            let inner = self.inside(&callee, given, base + "_", sc)?;
            return self.body(g, w.body, inner, wish);
        }
        if self.built_in(name, "outer") {
            return self.outer(name, args, named, w).map(|v| vec![v]);
        }
        if self.built_in(name, "position") {
            return self.position(name, args, named, w).map(|v| vec![v]);
        }
        if named.is_empty() && self.is_extreme(name) && let Some(v) = self.clamped(name, args, w)? {
            return Ok(vec![v]);
        }
        let Some(def) = self.operations.get(name.as_str()).cloned() else { return Err(self.no_operation(name, args, named, sc)) };
        self.operation(name, def, args, named, w)
    }

    /// Comes before a look at the arguments.
    fn can_call(&mut self, g: &Function, pos: Pos, given: usize, sc: &Scope) -> Res<()> {
        if sc.calls.iter().any(|c| c.0 == g.name.as_str()) {
            let path: Vec<&str> = sc.calls.iter().map(|c| c.0.as_str()).chain([g.name.as_str()]).collect();
            let p = Problem::error(pos, format!("a function calls itself: `{}`", path.join(" -> "))).help("use `repeat` for layers");
            return Err(self.report(p, &sc.calls));
        }
        if sc.calls.len() > MAX_CALLS {
            return Err(self.fail(sc, pos, format!("calls are nested more than {MAX_CALLS} deep")));
        }
        if g.inputs.len() != given {
            return Err(self.fail(sc, pos, format!("`{}` takes {} ({}), but gets {given}", g.name, g.inputs.len(), some(g.inputs.iter().map(|x| x.name.as_str())))));
        }
        Ok(())
    }

    fn inside(&mut self, callee: &Callee, args: Vec<Val>, prefix: String, sc: &Scope) -> Res<Scope> {
        let (g, pos, axes) = (callee.function, callee.pos, callee.axes.clone());
        let mut calls = sc.calls.clone();
        calls.push((g.name.to_string(), pos));
        let led = led(&calls).collect();
        let mut inner = Scope { vars: HashMap::new(), prefix, line: String::new(), axes, calls, led, called: true, layers: sc.layers.clone() };
        for (x, v) in g.inputs.iter().zip(args) {
            if let Some(t) = &x.ty {
                let want = self.val(t, &inner, 0)?;
                self.fits(&want, &v, pos, (&format!("the input `{}` of `{}`", x.name, g.name), ["declared", "given"]), sc)?;
            }
            inner.vars.insert(x.name.to_string(), v);
        }
        Ok(inner)
    }

    pub(super) fn repeat(&mut self, r: &Repeat, w: &mut Work) -> Res<Vec<Val>> {
        let Repeat { pos, function, layers, carried, rest, .. } = *r;
        let sc = w.scope;
        let Some(g) = self.functions.get(function.as_str()).copied() else {
            let all: Vec<&str> = self.functions.keys().copied().collect();
            return Err(self.unknown(&sc.calls, function.pos, format!("there is no function `{function}` to repeat"), function.as_str(), all.into_iter()));
        };
        self.can_call(g, function.pos, carried.len() + rest.len(), sc)?;
        let axis = sc.axis(&layers.axis);
        let (from, to) = self.range(layers, sc)?;
        let callee = self.bind(g, function.pos, r.named, sc)?;
        let (cur, others) = (self.arguments(carried, w), self.arguments(rest, w));
        let (mut cur, mut others) = (cur?, others?);
        for (v, e) in cur.iter_mut().zip(carried).chain(others.iter_mut().zip(rest)) {
            // the values of all layers of another repeat over this axis are given one by one
            if !matches!(v, Val::Stacked(s) if s.axis == axis) {
                *v = self.solid(v.clone(), w.body, sc, e.pos)?;
            }
        }
        self.can_carry(&cur, carried, &axis, sc)?;
        for (v, e) in others.iter().zip(rest) {
            let mut all = vec![];
            v.leaves("", &mut |_, t| all.push(t.clone()));
            all.iter().try_for_each(|t| self.can_divide(sc, e.pos, t, &axis))?;
        }
        let plain = self.layers_there(&others, rest, &axis, (from, to), w)?;
        let returns = g.body.iter().find_map(|s| if let StatementKind::Return { values, .. } = &s.kind { Some(values.len()) } else { None });
        let full = self.sizes.get(&axis) == Some(&(to - from + 1));
        let keep = !self.options.unroll && !w.body.repeated && full && plain && cur.len() == 1 && returns == Some(1);
        if keep {
            return self.keep(r, &callee, to, &cur[0], &others, w);
        }
        // one layer needs no loop
        let whole = others.iter().all(|v| matches!(v, Val::Tensor(_) | Val::Group(_)));
        if self.options.loops && !w.body.repeated && full && to > from && whole && !r.stacked {
            let mut inputs = vec![];
            others.iter().for_each(|v| v.leaves("", &mut |_, t| inputs.extend(t.axes.contains(&axis).then_some(t.id))));
            if let Some(id) = inputs.into_iter().find(|id| w.body.has_own_files(*id)) {
                self.own_entries(&w.body.values[id].wish.name, function, pos);
            } else if let Some(all) = self.keep_loop(r, &callee, &cur, &others, w)? {
                return Ok(all);
            }
        }
        self.one_by_one(r, &callee, (from, to), cur, &others, w)
    }

    fn can_carry(&mut self, cur: &[Val], carried: &[Expr], axis: &String, sc: &Scope) -> Res<()> {
        for (v, e) in cur.iter().zip(carried) {
            match v {
                Val::Tensor(t) if t.axes.contains(axis) => {
                    let row = Row::new("value", &t.axes).wrong(|a| a == axis);
                    return Err(self.report(Problem::shapes(e.pos, (format!("a value that goes from layer to layer cannot have the axis `{axis}`"), vec![row])), &sc.calls));
                }
                Val::Tensor(_) => {}
                Val::Unknown => return Err(Reported),
                _ => {
                    let p = Problem::error(e.pos, "only tensors go from layer to layer").help("write a `;` before the first value that is the same for all layers");
                    return Err(self.report(p, &sc.calls));
                }
            }
        }
        Ok(())
    }

    /// Each layer needs its own entry of everything with this axis. `true` if these are entries of whole inputs, which a loop can read.
    fn layers_there(&mut self, others: &[Val], rest: &[Expr], axis: &String, (from, to): (usize, usize), w: &Work) -> Res<bool> {
        let sc = w.scope;
        let mut plain = true;
        for (v, e) in others.iter().zip(rest) {
            let mut missing = None;
            v.leaves("", &mut |_, t| {
                let part = t.parts.iter().find(|p| p.0 == *axis).map(|p| p.1);
                missing = missing.or(part.filter(|p| from < p.0 || to > p.1));
                plain &= t.parts.is_empty() && (!t.axes.contains(axis) || w.body.input_of.contains_key(&t.id));
            });
            if let Some((a, z)) = missing {
                return Err(self.fail(sc, e.pos, format!("this has only `{axis}` {a} to {z}, but the layers are {from} to {to}")));
            }
            if let Val::Stacked(s) = v {
                plain = false;
                if from < s.first || to > s.last() {
                    return Err(self.fail(sc, e.pos, format!("this has only the layers {} to {}, but the layers are {from} to {to}", s.first, s.last())));
                }
            }
        }
        Ok(plain)
    }

    /// Writes out the layers, without a loop.
    fn one_by_one(&mut self, r: &Repeat, callee: &Callee<'a>, (from, to): (usize, usize), mut cur: Vec<Val>, others: &[Val], w: &mut Work) -> Res<Vec<Val>> {
        let (sc, pos, function, g) = (w.scope, r.pos, r.function, callee.function);
        let axis = sc.axis(&r.layers.axis);
        let mut weights = 1;
        others.iter().for_each(|v| v.leaves("", &mut |_, _| weights += 1));
        let (mut results, mut extra): (Vec<Val>, Vec<Vec<Val>>) = (vec![], vec![]);
        for l in from..=to {
            self.spend(weights, sc, pos)?;
            let mut args = cur.clone();
            for v in others {
                args.push(match v {
                    Val::Stacked(s) => s.all[l - s.first].clone(),
                    v => v.map("", &mut |_, t| if t.axes.contains(&axis) { self.entry(sc, w.body, t, &axis, l, pos) } else { Ok(t.clone()) })?,
                });
            }
            let prefix = format!("{}{function}_l{l}", sc.prefix);
            let n = w.body.prefixes.entry(prefix.clone()).and_modify(|n| *n += 1).or_insert(1);
            let prefix = if *n == 1 { prefix } else { format!("{prefix}_{n}") };
            let wish = Wish { name: prefix.clone(), claim: Claim::Called };
            let mut inner = self.inside(callee, args, prefix + "_", sc)?;
            inner.layers.push((axis.clone(), l));
            let mut made = self.body(g, w.body, inner, Some(wish))?;
            if made.len() < cur.len() {
                return Err(self.fail(sc, pos, format!("`{function}` returns {}, but {} go from layer to layer", made.len(), cur.len())));
            }
            let more = made.split_off(cur.len());
            for (want, v) in cur.iter().zip(&made) {
                self.fits(want, v, pos, (&format!("what `{function}` returns for the next layer"), CARRIED), sc)?;
            }
            extra.push(more);
            results.extend(made.first().cloned());
            cur = made;
        }
        let stack = |all: Vec<Val>| Val::Stacked(Stack { axis: axis.clone(), first: from, all: Rc::new(all), named: None });
        if r.stacked {
            return Ok(vec![stack(results)]);
        }
        for k in 0..extra[0].len() {
            cur.push(stack(extra.iter().map(|v| v[k].clone()).collect()));
        }
        Ok(cur)
    }

    fn keep(&mut self, r: &Repeat, callee: &Callee<'a>, last: usize, first: &Val, others: &[Val], w: &mut Work) -> Res<Vec<Val>> {
        let (pos, sc, g) = (r.pos, w.scope, callee.function);
        let axis = sc.axis(&r.layers.axis);
        let wish = w.wish.take().unwrap_or_else(|| Wish { name: format!("{}{}", sc.prefix, g.name), claim: Claim::Called });
        let Val::Tensor(first) = first else { return Err(Reported) };
        self.whole(sc, w.body, first, pos)?;
        let (args, inner) = self.one_layer(callee, &axis, &[Val::Tensor(first.clone())], others, sc)?;
        let (name, results, parts) = self.function(g, args, inner, 1)?;
        let mut reads = vec![first.id];
        reads.extend(self.given(others, &parts[1..], pos, w)?);
        let result = Val::Tensor(results.into_iter().next().ok_or(Reported)?);
        self.fits(&Val::Tensor(first.clone()), &result, pos, (&format!("what `{}` returns for the next layer", g.name), CARRIED), sc)?;
        let all_axes: Vec<String> = std::iter::once(axis.clone()).chain(first.axes.iter().cloned()).collect();
        w.wish = Some(if r.stacked { wish.clone() } else { Wish { name: format!("{}_layers", wish.name), claim: Claim::Made } });
        let a = axis.clone();
        let all = self.make(w, "", pos, (all_axes, first.stored().clone()), reads, move |_, r| Compute::Repeat { function: name.clone(), axis: a.clone(), first: r[0].clone(), args: r[1..].to_vec() })?;
        let (Val::Tensor(t), false) = (&all, r.stacked) else { return Ok(vec![all]) };
        self.whole(sc, w.body, t, pos)?;
        w.wish = Some(wish);
        Ok(vec![self.make(w, "", pos, (first.axes.clone(), first.stored().clone()), vec![t.id], move |_, r| Compute::Entry { input: r[0].clone(), axis: axis.clone(), index: last })?])
    }

    /// `None` if the layers have to be written out: the results of all layers are no tensor, or a repeat in `g` reads single entries of a weight in
    /// a group.
    fn keep_loop(&mut self, r: &Repeat, callee: &Callee<'a>, cur: &[Val], others: &[Val], w: &mut Work) -> Res<Option<Vec<Val>>> {
        let (pos, sc, g, carried) = (r.pos, w.scope, callee.function, cur.len());
        let axis = sc.axis(&r.layers.axis);
        let (args, inner) = self.one_layer(callee, &axis, cur, others, sc)?;
        let mut given = vec![];
        cur.iter().chain(others).for_each(|v| v.leaves("", &mut |_, t| given.push(t.id)));
        // the inputs of which a repeat in `g` reads single entries
        let split = |(_, _, parts): &Layer| given.iter().zip(parts).find(|(id, p)| w.body.has_own_files(**id) && p.iter().any(|p| !p.is_empty())).map(|(id, _)| *id);
        let joins = |all: &[Tensor]| all.iter().skip(carried).all(|t| !t.axes.contains(&axis) && t.stored().dtype.supports_addition());
        let before = self.before();
        let made = self.function(g, args, inner, carried)?;
        let split = split(&made);
        if let Some(id) = split {
            self.own_entries(&w.body.values[id].wish.name, r.function, pos);
        }
        if split.is_some() || !joins(&made.1) {
            self.back_to(before);
            return Ok(None);
        }
        let (name, results, parts) = made;
        if results.len() < carried {
            return Err(self.fail(sc, pos, format!("`{}` returns {}, but {carried} go from layer to layer", g.name, results.len())));
        }
        for (want, t) in cur.iter().zip(&results) {
            self.fits(want, &Val::Tensor(t.clone()), pos, (&format!("what `{}` returns for the next layer", g.name), CARRIED), sc)?;
        }
        let mut reads = self.given(cur, &vec![vec![Part::new()]; carried], pos, w)?;
        reads.extend(self.given(others, &parts[carried..], pos, w)?);
        let mut made = vec![];
        cur.iter().for_each(|v| v.leaves("", &mut |_, t| made.push((t.axes.clone(), t.stored().clone()))));
        made.extend(results[carried..].iter().map(|t| (std::iter::once(axis.clone()).chain(t.axes.iter().cloned()).collect(), t.stored().clone())));
        w.wish = w.wish.take().or_else(|| Some(Wish { name: format!("{}{}", sc.prefix, g.name), claim: Claim::Called }));
        let call = move |_: &[String], r: &[String]| Compute::Loop { function: name.clone(), axis: axis.clone(), first: r[..carried].to_vec(), args: r[carried..].to_vec() };
        self.make_all(w, "", pos, made, reads, call).map(Some)
    }

    /// Written out, each entry of a weight is an input with a file of its own, `p_w@0`, and a loop must not ask for other files.
    fn own_entries(&mut self, input: &str, function: &Ident, pos: Pos) {
        self.warn(pos, format!("the layers of `{function}` are written one by one and not as a loop: `{input}` is an input of which single entries are read"));
    }

    /// What one layer gets, which is without the axis of the layers, and the scope of the function for it.
    fn one_layer(&mut self, callee: &Callee, axis: &String, cur: &[Val], others: &[Val], sc: &Scope) -> Res<(Vec<Val>, Scope)> {
        let one = |v: &Val| v.map("", &mut |_, t| Ok(Tensor { axes: t.axes.iter().filter(|a| *a != axis).cloned().collect(), ..t.clone() }));
        let args = cur.iter().cloned().map(Ok).chain(others.iter().map(one)).collect::<Res<Vec<Val>>>()?;
        let mut inner = self.inside(callee, args.clone(), String::new(), sc)?;
        (inner.called, inner.vars) = (false, HashMap::new());
        Ok((args, inner))
    }

    /// `parts`: the inputs that each tensor became. A repeat in the function gives its layers single entries. These are inputs of their own, so
    /// they are given one by one: `v_l0, v_l1` for `v`, after a repeat over `l`.
    fn given(&mut self, all: &[Val], parts: &[Vec<Part>], pos: Pos, w: &mut Work) -> Res<Vec<usize>> {
        let mut given = vec![];
        all.iter().for_each(|v| v.leaves("", &mut |_, t| given.push(t.clone())));
        let mut reads = vec![];
        for (t, part) in given.iter().zip(parts).flat_map(|(t, parts)| parts.iter().map(move |p| (t, p))) {
            if part.is_empty() {
                self.whole(w.scope, w.body, t, pos)?;
            }
            let entry = part.iter().try_fold(t.clone(), |t, (axis, n)| self.entry(w.scope, w.body, &t, axis, *n, pos))?;
            w.body.read(entry.id);
            reads.push(entry.id);
        }
        Ok(reads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flatten::tests::{checker, expression, input, ok, read, wish, wishes};
    use crate::flatten::body::Body;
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
