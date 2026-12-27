use super::body::{Body, Claim, Draft, Entry, Repeat, Scope, Slot, Wish, Work};
use super::value::{has_already, same_axes, Made, Tensor, Val};
use super::{Checker, Reported, Res, MAX_AXES, MAX_DEPTH};
use crate::error::{shape, some, Problem};
use crate::flat::{Compute, Until};
use crate::ops::signs;
use crate::syntax::{Bound, Condition, Elem, Expr, ExprKind, Ident, Pos};
use moonlet::near;
use moonlet::dtype::Precision;
use moonlet::shapes::{self, Row};
use moonlet::Name;
use std::rc::Rc;
use std::vec::IntoIter;

impl<'a> Checker<'a> {
    /// `label` is what to call it if it has no name of its own.
    pub(super) fn make(&mut self, w: &mut Work, label: &str, pos: Pos, made: Made, reads: Vec<usize>, make: impl Fn(&[String], &[String]) -> Compute + 'static) -> Res<Val> {
        Ok(self.make_all(w, label, pos, vec![made], reads, make)?.remove(0))
    }
    pub(super) fn make_all(&mut self, w: &mut Work, label: &str, pos: Pos, outputs: Vec<Made>, reads: Vec<usize>, make: impl Fn(&[String], &[String]) -> Compute + 'static) -> Res<Vec<Val>> {
        let (sc, wish) = (w.scope, w.wish.take());
        if outputs.iter().any(|(a, _)| a.len() > MAX_AXES) {
            return Err(self.fail(sc, pos, format!("a value can have at most {MAX_AXES} axes")));
        }
        let wish = wish.unwrap_or_else(|| Wish { name: format!("{}{}{label}", sc.prefix, sc.line), claim: Claim::Made });
        // long names and shapes take memory
        self.spend(outputs.iter().map(|(a, _)| a.len() / 4 + wish.name.len() / 64).sum(), sc, pos)?;
        let b = &mut *w.body;
        let first = b.values.len();
        b.values.extend(outputs.iter().map(|(axes, elem)| Slot { wish: wish.clone(), pos, axes: axes.clone(), elem: elem.clone(), used: false, named: false, written: vec![] }));
        b.steps.push(Draft { outputs: (first..b.values.len()).collect(), reads, make: Box::new(make), layers: sc.layers.clone(), site: sc.site(pos) });
        Ok(outputs.into_iter().enumerate().map(|(n, (axes, elem))| Val::Tensor(Tensor { id: first + n, axes, elem: Some(elem), weight: None, unsaid: None, parts: vec![] })).collect())
    }
    pub(super) fn whole(&mut self, sc: &Scope, b: &mut Body, t: &Tensor, pos: Pos) -> Res<()> {
        if let Some((axis, (from, to))) = t.parts.first() {
            let p = Problem::error(pos, format!("this weight has only `{axis}` {from} to {to}")).help(format!("use it in `repeat … over {axis}[{from}..{to}]`"));
            return Err(self.report(p, &sc.calls));
        }
        b.read(t.id);
        Ok(())
    }
    /// Entry `n` of `t` along `axis`. An entry of an input is an input of its own.
    pub(super) fn entry(&mut self, sc: &Scope, b: &mut Body, t: &Tensor, axis: &str, n: usize, pos: Pos) -> Res<Tensor> {
        self.can_divide(sc, pos, t, axis)?;
        let input = b.input_of.get(&t.id).map(|i| (*i, vec![]));
        let Some((i, mut part)) = input.or_else(|| b.entry_of.get(&t.id).cloned()) else {
            return self.entry_of_computed(sc, b, t, axis, n, pos);
        };
        let w = &mut b.inputs[i];
        if let Some(e) = w.entries.get_mut(&part) {
            e.divided = true;
        }
        part.push((axis.to_string(), n));
        if w.is_direct() {
            // the same entry, whichever axis comes first
            let whole = &b.values[w.id].axes;
            part.sort_by_key(|(a, _)| whole.iter().position(|x| x == a));
        } else {
            // the axis that comes first is the number of the file
            match w.order.get(part.len() - 1) {
                Some(a) if a != axis => {
                    let message = format!("`{}` is divided along two different axes, `{a}` and `{axis}`", w.path);
                    return Err(self.fail(sc, pos, message));
                }
                Some(_) => {}
                None => w.order.push(axis.to_string()),
            }
        }
        let mut e = t.clone();
        e.axes.retain(|a| a != axis);
        e.parts.retain(|p| p.0 != axis);
        e.id = w.entries.entry(part.clone()).or_insert(Entry { id: b.values.len(), read: false, divided: false }).id;
        b.values[t.id].used = true;
        if e.id == b.values.len() {
            let wish = Wish { name: format!("{}_l{n}", b.values[t.id].wish.name), claim: Claim::Input };
            b.values.push(Slot { wish, pos: b.values[t.id].pos, axes: e.axes.clone(), elem: t.stored().clone(), used: false, named: false, written: vec![] });
            b.entry_of.insert(e.id, (i, part));
        }
        Ok(e)
    }

    /// The entry of a value that is no input: a step of the layer selects it.
    fn entry_of_computed(&mut self, sc: &Scope, b: &mut Body, t: &Tensor, axis: &str, n: usize, pos: Pos) -> Res<Tensor> {
        self.whole(sc, b, t, pos)?;
        let wish = Some(Wish { name: format!("{}_l{n}", b.values[t.id].wish.name), claim: Claim::Made });
        let (axes, a) = (t.axes.iter().filter(|x| *x != axis).cloned().collect(), axis.to_string());
        let mut w = Work { parts: vec![].into_iter(), body: b, scope: sc, wish };
        let v = self.make(&mut w, "at", pos, (axes, t.stored().clone()), vec![t.id], move |_, r| Compute::Entry { input: r[0].clone(), axis: a.clone(), index: n })?;
        if let Val::Tensor(e) = v { Ok(Tensor { weight: t.weight.clone(), ..e }) } else { Err(Reported) }
    }

    fn next(&mut self, e: &Expr, w: &mut Work) -> Res<Val> {
        let mut all = w.parts.next().unwrap_or(Err(Reported))?;
        if all.len() == 1 { Ok(all.remove(0)) } else { Err(self.fail(w.scope, e.pos, format!("one value is needed here, but this has {}", all.len()))) }
    }
    /// The next argument, `e`. It has to be one tensor, and all of it is read.
    pub(super) fn one(&mut self, e: &Expr, w: &mut Work) -> Res<Tensor> {
        let sc = w.scope;
        match self.next(e, w)? {
            Val::Tensor(t) => {
                self.whole(sc, w.body, &t, e.pos)?;
                Ok(t)
            }
            Val::Group(g) => Err(self.fail(sc, e.pos, format!("a tensor is needed here, but this is a group of weights: {}", some(g.iter().map(|x| x.0.as_str()))))),
            Val::Stacked(s) => {
                let t = self.stacked(&s, w.body, sc, e.pos)?;
                self.whole(sc, w.body, &t, e.pos)?;
                Ok(t)
            }
            Val::Unknown => Err(Reported),
        }
    }
    fn two(&mut self, a: &Expr, c: &Expr, w: &mut Work) -> Res<(Tensor, Tensor)> {
        let (x, y) = (self.one(a, w), self.one(c, w));
        Ok((x?, y?))
    }
    pub(super) fn arguments(&mut self, args: &[Expr], w: &mut Work) -> Res<Vec<Val>> {
        let all: Vec<Res<Val>> = args.iter().map(|a| self.next(a, w)).collect();
        all.into_iter().collect()
    }

    pub(super) fn eval(&mut self, e: &'a Expr, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Vec<Val>> {
        self.spend(1, sc, e.pos)?;
        if self.depth == MAX_DEPTH {
            let p = Problem::error(e.pos, format!("expressions and calls are nested more than {MAX_DEPTH} deep")).help("give a part a name on a line of its own");
            return Err(self.report(p, &sc.calls));
        }
        self.depth += 1;
        if self.numeric(e, sc) {
            self.depth -= 1;
            return Err(self.only_number(e, sc));
        }
        // all of them, so that mistakes in each are found
        let of_axis = matches!(&e.kind, ExprKind::Call { function, .. } if self.built_in(function, "position"));
        let values = e.parts().into_iter().filter(|x| !of_axis && (!self.takes_number(e) || !self.numeric(x, sc))).collect();
        let parts = self.parts(values, b, sc);
        let r = self.apply(e, &mut Work { parts, body: b, scope: sc, wish });
        self.depth -= 1;
        r
    }
    pub(super) fn parts(&mut self, all: Vec<&'a Expr>, b: &mut Body, sc: &Scope) -> IntoIter<Res<Vec<Val>>> {
        let all: Vec<Res<Vec<Val>>> = all.into_iter().map(|e| self.eval(e, b, sc, None)).collect();
        all.into_iter()
    }
    /// Not in `eval`, to need little of the stack for each expression in an expression.
    fn apply(&mut self, e: &'a Expr, w: &mut Work) -> Res<Vec<Val>> {
        let v = match &e.kind {
            ExprKind::Path(p) => self.path(p, w.scope)?,
            ExprKind::Contract { left, right, over } => self.contract(e, left, right, over, w)?,
            ExprKind::Mul(x, y) | ExprKind::Div(x, y) | ExprKind::Add(x, y) | ExprKind::Sub(x, y) => match (self.numeric(x, w.scope), self.numeric(y, w.scope)) {
                (false, false) => self.matching(e, x, y, w)?,
                (true, _) => self.with_number(e, y, x, true, w)?,
                (_, true) => self.with_number(e, x, y, false, w)?,
            },
            ExprKind::Number(_) => return Err(self.only_number(e, w.scope)),
            ExprKind::Unflatten { value, from: old, to } => self.unflatten(e, value, old, to, w)?,
            ExprKind::Flatten { value, from: old, to } => self.flatten(e, value, old, to, w)?,
            ExprKind::Window { value, from: old, to, by, reach } => self.window(e, value, old, to, by, *reach, w)?,
            ExprKind::Cut { value, from: old, to } => return self.cut(e, value, old, to, w),
            ExprKind::Join { values, from: old, to } => self.join(e, values, old, to, w)?,
            ExprKind::Convert { value, to } => self.convert(e, value, to, w)?,
            ExprKind::Rename { value, from: old, to, only } => self.rename(e, value, old, to, only, w)?,
            ExprKind::Entry { value, axis, index } => self.select(e, value, axis, *index, w)?,
            ExprKind::Lookup { table, axis, ids } => {
                let (t, i) = (self.arguments(std::slice::from_ref(table), w), self.one(ids, w));
                let (t, i) = (t?.remove(0), i?);
                self.lookup(e, &t, axis.as_ref(), &i, w)?
            }
            ExprKind::Update { table, axis, ids, value } => self.update(e, table, axis.as_ref(), ids, value, w)?,
            ExprKind::Call { function, args, named } => return self.call(function, args, named, w),
            ExprKind::Repeat { function, layers, carried, rest, named } => return self.repeat(&Repeat { pos: e.pos, function, layers, carried, rest, named, stacked: false }, w),
        };
        Ok(vec![v])
    }

    fn path(&mut self, p: &[Ident], sc: &Scope) -> Res<Val> {
        let Some(first) = p.first() else { return Err(self.fail(sc, Pos::NONE, "an empty name")) };
        let Some(mut v) = sc.vars.get(first.as_str()) else {
            let mut q = Problem::error(first.pos, format!("there is no value `{first}`"));
            if self.functions.contains_key(first.as_str()) {
                q = q.help(format!("`{first}` is a function; call it as `{first}(…)`"));
            } else if let Some(n) = near(first.as_str(), sc.vars.keys().map(|k| k.as_str()).collect::<std::collections::BTreeSet<_>>().into_iter()) {
                q = q.help(format!("did you mean `{n}`?"));
            }
            return Err(self.report(q, &sc.calls));
        };
        for (i, k) in p.iter().enumerate().skip(1) {
            let so_far = || moonlet_utils::text::join(&p[..i], ".");
            let fields = match v {
                Val::Group(g) => g,
                Val::Unknown => return Err(Reported),
                _ => return Err(self.fail(sc, k.pos, format!("`{}` is not a group of weights, so it has no `{k}`", so_far()))),
            };
            let Some(f) = fields.iter().find(|f| f.0 == k.as_str()) else {
                let names = || fields.iter().map(|f| f.0.as_str());
                return Err(self.unknown(&sc.calls, k.pos, format!("`{}` has no weight `{k}`. It has {}", so_far(), some(names())), k.as_str(), names()));
            };
            v = &f.1;
        }
        if let Val::Unknown = v { Err(Reported) } else { Ok(v.clone()) }
    }

    fn contract(&mut self, e: &Expr, left: &'a Expr, right: &'a Expr, over: &[Ident], w: &mut Work) -> Res<Val> {
        let sc = w.scope;
        let (x, y) = self.two(left, right, w)?;
        let mut names: Vec<String> = vec![];
        for o in over {
            for (t, side) in [(&x, "the left side"), (&y, "the right side")] {
                if !t.axes.contains(&sc.axis(o)) {
                    return Err(self.no_axis(sc, o, side, &t.axes));
                }
            }
            if names.contains(&sc.axis(o)) {
                return Err(self.fail(sc, o.pos, format!("the axis `{o}` is summed over twice")));
            }
            names.push(sc.axis(o));
        }
        let mut axes = x.all_axes(&y);
        axes.retain(|a| !names.contains(a));
        let elem = self.computed(sc, e.pos, &[&x, &y])?;
        let label = y.weight.as_deref().or(x.weight.as_deref()).unwrap_or("dot");
        self.make(w, label, e.pos, (axes, elem), vec![x.id, y.id], move |_, r| Compute::Contract { left: r[0].clone(), right: r[1].clone(), over: names.clone() })
    }

    /// `*`, `/`, `+` and `-` of two values
    fn matching(&mut self, e: &Expr, left: &'a Expr, right: &'a Expr, w: &mut Work) -> Res<Val> {
        let sc = w.scope;
        let (x, y) = self.two(left, right, w)?;
        let (sign, label) = e.kind.sign();
        if let Some(mut p) = x.apart(&y, &sign.to_string(), e.pos) {
            let both: Vec<&str> = x.axes.iter().filter(|a| y.axes.contains(a)).map(|a| a.as_str()).collect();
            if sign == '*' && !both.is_empty() {
                p = p.help(format!("to multiply matrices, write `*[{0}]`. To multiply without a sum, matching along `{0}`, write `outer(a, b)`", both.join(", ")));
            } else if sign == '*' {
                p = p.help("to multiply each cell of one with each of the other, write `outer(a, b)`. A matrix product, `a *[axis] b`, needs an axis that both have");
            }
            return Err(self.report(p, &sc.calls));
        }
        let axes = x.all_axes(&y);
        let elem = self.computed(sc, e.pos, &[&x, &y])?;
        if sign == '/' && elem.dtype.precision() == Precision::Integer {
            return Err(self.fail(sc, e.pos, format!("the quotient of two values of `{elem}` need not be a whole number")));
        }
        self.make(w, label, e.pos, (axes, elem), vec![x.id, y.id], move |_, r| match sign {
            '*' => Compute::Mul(r[0].clone(), r[1].clone()),
            '+' => Compute::Add(r[0].clone(), r[1].clone()),
            _ => Compute::Op { def: signs()[label].clone(), inputs: r.to_vec(), attrs: vec![] },
        })
    }

    fn convert(&mut self, e: &Expr, value: &Expr, to: &Elem, w: &mut Work) -> Res<Val> {
        let sc = w.scope;
        let t = self.one(value, w)?;
        let stored = self.elem(to, sc)?;
        self.can_store(&stored, &t.axes, "the value", to.dtype.pos, sc)?;
        let elem = stored.clone();
        self.make(w, to.dtype.as_str(), e.pos, (t.axes.clone(), stored), vec![t.id], move |_, r| Compute::Convert { input: r[0].clone(), to: elem.clone() })
    }

    fn rename(&mut self, e: &Expr, value: &Expr, axis: &Ident, to: &Ident, only: &Condition, w: &mut Work) -> Res<Val> {
        let sc = w.scope;
        let t = self.one(value, w)?;
        let (old, new) = (sc.axis(axis), sc.axis(to));
        if !t.axes.contains(&old) {
            return Err(self.no_axis(sc, axis, "the value", &t.axes));
        }
        if t.axes.contains(&new) {
            return Err(self.report(has_already(to.pos, &new, &t), &sc.calls));
        }
        self.same_size(&old, (to, &new), sc)?;
        let mut reads = vec![t.id];
        let until = self.until(only, &old, &t, &mut reads, w)?;
        if let Some(s) = only.same.as_ref().filter(|s| self.has_dims && !self.known(&sc.axis(s))) {
            return Err(self.fail(sc, s.pos, format!("there is no axis `{s}` in a `dim` line")));
        }
        let same = only.same.as_ref().map(|s| sc.axis(s));
        let axes = t.axes.iter().map(|a| if *a == old { new.clone() } else { a.clone() }).collect();
        let mut elem = t.stored().clone();
        elem.along.iter_mut().filter(|a| a.as_str() == old).for_each(|a| *a = Name::new(&new).expect("the names of axes are names in the IR too"));
        self.make(w, &new.clone(), e.pos, (axes, elem), reads, move |_, r| Compute::Rename {
            input: r[0].clone(),
            from: old.clone(),
            to: new.clone(),
            until: until.clone().map(|(axis, entry)| if entry { Until::Entry { value: r[1].clone(), axis } } else { Until::Axis(axis) }),
            same: same.clone(),
        })
    }

    /// `new` gets the size of `old`, or has it already.
    fn same_size(&mut self, old: &str, (to, new): (&Ident, &str), sc: &Scope) -> Res<()> {
        match (self.bounds.get(old).copied(), self.known(new)) {
            (Some(max), false) => drop(self.bounds.insert(new.to_string(), max)),
            (before, _) if before != self.bounds.get(new).copied() && self.known(old) && self.known(new) => {
                let (was, is) = (self.said(old), self.said(new));
                let p = Problem::error(to.pos, format!("`{old}` has the size `{was}`, so it cannot be renamed to `{new}`, which has the size `{is}`"));
                return Err(self.report(p.help("give both the same size or the same upper bound, or use another name"), &sc.calls));
            }
            _ => {}
        }
        match (self.sizes.get(old).copied(), self.sizes.get(new).copied()) {
            (Some(n), Some(m)) if n != m => {
                let p = Problem::error(to.pos, format!("`{old}` has the size {n}, so it cannot be renamed to `{new}`, which has the size {m}"));
                return Err(self.report(p.help(format!("use another name, or say it in the call: `{}(…, {to}=<another axis>)`", sc.calls.last().map_or("f", |c| &c.0))), &sc.calls));
            }
            (Some(n), None) if !self.symbolic.contains(new) => drop(self.sizes.insert(new.to_string(), n)),
            _ => {}
        }
        Ok(())
    }

    /// The axis of the bound after `where`, and whether the bound is an entry of a value: that value is added to `reads`.
    fn until(&mut self, only: &Condition, old: &str, t: &Tensor, reads: &mut Vec<usize>, w: &mut Work) -> Res<Option<(String, bool)>> {
        let sc = w.scope;
        Ok(match &only.until {
            None => None,
            Some(Bound::Axis(a)) => {
                let a_here = sc.axis(a);
                if a_here != old && !self.known(&a_here) {
                    return Err(self.unknown(&sc.calls, a.pos, format!("there is no axis `{a}`"), &a_here, t.axes.iter().map(|x| x.as_str())));
                }
                Some((a_here, false))
            }
            Some(Bound::Entry { value, axis }) => {
                let Val::Tensor(v) = self.path(std::slice::from_ref(value), sc)? else { return Err(self.fail(sc, value.pos, format!("`{value}` is not a tensor"))) };
                if v.axes != [sc.axis(axis)] {
                    let here = sc.axis(axis);
                    let row = Row::new(value.as_str(), &v.axes).wrong(|a| a != here);
                    return Err(self.report(Problem::shapes(axis.pos, (format!("`{value}[{axis}]` has to be one number, so `{value}` needs the axis `{axis}` and no other"), vec![row])), &sc.calls));
                }
                self.whole(sc, w.body, &v, value.pos)?;
                reads.push(v.id);
                Some((sc.axis(axis), true))
            }
        })
    }

    /// `x[layer=3]`
    fn select(&mut self, e: &Expr, value: &'a Expr, axis: &Ident, index: i64, w: &mut Work) -> Res<Val> {
        let sc = w.scope;
        let a = sc.axis(axis);
        let mut v = self.arguments(std::slice::from_ref(value), w)?.remove(0);
        if !matches!(&v, Val::Stacked(s) if s.axis == a) {
            v = self.solid(v, w.body, sc, e.pos)?;
        }
        if let Val::Tensor(t) = &v {
            if !t.axes.contains(&a) {
                return Err(self.no_axis(sc, axis, "the value", &t.axes));
            }
            self.not_bounded(sc, axis, &a, "read at one entry")?;
        }
        let n = match from_start(index, self.sizes.get(&a).copied()) {
            Ok(n) => n,
            Err(Some(size)) => return Err(self.fail(sc, axis.pos, format!("`{a}` has the entries 0 to {}, so there is no {index}", size - 1))),
            Err(None) => {
                let p = Problem::error(axis.pos, format!("the size of `{a}` is not known, so {index} cannot be counted from its end"));
                return Err(self.report(p.help(format!("write `dim {a}:<number>`")), &sc.calls));
            }
        };
        match &v {
            Val::Tensor(t) => {
                self.can_divide(sc, axis.pos, t, &a)?;
                self.whole(sc, w.body, t, e.pos)?;
                let axes = t.axes.iter().filter(|x| **x != a).cloned().collect();
                self.make(w, "at", e.pos, (axes, t.stored().clone()), vec![t.id], move |_, r| Compute::Entry { input: r[0].clone(), axis: a.clone(), index: n })
            }
            // weights of one layer: each tensor is an input of its own
            Val::Group(_) => v.map("", &mut |path, t| {
                if !t.axes.contains(&a) {
                    return Err(self.fail(sc, axis.pos, format!("the weight `{}` has no axis `{a}`: `{}`", path.trim_start_matches('.'), shape(&t.axes))));
                }
                if let Some((_, (from, to))) = t.parts.iter().find(|p| p.0 == a && (n < p.1.0 || n > p.1.1)) {
                    return Err(self.fail(sc, axis.pos, format!("these weights have only `{a}` {from} to {to}")));
                }
                self.entry(sc, w.body, t, &a, n, axis.pos)
            }),
            Val::Stacked(s) => match s.layer(n) {
                Some(Val::Unknown) => Err(Reported),
                Some(v) => Ok(v.clone()),
                None => Err(self.fail(sc, axis.pos, format!("there are only the layers {} to {}", s.first, s.last()))),
            },
            Val::Unknown => Err(Reported),
        }
    }

    /// `v[axis=ids]`. Of a group, it looks up in each of its tensors.
    fn lookup(&mut self, e: &Expr, v: &Val, axis: Option<&Ident>, ids: &Tensor, w: &mut Work) -> Res<Val> {
        let sc = w.scope;
        let all;
        let t = match v {
            Val::Tensor(t) => t,
            Val::Stacked(s) => {
                all = self.stacked(s, w.body, sc, e.pos)?;
                &all
            }
            Val::Group(g) => {
                w.wish = None;
                let all = g.iter().map(|(n, v)| Ok((n.clone(), self.lookup(e, v, axis, ids, w)?))).collect::<Res<_>>()?;
                return Ok(Val::Group(Rc::new(all)));
            }
            Val::Unknown => return Err(Reported),
        };
        self.whole(sc, w.body, t, e.pos)?;
        let a = match (axis, t.axes.first()) {
            (Some(a), _) if t.axes.contains(&sc.axis(a)) => sc.axis(a),
            (Some(a), _) => return Err(self.no_axis(sc, a, "the table", &t.axes)),
            (None, Some(first)) => {
                self.warn(e.pos, format!("the axis to look up is missing. It is taken to be `{first}`: write `[{first}=…]`"));
                first.clone()
            }
            (None, None) => return Err(self.fail(sc, e.pos, "a value without axes cannot be looked up")),
        };
        // an axis that the numbers have too pairs: each of its entries has numbers for its own part of the table
        let rest = t.axes.iter().filter(|x| **x != a && !ids.axes.contains(x)).cloned();
        self.positions(sc, e.pos, ids, &a)?;
        let elem = self.computed(sc, e.pos, &[t])?;
        let axes = ids.axes.iter().cloned().chain(rest).collect::<Vec<_>>();
        let v = self.make(w, t.weight.as_deref().unwrap_or("lookup"), e.pos, (axes, elem), vec![t.id, ids.id], move |_, r| Compute::Lookup { table: r[0].clone(), axis: a.clone(), ids: r[1].clone() })?;
        // weights that were looked up are still called by their name
        Ok(if let Val::Tensor(x) = v { Val::Tensor(Tensor { weight: t.weight.clone(), ..x }) } else { v })
    }

    fn update(&mut self, e: &Expr, table: &'a Expr, axis: Option<&Ident>, ids: &'a Expr, value: &'a Expr, w: &mut Work) -> Res<Val> {
        let sc = w.scope;
        let (t, i, v) = (self.one(table, w), self.one(ids, w), self.one(value, w));
        let (t, i, v) = (t?, i?, v?);
        let a = match (axis, t.axes.first()) {
            (Some(a), _) if t.axes.contains(&sc.axis(a)) => sc.axis(a),
            (Some(a), _) => return Err(self.no_axis(sc, a, "the table", &t.axes)),
            (None, Some(first)) => {
                self.warn(e.pos, format!("the axis to write along is missing. It is taken to be `{first}`: write `[{first}=… <- …]`"));
                first.clone()
            }
            (None, None) => return Err(self.fail(sc, e.pos, "a value without axes has no entries to replace")),
        };
        let entries = |i: &Tensor| -> Vec<String> { i.axes.iter().chain(t.axes.iter().filter(|x| **x != a && !i.axes.contains(x))).cloned().collect() };
        let whole = |t: &Tensor| t.stored().dtype.precision() == Precision::Integer;
        // whole numbers can be entries too, of a table of them
        if !whole(&i) && whole(&v) && !whole(&t) && same_axes(&entries(&v), &i.axes) {
            // so that the help stays short
            let short = |e: &Expr| Some(e.to_string()).filter(|s| !s.contains('[')).unwrap_or("…".into());
            let help = format!("write `{}[{a}={} <- {}]`", short(table), short(value), short(ids));
            return Err(self.unfit(sc, ids.pos, format!("the numbers of the entries of `{a}` come first, and then the entries to write, but these are `{}` and `{}`", i.stored(), v.stored()), &help));
        }
        let want = entries(&i);
        if !same_axes(&want, &v.axes) {
            let said = shapes::mismatch("the value to write", Row::new("needed", &want), Row::new("given", &v.axes));
            return Err(self.report(Problem::shapes(value.pos, said), &sc.calls));
        }
        self.positions(sc, ids.pos, &i, &a)?;
        let elem = self.computed(sc, e.pos, &[&t, &v])?;
        if elem != *t.stored() {
            return Err(self.unfit(sc, e.pos, format!("the table is `{}` and the entries to write are `{elem}`", t.stored()), &format!("write `convert(…, to={elem})` for the table")));
        }
        self.make(w, "update", e.pos, (t.axes.clone(), elem), vec![t.id, i.id, v.id], move |_, r| Compute::Update { table: r[0].clone(), axis: a.clone(), ids: r[1].clone(), value: r[2].clone() })
    }
}

/// The number of an entry from the first one on. A negative one counts from the end. If there is none, the size, as far as it is known.
fn from_start(index: i64, size: Option<usize>) -> Result<usize, Option<usize>> {
    let n = usize::try_from(index).ok().or_else(|| size?.checked_sub(usize::try_from(index.unsigned_abs()).ok()?));
    n.filter(|n| size.is_none_or(|size| *n < size)).ok_or(size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flatten::stack::Stack;
    use crate::flatten::tests::{checker, computed, expression, input, messages, ok, read, wish, wishes};
    use crate::flatten::usual;
    use crate::syntax::File;
    use moonlet::dtype;
    use test_case::test_case;

    #[test_case(5, Some(6) => Ok(5); "the last one from the start")]
    #[test_case(6, Some(6) => Err(Some(6)); "behind it")]
    #[test_case(-1, Some(6) => Ok(5); "the last one")]
    #[test_case(-6, Some(6) => Ok(0); "the first one from the end")]
    #[test_case(-7, Some(6) => Err(Some(6)); "before it")]
    #[test_case(i64::MIN, Some(6) => Err(Some(6)); "far before it")]
    #[test_case(3, None => Ok(3); "a size that is not known")]
    #[test_case(-1, None => Err(None); "the last one of a size that is not known")]
    fn numbers_of_entries(index: i64, size: Option<usize>) -> Result<usize, Option<usize>> {
        from_start(index, size)
    }

    fn step(_: &[String], _: &[String]) -> Compute {
        Compute::Mul(String::new(), String::new())
    }

    /// The first value that is made takes the wish. The next one is called by the call, the line and what made it.
    #[test]
    fn who_gets_the_wish() {
        let file = File::default();
        let mut c = checker(&file);
        let (mut b, mut sc) = (Body::default(), c.scope("f"));
        (sc.prefix, sc.line) = ("g_".into(), "z_".into());
        let mut w = Work { parts: vec![].into_iter(), body: &mut b, scope: &sc, wish: Some(wish("y", Claim::Own)) };
        for _ in 0..2 {
            ok(c.make(&mut w, "at", Pos::NONE, (vec![], usual()), vec![], step));
        }
        assert_eq!(wishes(&b, 0), [("y", Claim::Own), ("g_z_at", Claim::Made)]);
    }

    #[test_case(MAX_AXES => true; "the most axes")]
    #[test_case(MAX_AXES + 1 => false; "one more")]
    fn axes_of_a_result(n: usize) -> bool {
        let file = File::default();
        let mut c = checker(&file);
        let (mut b, sc) = (Body::default(), c.scope("f"));
        let axes = (0..n).map(|n| format!("a{n}")).collect();
        c.make(&mut Work { parts: vec![].into_iter(), body: &mut b, scope: &sc, wish: None }, "at", Pos::NONE, (axes, usual()), vec![], step).is_ok()
    }

    /// Each argument takes its own part, also behind a mistake.
    #[test]
    fn parts_and_arguments() {
        let file = File::default();
        let mut c = checker(&file);
        let (mut b, sc) = (Body::default(), c.scope("f"));
        let mut v = |name| Val::Tensor(computed(&mut b, name, &[], usual()));
        let parts = vec![Err(Reported), Ok(vec![v("a")]), Ok(vec![v("b")]), Ok(vec![v("c"), v("d")])];
        let mut w = Work { parts: parts.into_iter(), body: &mut b, scope: &sc, wish: None };
        let e = expression("x");
        assert!(c.arguments(&[e.clone(), e.clone()], &mut w).is_err());
        assert_eq!(ok(c.one(&e, &mut w)).id, 1);
        assert_eq!(messages(&c), [""; 0]);
        assert!(c.next(&e, &mut w).is_err());
        assert_eq!(messages(&c), ["one value is needed here, but this has 2"]);
        // nothing is left: that has been said before
        assert!(c.next(&e, &mut w).is_err());
        assert_eq!(c.errors, 1);
    }

    type Seen = (Vec<(String, Claim)>, Vec<String>);

    /// Evaluates an expression where there are the inputs `x : {t}`, `i : {n} i32` and a group `p` of `a : {v, h}` and `b : {v, h}`, and the
    /// layers 2 and 3 of `s`. Gives the wishes of the values that it made, and its axes if it is one tensor.
    fn eval<'a>(c: &mut Checker<'a>, e: &'a Expr) -> Option<Seen> {
        let (mut b, mut sc, depth) = (Body::default(), c.scope("f"), c.depth);
        let x = input(&mut b, "x", &["t"]);
        let mut i = input(&mut b, "i", &["n"]);
        (i.elem, b.values[1].elem) = (Some(dtype::i32()), dtype::i32());
        let group = ["a", "b"].map(|n| (n.to_string(), Val::Tensor(Tensor { weight: Some(n.into()), ..input(&mut b, n, &["v", "h"]) })));
        let layers = ["two", "three"].map(|axis| Val::Tensor(computed(&mut b, "s", &[axis], usual())));
        let from = b.values.len();
        let vars = [("x", Val::Tensor(x)), ("i", Val::Tensor(i)), ("p", Val::Group(Rc::new(group.into()))), ("s", Val::Stacked(Stack { axis: "l".into(), first: 2, all: Rc::new(layers.into()), named: None }))];
        sc.vars.extend(vars.map(|(n, v)| (n.to_string(), v)));
        let r = c.eval(e, &mut b, &sc, Some(wish("y", Claim::Own)));
        assert_eq!(c.depth, depth);
        let axes = r.ok()?.first().and_then(|v| if let Val::Tensor(t) = v { Some(t.axes.clone()) } else { None }).unwrap_or_default();
        Some((wishes(&b, from).into_iter().map(|(n, c)| (n.to_string(), c)).collect(), axes))
    }

    /// The tensors of a group cannot share the name of the line, so each is called by its weight.
    #[test]
    fn a_lookup_in_a_group() {
        // a part of the line, as in the last one, has no right to its name
        for (text, want) in [("p[v=i]", &[("a", Claim::Made), ("b", Claim::Made)][..]), ("p.b[v=i]", &[("y", Claim::Own)]), ("silu(p.b[v=i])", &[("b", Claim::Made), ("y", Claim::Own)])] {
            let (file, e) = (File::default(), expression(text));
            let made = eval(&mut checker(&file), &e).unwrap().0;
            assert_eq!(made.iter().map(|(n, c)| (n.as_str(), *c)).collect::<Vec<_>>(), want, "{text}");
        }
    }

    /// Both sides are looked at, so that mistakes in each are found.
    #[test]
    fn a_mistake_on_each_side() {
        let (file, e) = (File::default(), expression("p + s"));
        let mut c = checker(&file);
        assert!(eval(&mut c, &e).is_none());
        assert_eq!(c.errors, 2);
    }

    #[test_case("s[l=1]" => None; "before the first")]
    #[test_case("s[l=2]" => Some("two".to_string()); "the first")]
    #[test_case("s[l=3]" => Some("three".to_string()); "the last")]
    fn one_of_the_layers(text: &str) -> Option<String> {
        let (file, e) = (File::default(), expression(text));
        eval(&mut checker(&file), &e).map(|r| r.1.concat())
    }

    #[test_case(MAX_DEPTH - 1 => true; "the deepest")]
    #[test_case(MAX_DEPTH => false; "deeper")]
    fn expressions_in_expressions(depth: usize) -> bool {
        let (file, e) = (File::default(), expression("x"));
        let mut c = checker(&file);
        c.depth = depth;
        eval(&mut c, &e).is_some()
    }

    /// A new name for an axis has the size of the old one.
    #[test_case("dim t:..8" => Some("..8".to_string()); "a bound")]
    #[test_case("dim t:8\ndim u : R" => Some("`R`".to_string()); "a symbol stays")]
    #[test_case("dim t:8, u:..8" => None; "a size and a bound")]
    fn the_size_of_a_new_name(dims: &str) -> Option<String> {
        let (file, e) = (read(dims), expression("rename(x, t -> u)"));
        let mut c = checker(&file);
        eval(&mut c, &e)?;
        Some(c.said("u"))
    }
}
