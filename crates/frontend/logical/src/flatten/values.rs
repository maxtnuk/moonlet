//! Expressions that make one value.

use super::*;

impl<'a> Checker<'a> {
    /// Makes a value. `label` is what to call it if it has no name of its own.
    #[allow(clippy::too_many_arguments, reason = "a value has this many properties")]
    pub(super) fn make(&mut self, b: &mut Body, sc: &Scope, wish: Option<Wish>, label: &str, pos: Pos, made: Made, reads: Vec<usize>, make: impl Fn(&[String], &[String]) -> Compute + 'static) -> Res<Val> {
        Ok(self.make_all(b, sc, wish, label, pos, vec![made], reads, make)?.remove(0))
    }
    #[allow(clippy::too_many_arguments, reason = "a value has this many properties")]
    pub(super) fn make_all(&mut self, b: &mut Body, sc: &Scope, wish: Option<Wish>, label: &str, pos: Pos, outputs: Vec<Made>, reads: Vec<usize>, make: impl Fn(&[String], &[String]) -> Compute + 'static) -> Res<Vec<Val>> {
        if outputs.iter().any(|(a, _)| a.len() > MAX_AXES) {
            return Err(self.fail(sc, pos, format!("a value can have at most {MAX_AXES} axes")));
        }
        let wish = wish.unwrap_or_else(|| Wish { name: format!("{}{}{label}", sc.prefix, sc.line), claim: Claim::Made });
        // long names and shapes take memory
        self.spend(outputs.iter().map(|(a, _)| a.len() / 4 + wish.name.len() / 64).sum(), sc, pos)?;
        let first = b.values.len();
        b.values.extend(outputs.iter().map(|(axes, elem)| Slot { wish: wish.clone(), pos, axes: axes.clone(), elem: elem.clone(), used: false, named: false }));
        b.steps.push(Draft { outputs: (first..b.values.len()).collect(), reads, make: Box::new(make), layers: sc.layers.clone(), site: sc.site(pos) });
        Ok(outputs.into_iter().enumerate().map(|(n, (axes, elem))| Val::Tensor(Tensor { id: first + n, axes, elem: Some(elem), weight: None, parts: vec![] })).collect())
    }
    /// Notes that a value is read as it is.
    pub(super) fn whole(&mut self, sc: &Scope, b: &mut Body, t: &Tensor, pos: Pos) -> Res<()> {
        if let Some((axis, (from, to))) = t.parts.first() {
            let p = Problem::error(pos, format!("this weight has only {axis} {from} to {to}")).help(format!("use it in repeat … over {axis}[{from}..{to}]"));
            return Err(self.report(p, &sc.calls));
        }
        b.values[t.id].used = true;
        if let Some(i) = b.input_of.get(&t.id) {
            b.inputs[*i].whole = true;
        }
        Ok(())
    }
    /// One entry of an axis of an input, as an input of its own.
    pub(super) fn entry(&mut self, sc: &Scope, b: &mut Body, t: &Tensor, axis: &str, n: usize, pos: Pos) -> Res<Tensor> {
        self.can_divide(sc, pos, t, axis)?;
        let Some(&i) = b.input_of.get(&t.id) else {
            if let Some(w) = b.inputs.iter().find(|w| w.entries.values().any(|id| *id == t.id)) {
                let message = format!("{} is divided along two different axes, {} and {axis}", w.path, w.axis.as_deref().unwrap_or_default());
                return Err(self.fail(sc, pos, message));
            }
            return Err(self.fail(sc, pos, format!("a computed value with the axis {axis} cannot be divided among the layers yet. Only inputs can")));
        };
        let w = &mut b.inputs[i];
        if let Some(a) = w.axis.as_ref().filter(|a| *a != axis) {
            let message = format!("{} is divided along two different axes, {a} and {axis}", w.path);
            return Err(self.fail(sc, pos, message));
        }
        w.axis = Some(axis.to_string());
        let mut e = t.clone();
        e.axes.retain(|a| a != axis);
        e.parts.retain(|p| p.0 != axis);
        e.id = *w.entries.entry(n).or_insert(b.values.len());
        b.values[t.id].used = true;
        if e.id == b.values.len() {
            let wish = Wish { name: format!("{}_l{n}", b.values[t.id].wish.name), claim: Claim::Input };
            b.values.push(Slot { wish, pos: b.values[t.id].pos, axes: e.axes.clone(), elem: t.stored().clone(), used: false, named: false });
        }
        Ok(e)
    }

    /// The next part, which has to be one value.
    fn next(&mut self, e: &Expr, from: &mut Parts, sc: &Scope) -> Res<Val> {
        let mut all = from.next().unwrap_or(Err(Reported))?;
        if all.len() == 1 { Ok(all.remove(0)) } else { Err(self.fail(sc, e.pos, format!("one value is needed here, but this has {}", all.len()))) }
    }
    /// The next part, which has to be one tensor that is read as it is.
    pub(super) fn one(&mut self, e: &Expr, from: &mut Parts, b: &mut Body, sc: &Scope) -> Res<Tensor> {
        match self.next(e, from, sc)? {
            Val::Tensor(t) => {
                self.whole(sc, b, &t, e.pos)?;
                Ok(t)
            }
            Val::Group(g) => Err(self.fail(sc, e.pos, format!("a tensor is needed here, but this is a group of weights: {}", some(g.iter().map(|x| x.0.as_str()))))),
            Val::Stacked(..) => Err(self.fail(sc, e.pos, "a tensor is needed here, but this is one value per layer. Select one with [layer=number]")),
            Val::Unknown => Err(Reported),
        }
    }
    fn two(&mut self, a: &Expr, c: &Expr, from: &mut Parts, b: &mut Body, sc: &Scope) -> Res<(Tensor, Tensor)> {
        let (x, y) = (self.one(a, from, b, sc), self.one(c, from, b, sc));
        Ok((x?, y?))
    }
    /// The next parts, as arguments of a call.
    pub(super) fn arguments(&mut self, args: &[Expr], from: &mut Parts, sc: &Scope) -> Res<Vec<Val>> {
        let all: Vec<Res<Val>> = args.iter().map(|a| self.next(a, from, sc)).collect();
        all.into_iter().collect()
    }

    pub(super) fn eval(&mut self, e: &'a Expr, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Vec<Val>> {
        self.spend(1, sc, e.pos)?;
        if self.depth == MAX_DEPTH {
            let p = Problem::error(e.pos, format!("expressions and calls are nested more than {MAX_DEPTH} deep")).help("give a part a name on a line of its own");
            return Err(self.report(p, &sc.calls));
        }
        self.depth += 1;
        // all of them, so that mistakes in each are found
        let from = self.parts(parts(e), b, sc);
        let r = self.apply(e, from, b, sc, wish);
        self.depth -= 1;
        r
    }
    pub(super) fn parts(&mut self, all: Vec<&'a Expr>, b: &mut Body, sc: &Scope) -> Parts {
        let all: Vec<Res<Vec<Val>>> = all.into_iter().map(|e| self.eval(e, b, sc, None)).collect();
        all.into_iter()
    }
    /// Evaluates an expression whose parts are evaluated. This is not in `eval`, to need little of the stack for each
    /// expression in an expression.
    fn apply(&mut self, e: &'a Expr, mut from: Parts, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Vec<Val>> {
        let from = &mut from;
        let v = match &e.kind {
            ExprKind::Path(p) => self.path(p, sc)?,
            ExprKind::Contract { left, right, over } => self.contract(e, left, right, over, from, b, sc, wish)?,
            ExprKind::Mul(x, y) => self.matching(e, x, y, true, from, b, sc, wish)?,
            ExprKind::Add(x, y) => self.matching(e, x, y, false, from, b, sc, wish)?,
            ExprKind::Unflatten { value, from: old, to } => self.unflatten(e, value, old, to, from, b, sc, wish)?,
            ExprKind::Flatten { value, from: old, to } => self.flatten(e, value, old, to, from, b, sc, wish)?,
            ExprKind::Convert { value, to } => self.convert(e, value, to, from, b, sc, wish)?,
            ExprKind::Rename { value, from: old, to, only } => self.rename(e, value, old, to, only, from, b, sc, wish)?,
            ExprKind::Entry { value, axis, index } => self.select(e, value, axis, *index, from, b, sc, wish)?,
            ExprKind::Lookup { table, axis, ids } => {
                let (t, i) = (self.arguments(std::slice::from_ref(table), from, sc), self.one(ids, from, b, sc));
                let (t, i) = (t?.remove(0), i?);
                self.lookup(e, &t, axis.as_ref(), &i, b, sc, wish)?
            }
            ExprKind::Update { table, axis, ids, value } => self.update(e, table, axis.as_ref(), ids, value, from, b, sc, wish)?,
            ExprKind::Call { function, args, named } => return self.call(function, args, named, from, b, sc, wish),
            ExprKind::Repeat { function, layers, carried, rest, named } => return self.repeat(e.pos, function, layers, carried, rest, named, from, b, sc, wish, false),
        };
        Ok(vec![v])
    }

    fn path(&mut self, p: &[Ident], sc: &Scope) -> Res<Val> {
        let Some(first) = p.first() else { return Err(self.fail(sc, Pos::NONE, "an empty name")) };
        let Some(mut v) = sc.vars.get(first.as_str()) else {
            let mut q = Problem::error(first.pos, format!("there is no value {first}"));
            if self.functions.contains_key(first.as_str()) {
                q = q.help(format!("{first} is a function; call it as {first}(…)"));
            } else if let Some(n) = near(first.as_str(), sc.vars.keys().map(|k| k.as_str()).collect::<std::collections::BTreeSet<_>>().into_iter()) {
                q = q.help(format!("did you mean {n}?"));
            }
            return Err(self.report(q, &sc.calls));
        };
        for (i, k) in p.iter().enumerate().skip(1) {
            let so_far = || crate::print::join(&p[..i], ".");
            let fields = match v {
                Val::Group(g) => g,
                Val::Unknown => return Err(Reported),
                _ => return Err(self.fail(sc, k.pos, format!("{} is not a group of weights, so it has no {k}", so_far()))),
            };
            let Some(f) = fields.iter().find(|f| f.0 == k.as_str()) else {
                let names = || fields.iter().map(|f| f.0.as_str());
                return Err(self.unknown(&sc.calls, k.pos, format!("{} has no weight {k}. It has {}", so_far(), some(names())), k.as_str(), names()));
            };
            v = &f.1;
        }
        if let Val::Unknown = v { Err(Reported) } else { Ok(v.clone()) }
    }

    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    fn contract(&mut self, e: &Expr, left: &'a Expr, right: &'a Expr, over: &[Ident], from: &mut Parts, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Val> {
        let (x, y) = self.two(left, right, from, b, sc)?;
        let mut names: Vec<String> = vec![];
        for o in over {
            for (t, side) in [(&x, "the left side"), (&y, "the right side")] {
                if !t.axes.contains(&sc.axis(o)) {
                    return Err(self.no_axis(sc, o, side, &t.axes));
                }
            }
            if names.contains(&sc.axis(o)) {
                return Err(self.fail(sc, o.pos, format!("the axis {o} is summed over twice")));
            }
            names.push(sc.axis(o));
        }
        let mut axes: Vec<String> = x.axes.iter().filter(|a| !names.contains(a)).cloned().collect();
        let more: Vec<String> = y.axes.iter().filter(|a| !names.contains(a) && !axes.contains(a)).cloned().collect();
        axes.extend(more);
        let elem = self.computed(sc, e.pos, &[&x, &y])?;
        let label = y.weight.as_deref().or(x.weight.as_deref()).unwrap_or("dot");
        self.make(b, sc, wish, label, e.pos, (axes, elem), vec![x.id, y.id], move |_, r| Compute::Contract { left: r[0].clone(), right: r[1].clone(), over: names.clone() })
    }

    /// `*` and `+`
    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    fn matching(&mut self, e: &Expr, left: &'a Expr, right: &'a Expr, mul: bool, from: &mut Parts, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Val> {
        let (x, y) = self.two(left, right, from, b, sc)?;
        let within = |p: &Tensor, q: &Tensor| p.axes.iter().all(|a| q.axes.contains(a));
        let sign = if mul { '*' } else { '+' };
        if !within(&x, &y) && !within(&y, &x) {
            let mut p = Problem::error(e.pos, format!("{sign} needs one side to have all axes of the other. Left is {}, right is {}", shape(&x.axes), shape(&y.axes)));
            let both: Vec<&str> = x.axes.iter().filter(|a| y.axes.contains(a)).map(|a| a.as_str()).collect();
            if mul && !both.is_empty() {
                p = p.help(format!("to multiply matrices, write *[{}]", both.join(", ")));
            }
            return Err(self.report(p, &sc.calls));
        }
        let mut axes = x.axes.clone();
        axes.extend(y.axes.iter().filter(|a| !x.axes.contains(a)).cloned());
        let elem = self.computed(sc, e.pos, &[&x, &y])?;
        self.make(b, sc, wish, if mul { "mul" } else { "add" }, e.pos, (axes, elem), vec![x.id, y.id], move |_, r| {
            if mul { Compute::Mul(r[0].clone(), r[1].clone()) } else { Compute::Add(r[0].clone(), r[1].clone()) }
        })
    }

    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    fn convert(&mut self, e: &Expr, value: &Expr, to: &Elem, from: &mut Parts, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Val> {
        let t = self.one(value, from, b, sc)?;
        let stored = self.elem(to, sc)?;
        self.can_store(&stored, &t.axes, "the value", to.dtype.pos, sc)?;
        let elem = stored.clone();
        self.make(b, sc, wish, to.dtype.as_str(), e.pos, (t.axes.clone(), stored), vec![t.id], move |_, r| Compute::Convert { input: r[0].clone(), to: elem.clone() })
    }

    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    fn rename(&mut self, e: &Expr, value: &Expr, axis: &Ident, to: &Ident, only: &Condition, from: &mut Parts, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Val> {
        let t = self.one(value, from, b, sc)?;
        let (old, new) = (sc.axis(axis), sc.axis(to));
        if !t.axes.contains(&old) {
            return Err(self.no_axis(sc, axis, "the value", &t.axes));
        }
        if t.axes.contains(&new) {
            return Err(self.fail(sc, to.pos, format!("the value has an axis {new} already: {}", shape(&t.axes))));
        }
        match (self.bounds.get(&old).copied(), self.known(&new)) {
            (Some(max), false) => drop(self.bounds.insert(new.clone(), max)),
            (before, _) if before != self.bounds.get(&new).copied() && self.known(&old) && self.known(&new) => {
                let (was, is) = (self.said(&old), self.said(&new));
                let p = Problem::error(to.pos, format!("{old} has the size {was}, so it cannot be renamed to {new}, which has the size {is}"));
                return Err(self.report(p.help("give both the same size or the same upper bound, or use another name"), &sc.calls));
            }
            _ => {}
        }
        match (self.sizes.get(&old).copied(), self.sizes.get(&new).copied()) {
            (Some(n), Some(m)) if n != m => {
                let p = Problem::error(to.pos, format!("{old} has the size {n}, so it cannot be renamed to {new}, which has the size {m}"));
                return Err(self.report(p.help(format!("use another name, or say it in the call: {}(…, {to}=<another axis>)", sc.calls.last().map_or("f", |c| &c.0))), &sc.calls));
            }
            (Some(n), None) if !self.symbolic.contains(&new) => drop(self.sizes.insert(new.clone(), n)),
            _ => {}
        }
        let mut reads = vec![t.id];
        let until = match &only.until {
            None => None,
            Some(Bound::Axis(a)) => {
                let a_here = sc.axis(a);
                if a_here != old && !self.known(&a_here) {
                    return Err(self.unknown(&sc.calls, a.pos, format!("there is no axis {a}"), &a_here, t.axes.iter().map(|x| x.as_str())));
                }
                Some((a_here, false))
            }
            Some(Bound::Entry { value, axis }) => {
                let Val::Tensor(v) = self.path(std::slice::from_ref(value), sc)? else { return Err(self.fail(sc, value.pos, format!("{value} is not a tensor"))) };
                if v.axes != [sc.axis(axis)] {
                    return Err(self.fail(sc, axis.pos, format!("{value}[{axis}] has to be one number, but {value} is {}", shape(&v.axes))));
                }
                self.whole(sc, b, &v, value.pos)?;
                reads.push(v.id);
                Some((sc.axis(axis), true))
            }
        };
        if let Some(s) = only.same.as_ref().filter(|s| self.has_dims && !self.known(&sc.axis(s))) {
            return Err(self.fail(sc, s.pos, format!("there is no axis {s} in a dim line")));
        }
        let same = only.same.as_ref().map(|s| sc.axis(s));
        let axes = t.axes.iter().map(|a| if *a == old { new.clone() } else { a.clone() }).collect();
        let mut elem = t.stored().clone();
        elem.along.iter_mut().filter(|a| a.as_str() == old).for_each(|a| *a = Name::new(&new).expect("the names of axes are names in the IR too"));
        self.make(b, sc, wish, &new.clone(), e.pos, (axes, elem), reads, move |_, r| Compute::Rename {
            input: r[0].clone(),
            from: old.clone(),
            to: new.clone(),
            until: until.clone().map(|(axis, entry)| if entry { Until::Entry { value: r[1].clone(), axis } } else { Until::Axis(axis) }),
            same: same.clone(),
        })
    }

    /// `x[layer=3]`
    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    fn select(&mut self, e: &Expr, value: &'a Expr, axis: &Ident, n: usize, from: &mut Parts, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Val> {
        let a = sc.axis(axis);
        let v = self.arguments(std::slice::from_ref(value), from, sc)?.remove(0);
        if let Some(size) = self.sizes.get(&a).filter(|size| n >= **size) {
            let message = format!("{a} has the entries 0 to {}, so there is no {n}", size - 1);
            return Err(self.fail(sc, axis.pos, message));
        }
        match &v {
            Val::Tensor(t) => {
                if !t.axes.contains(&a) {
                    return Err(self.no_axis(sc, axis, "the value", &t.axes));
                }
                self.not_bounded(sc, axis, &a, "read at one entry")?;
                self.can_divide(sc, axis.pos, t, &a)?;
                self.whole(sc, b, t, e.pos)?;
                let axes = t.axes.iter().filter(|x| **x != a).cloned().collect();
                self.make(b, sc, wish, "at", e.pos, (axes, t.stored().clone()), vec![t.id], move |_, r| Compute::Entry { input: r[0].clone(), axis: a.clone(), index: n })
            }
            // weights of one layer: each tensor is an input of its own
            Val::Group(_) => map(&v, "", &mut |path, t| {
                if !t.axes.contains(&a) {
                    return Err(self.fail(sc, axis.pos, format!("the weight {} has no axis {a}: {}", path.trim_start_matches('.'), shape(&t.axes))));
                }
                if let Some((_, (from, to))) = t.parts.iter().find(|p| p.0 == a && (n < p.1.0 || n > p.1.1)) {
                    return Err(self.fail(sc, axis.pos, format!("these weights have only {a} {from} to {to}")));
                }
                self.entry(sc, b, t, &a, n, axis.pos)
            }),
            Val::Stacked(first, all) => match n.checked_sub(*first).and_then(|k| all.get(k)) {
                Some(Val::Unknown) => Err(Reported),
                Some(v) => Ok(v.clone()),
                None => Err(self.fail(sc, axis.pos, format!("there are only the layers {first} to {}", first + all.len() - 1))),
            },
            Val::Unknown => Err(Reported),
        }
    }

    /// Of a group, in each of its tensors.
    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    fn lookup(&mut self, e: &Expr, v: &Val, axis: Option<&Ident>, ids: &Tensor, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Val> {
        let t = match v {
            Val::Tensor(t) => t,
            Val::Group(g) => {
                let all = g.iter().map(|(n, v)| Ok((n.clone(), self.lookup(e, v, axis, ids, b, sc, None)?))).collect::<Res<_>>()?;
                return Ok(Val::Group(Rc::new(all)));
            }
            Val::Stacked(..) => return Err(self.fail(sc, e.pos, "this is one value per layer. Select one with [layer=number]")),
            Val::Unknown => return Err(Reported),
        };
        self.whole(sc, b, t, e.pos)?;
        let a = match (axis, t.axes.first()) {
            (Some(a), _) if t.axes.contains(&sc.axis(a)) => sc.axis(a),
            (Some(a), _) => return Err(self.no_axis(sc, a, "the table", &t.axes)),
            (None, Some(first)) => {
                self.warn(e.pos, format!("the axis to look up is missing. It is taken to be {first}: write [{first}=…]"));
                first.clone()
            }
            (None, None) => return Err(self.fail(sc, e.pos, "a value without axes cannot be looked up")),
        };
        let rest: Vec<String> = t.axes.iter().filter(|x| **x != a).cloned().collect();
        if let Some(x) = rest.iter().find(|x| ids.axes.contains(x)) {
            return Err(self.fail(sc, e.pos, format!("the table {} and the numbers {} both have the axis {x}", shape(&t.axes), shape(&ids.axes))));
        }
        if b.input_of.contains_key(&t.id) {
            // readers of the flat text may take the first axis of a table to be the one that is looked up
            b.values[t.id].axes.sort_by_key(|x| *x != a);
        }
        self.positions(sc, e.pos, ids, &a)?;
        let elem = self.computed(sc, e.pos, &[t])?;
        let axes = ids.axes.iter().cloned().chain(rest).collect();
        let v = self.make(b, sc, wish, t.weight.as_deref().unwrap_or("lookup"), e.pos, (axes, elem), vec![t.id, ids.id], move |_, r| Compute::Lookup { table: r[0].clone(), axis: a.clone(), ids: r[1].clone() })?;
        // weights that were looked up are still called by their name
        Ok(if let Val::Tensor(x) = v { Val::Tensor(Tensor { weight: t.weight.clone(), ..x }) } else { v })
    }

    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    fn update(&mut self, e: &Expr, table: &'a Expr, axis: Option<&Ident>, ids: &'a Expr, value: &'a Expr, from: &mut Parts, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Val> {
        let (t, i, v) = (self.one(table, from, b, sc), self.one(ids, from, b, sc), self.one(value, from, b, sc));
        let (t, i, v) = (t?, i?, v?);
        let a = match (axis, t.axes.first()) {
            (Some(a), _) if t.axes.contains(&sc.axis(a)) => sc.axis(a),
            (Some(a), _) => return Err(self.no_axis(sc, a, "the table", &t.axes)),
            (None, Some(first)) => {
                self.warn(e.pos, format!("the axis to write along is missing. It is taken to be {first}: write [{first}=… <- …]"));
                first.clone()
            }
            (None, None) => return Err(self.fail(sc, e.pos, "a value without axes has no entries to replace")),
        };
        let want: Vec<String> = i.axes.iter().chain(t.axes.iter().filter(|x| **x != a)).cloned().collect();
        if !same_axes(&want, &v.axes) {
            return Err(self.fail(sc, value.pos, format!("the entries to write should be {}, but are {}", shape(&want), shape(&v.axes))));
        }
        self.positions(sc, ids.pos, &i, &a)?;
        let elem = self.computed(sc, e.pos, &[&t, &v])?;
        if elem != *t.stored() {
            return Err(self.unfit(sc, e.pos, format!("the table is {} and the entries to write are {elem}", t.stored()), &format!("write convert(…, to={elem}) for the table")));
        }
        self.make(b, sc, wish, "update", e.pos, (t.axes.clone(), elem), vec![t.id, i.id, v.id], move |_, r| Compute::Update { table: r[0].clone(), axis: a.clone(), ids: r[1].clone(), value: r[2].clone() })
    }
}
