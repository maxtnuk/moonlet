//! Calls and repeats.

use super::*;

impl<'a> Checker<'a> {
    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    pub(super) fn call(&mut self, name: &'a Ident, args: &'a [Expr], named: &[Named], from: &mut Parts, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Vec<Val>> {
        if let Some(g) = self.functions.get(name.as_str()).copied() {
            self.can_call(g, name.pos, args.len(), sc)?;
            let args = self.arguments(args, from, sc)?;
            let axes = self.bind(g, name.pos, named, sc)?;
            let base = format!("{}{name}", sc.prefix);
            let n = b.prefixes.entry(base.clone()).and_modify(|n| *n += 1).or_insert(1);
            let base = if *n == 1 { base } else { format!("{base}_{n}") };
            let wish = wish.or(Some(Wish { name: base.clone(), claim: Claim::Called }));
            let inner = self.inside(g, name.pos, args, axes, base + "_", sc)?;
            return self.body(g, b, inner, wish);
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
        let t = self.one(arg, from, b, sc)?;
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
        self.make_all(b, sc, wish, name.as_str(), name.pos, made, vec![t.id], move |_, r| Compute::Op { name: name_.clone(), input: r[0].clone(), axis: axis.clone(), new_axis: new_axis.clone(), decimal: decimal.clone() })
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
    fn inside(&mut self, g: &Function, pos: Pos, args: Vec<Val>, axes: Rc<HashMap<String, String>>, prefix: String, sc: &Scope) -> Res<Scope> {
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

    /// `ffn=wide` in a call: how the axes of the function are called here.
    fn bind(&mut self, g: &Function, pos: Pos, named: &[Named], sc: &Scope) -> Res<Rc<HashMap<String, String>>> {
        if named.is_empty() {
            return Ok(sc.axes.clone());
        }
        let mut used = std::collections::BTreeSet::new();
        let mut todo = vec![g];
        let mut seen = HashSet::new();
        while let Some(g) = todo.pop() {
            if seen.insert(g.name.as_str()) {
                self.axes_of(g, &mut used);
                todo.extend(calls(g).into_iter().filter_map(|c| self.functions.get(c).copied()));
            }
        }
        self.spend(seen.len(), sc, pos)?;
        let mut m = (*sc.axes).clone();
        for n in named {
            let inner = n.name.as_str();
            let NamedValue::Axis(axis) = &n.value else {
                return Err(self.fail(sc, n.name.pos, format!("{n} does not make sense for the function {}. Write {inner}=<axis>", g.name)));
            };
            let outer = axis.as_str();
            if !used.contains(inner) {
                return Err(self.unknown(&sc.calls, n.name.pos, format!("{} uses no axis {inner}. It uses {}", g.name, some(used.iter().map(|x| x.as_str()))), inner, used.iter().map(|x| x.as_str())));
            }
            if inner != outer && used.contains(outer) && !named.iter().any(|x| x.name.as_str() == outer) {
                let p = Problem::error(n.name.pos, format!("{n} would mix two axes, because {} already uses {outer} for another one", g.name));
                return Err(self.report(p.help(format!("give that one another name too: {outer}=<another axis>")), &sc.calls));
            }
            m.insert(inner.to_string(), sc.axis(axis));
        }
        Ok(Rc::new(m))
    }
    /// The axes that a function itself mentions, also through the types of its inputs.
    fn axes_of(&self, g: &Function, used: &mut std::collections::BTreeSet<String>) {
        let mut add = |a: &Ident| {
            used.insert(a.to_string());
        };
        let mut types: Vec<&Type> = g.inputs.iter().filter_map(|x| x.ty.as_ref()).chain(&g.returns).collect();
        for s in &g.body {
            match &s.kind {
                StatementKind::Let { ty, .. } => types.extend(ty),
                StatementKind::Stack { axis, .. } => add(axis),
                StatementKind::Return { .. } => {}
            }
            for e in expressions(&s.kind) {
                walk(e, &mut |e| match &e.kind {
                    ExprKind::Contract { over, .. } => over.iter().for_each(&mut add),
                    ExprKind::Unflatten { from, to, .. } => to.iter().map(|a| &a.axis).chain([from]).for_each(&mut add),
                    ExprKind::Flatten { from, to, .. } => from.iter().chain([to]).for_each(&mut add),
                    ExprKind::Convert { to: Elem { along: Some(a), .. }, .. } => add(a),
                    ExprKind::Rename { from, to, .. } => [from, to].into_iter().for_each(&mut add),
                    ExprKind::Entry { axis, .. } | ExprKind::Lookup { axis: Some(axis), .. } | ExprKind::Update { axis: Some(axis), .. } => add(axis),
                    ExprKind::Call { named, .. } => named.iter().filter_map(|n| n.axis()).for_each(&mut add),
                    ExprKind::Repeat { layers, named, .. } => named.iter().filter_map(|n| n.axis()).chain([&layers.axis]).for_each(&mut add),
                    _ => {}
                });
            }
        }
        let mut seen = HashSet::new();
        while let Some(t) = types.pop() {
            match t {
                Type::Shape(_, axes, elem) => axes.iter().map(|a| &a.axis).chain(elem.iter().filter_map(|e| e.along.as_ref())).for_each(&mut add),
                Type::Params { name, axes, elem, over } => {
                    axes.iter().map(|(_, b)| b).chain(elem.iter().filter_map(|e| e.along.as_ref())).chain(over.iter().map(|l| &l.axis)).for_each(&mut add);
                    if let Some(p) = self.groups.get(name.as_str()).filter(|_| seen.insert(name.as_str())) {
                        types.extend(p.fields.iter().map(|f| &f.ty));
                    }
                }
            }
        }
    }

    /// Calls a function for every layer. `stacked`: the result has all layers, as `shift` in older files says.
    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    pub(super) fn repeat(&mut self, pos: Pos, function: &Ident, layers: &Layers, carried: &'a [Expr], rest: &'a [Expr], named: &[Named], from: &mut Parts, b: &mut Body, sc: &Scope, wish: Option<Wish>, stacked: bool) -> Res<Vec<Val>> {
        let Some(g) = self.functions.get(function.as_str()).copied() else {
            let all: Vec<&str> = self.functions.keys().copied().collect();
            return Err(self.unknown(&sc.calls, function.pos, format!("there is no function {function} to repeat"), function.as_str(), all.into_iter()));
        };
        self.can_call(g, function.pos, carried.len() + rest.len(), sc)?;
        let axis = sc.axis(&layers.axis);
        let (first_layer, to) = self.range(layers, sc)?;
        let axes = self.bind(g, function.pos, named, sc)?;
        let (cur, others) = (self.arguments(carried, from, sc), self.arguments(rest, from, sc));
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
                plain &= t.parts.is_empty() && (!t.axes.contains(&axis) || b.input_of.contains_key(&t.id));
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
        let keep = !self.options.unroll && !b.repeated && full && plain && cur.len() == 1 && returns == Some(1);
        let base = wish.unwrap_or_else(|| Wish { name: format!("{}{function}", sc.prefix), claim: Claim::Called });
        if keep {
            return self.keep(pos, g, function.pos, &axis, to, &cur[0], &others, axes, b, sc, base, stacked);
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
                    v => map(v, "", &mut |_, t| if t.axes.contains(&axis) { self.entry(sc, b, t, &axis, l, pos) } else { Ok(t.clone()) })?,
                });
            }
            let prefix = format!("{}{function}_l{l}", sc.prefix);
            let n = b.prefixes.entry(prefix.clone()).and_modify(|n| *n += 1).or_insert(1);
            let prefix = if *n == 1 { prefix } else { format!("{prefix}_{n}") };
            let wish = Wish { name: prefix.clone(), claim: Claim::Called };
            let mut inner = self.inside(g, function.pos, args, axes.clone(), prefix + "_", sc)?;
            inner.layers.push((axis.clone(), l));
            let mut r = self.body(g, b, inner, Some(wish))?;
            if r.len() < cur.len() {
                return Err(self.fail(sc, pos, format!("{function} returns {}, but {} go from layer to layer", r.len(), cur.len())));
            }
            let more = r.split_off(cur.len());
            for (want, v) in cur.iter().zip(&r) {
                self.fits(want, v, pos, &format!("what {function} returns for the next layer"), sc)?;
            }
            extra.push(more);
            results.extend(r.first().cloned());
            cur = r;
        }
        if stacked {
            return Ok(vec![Val::Stacked(from, Rc::new(results))]);
        }
        for k in 0..extra[0].len() {
            cur.push(Val::Stacked(from, Rc::new(extra.iter().map(|v| v[k].clone()).collect())));
        }
        Ok(cur)
    }

    /// A repeated function that stays a function.
    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    fn keep(&mut self, pos: Pos, g: &'a Function, called: Pos, axis: &str, last: usize, first: &Val, others: &[Val], axes: Rc<HashMap<String, String>>, b: &mut Body, sc: &Scope, wish: Wish, stacked: bool) -> Res<Vec<Val>> {
        let Val::Tensor(first) = first else { return Err(Reported) };
        self.whole(sc, b, first, pos)?;
        let mut given = vec![];
        others.iter().for_each(|v| leaves(v, "", &mut |_, t| given.push(t.clone())));
        let one_layer = |v: &Val| map(v, "", &mut |_, t| Ok(Tensor { axes: t.axes.iter().filter(|a| *a != axis).cloned().collect(), ..t.clone() }));
        let mut args = vec![Val::Tensor(first.clone())];
        for v in others {
            args.push(one_layer(v)?);
        }
        // checks the types of the inputs
        let mut inner = self.inside(g, called, args.clone(), axes, String::new(), sc)?;
        (inner.called, inner.vars) = (false, HashMap::new());
        let (name, results, parts) = self.function(g, args, inner, true)?;
        // a repeat in `g` gives its layers single entries. These are inputs of their own, so they are given one by one
        let mut reads = vec![first.id];
        for (t, parts) in given.iter().zip(&parts[1..]) {
            for part in parts {
                reads.push(match part {
                    None => {
                        self.whole(sc, b, t, pos)?;
                        t.id
                    }
                    Some((axis, n)) => self.entry(sc, b, t, axis, *n, pos)?.id,
                });
            }
        }
        let result = Val::Tensor(results.into_iter().next().ok_or(Reported)?);
        self.fits(&Val::Tensor(first.clone()), &result, pos, &format!("what {} returns for the next layer", g.name), sc)?;
        let all_axes: Vec<String> = std::iter::once(axis.to_string()).chain(first.axes.iter().cloned()).collect();
        let all_wish = if stacked { wish.clone() } else { Wish { name: format!("{}_layers", wish.name), claim: Claim::Made } };
        let a = axis.to_string();
        let all = self.make(b, sc, Some(all_wish), "", pos, (all_axes, first.stored().clone()), reads, move |_, r| Compute::Repeat { function: name.clone(), axis: a.clone(), first: r[0].clone(), args: r[1..].to_vec() })?;
        let (Val::Tensor(t), false) = (&all, stacked) else { return Ok(vec![all]) };
        self.whole(sc, b, t, pos)?;
        let a = axis.to_string();
        Ok(vec![self.make(b, sc, Some(wish), "", pos, (first.axes.clone(), first.stored().clone()), vec![t.id], move |_, r| Compute::Entry { input: r[0].clone(), axis: a.clone(), index: last })?])
    }
}
