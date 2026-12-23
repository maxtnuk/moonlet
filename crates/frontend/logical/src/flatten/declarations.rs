//! What a file declares: axes, types and weights.

use super::value::{leaves, map, Tensor, Val};
use super::body::Scope;
use super::report::quoted;
use super::{Checker, Reported, Res, MAX_AXES, MAX_GROUPS, MAX_WORK};
use crate::syntax::walk::{expressions, walk};
use crate::ops;
use crate::error::Problem;
use crate::syntax::{DimSize, ExprKind, File, Function, Ident, ItemKind, Layers, NamedValue, Pos, StatementKind, Type};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

/// The axes that the bodies of the functions make.
fn made(file: &File) -> HashSet<&str> {
    let mut all = HashSet::new();
    for s in file.items.iter().filter_map(|i| if let ItemKind::Function(g) = &i.kind { Some(&g.body) } else { None }).flatten() {
        for e in expressions(&s.kind) {
            walk(e, &mut |e| match &e.kind {
                ExprKind::Unflatten { to, .. } | ExprKind::Cut { to, .. } => all.extend(to.iter().map(|a| a.axis.as_str())),
                ExprKind::Flatten { to, .. } | ExprKind::Join { to, .. } | ExprKind::Rename { to, .. } => drop(all.insert(to.as_str())),
                ExprKind::Call { named, .. } => all.extend(named.iter().filter_map(|n| if let NamedValue::NewAxis { axis, .. } = &n.value { Some(axis.as_str()) } else { None })),
                _ => {}
            });
        }
    }
    all
}

impl<'a> Checker<'a> {
    /// What can be checked without following calls.
    pub(super) fn declarations(&mut self) {
        let file = self.file;
        // the types of weights and inputs, and those that functions say of the values they make
        let (mut types, mut said) = (vec![], vec![]);
        for i in &file.items {
            match &i.kind {
                ItemKind::Dims(all) => {
                    self.has_dims = true;
                    for d in all {
                        let a = d.axis.as_str();
                        match &d.size {
                            DimSize::Known(n) => drop(self.size(&d.axis, a, *n)),
                            DimSize::UpTo(n) if !self.known(a) => drop(self.bounds.insert(a.to_string(), *n)),
                            DimSize::UpTo(n) if self.bounds.get(a) == Some(n) => {}
                            DimSize::UpTo(n) => {
                                let before = self.said(a);
                                self.two_sizes(d.axis.pos, a, &before, &format!("..{n}"));
                            }
                            DimSize::Symbolic(s) if !self.sizes.contains_key(a) && !self.bounds.contains_key(a) && self.symbolic.insert(a.to_string()) => self.flat.symbolic.push((a.to_string(), s.clone())),
                            DimSize::Symbolic(s) => {
                                let before = self.said(a);
                                self.two_sizes(d.axis.pos, a, &before, &quoted(s));
                            }
                        }
                    }
                }
                ItemKind::Params(p) => {
                    if self.groups.insert(p.name.as_str(), p).is_some() {
                        self.report(Problem::error(p.name.pos, format!("there are two params {}", p.name)), &[]);
                    }
                    self.distinct(p.fields.iter().flat_map(|f| &f.names), "weights");
                    types.extend(p.fields.iter().map(|f| &f.ty));
                }
                ItemKind::Op(pos, def) => {
                    if self.operations.insert(def.name(), def.clone()).is_some() {
                        self.report(Problem::error(*pos, format!("there are two op lines for {}", def.name())).help("leave out one of them"), &[]);
                    }
                }
                ItemKind::Function(g) => {
                    if self.functions.insert(g.name.as_str(), g).is_some() {
                        self.report(Problem::error(g.name.pos, format!("there are two functions {}", g.name)), &[]);
                    }
                    if ops::standard().contains_key(g.name.as_str()) {
                        self.warn(g.name.pos, format!("{} is also an operation. In this file it means this function", g.name));
                    }
                    self.distinct(g.inputs.iter().map(|x| &x.name), "inputs");
                    types.extend(g.inputs.iter().filter_map(|x| x.ty.as_ref()));
                    said.extend(g.returns.iter().chain(g.body.iter().filter_map(|s| if let StatementKind::Let { ty, .. } = &s.kind { ty.as_ref() } else { None })));
                    self.returns_last(g);
                }
                ItemKind::Storage(pos, _) => self.warn(*pos, "this describes how weights are stored. It has no effect".to_string()),
            }
        }
        for i in &file.items {
            if let ItemKind::Op(pos, def) = &i.kind && self.functions.contains_key(def.name()) {
                self.report(Problem::error(*pos, format!("there is also a function {}, so a call could mean either", def.name())).help("choose another name for one of them"), &[]);
            }
        }
        for t in types.iter().chain(&said) {
            if let Type::Shape(_, axes, _) = t {
                axes.iter().filter_map(|a| Some((&a.axis, a.size?))).for_each(|(a, n)| drop(self.size(a, a.as_str(), n)));
            }
        }
        // An axis that a body makes has no size yet. What a function says of its values is looked at again when they are there.
        let made = made(file);
        said.retain(|t| !matches!(t, Type::Shape(_, axes, _) if axes.iter().any(|a| made.contains(a.axis.as_str()) && !self.known(a.axis.as_str()))));
        types.extend(said);
        // all other sizes are known now, so the types themselves can be checked, also those that nothing uses
        let sc = self.scope("");
        for t in types {
            if self.val(t, &sc, 0).is_err() && self.work > MAX_WORK {
                return;
            }
        }
        self.work = 0;
    }
    fn distinct<'b>(&mut self, names: impl Iterator<Item = &'b Ident>, what: &str) {
        let mut seen = HashSet::new();
        for n in names {
            if !seen.insert(n.as_str()) {
                self.report(Problem::error(n.pos, format!("there are two {what} {n}")), &[]);
            }
        }
    }
    fn returns_last(&mut self, g: &Function) {
        let returns: Vec<usize> = g.body.iter().enumerate().filter(|(_, s)| matches!(s.kind, StatementKind::Return { .. })).map(|(n, _)| n).collect();
        match returns.first() {
            None => drop(self.report(Problem::error(g.name.pos, format!("the function {} returns nothing", g.name)).help("end it with a line 'return …'"), &[])),
            Some(n) if n + 1 < g.body.len() => {
                if let StatementKind::Return { pos, .. } = g.body[*n].kind {
                    self.report(Problem::error(pos, format!("the lines after this one are not reached: return ends the function {}", g.name)), &[]);
                }
            }
            _ => {}
        }
    }
    /// Notes the size of an axis.
    pub(super) fn size(&mut self, at: &Ident, axis: &str, n: usize) -> Res<()> {
        match self.sizes.get(axis) {
            _ if n == 0 => Err(self.report(Problem::error(at.pos, "a size has to be at least 1"), &[])),
            Some(m) if *m != n => Err(self.two_sizes(at.pos, axis, &m.to_string(), &n.to_string())),
            None if self.known(axis) => Err(self.two_sizes(at.pos, axis, &self.said(axis), &n.to_string())),
            Some(_) => Ok(()),
            None => {
                self.sizes.insert(axis.to_string(), n);
                Ok(())
            }
        }
    }
    /// In the order of the file.
    fn two_sizes(&mut self, pos: Pos, axis: &str, before: &str, now: &str) -> Reported {
        let mut p = Problem::error(pos, format!("the axis {axis} has two sizes: {before} and {now}")).help("write the size once, in a dim line");
        if let Some(s) = [before, now].into_iter().find(|s| s.starts_with('\'')) {
            p = p.help(format!("{s} stands for a size that is not known"));
        }
        self.report(p, &[])
    }
    /// What the dim line of an axis says in place of a number: `'R'`.
    fn symbol(&self, axis: &str) -> String {
        quoted(self.flat.symbolic.iter().find(|(a, _)| a == axis).map_or("", |(_, s)| s))
    }
    /// The size of an axis, as the file says it.
    pub(super) fn said(&self, axis: &str) -> String {
        match (self.sizes.get(axis), self.bounds.get(axis)) {
            (Some(n), _) => n.to_string(),
            (None, Some(n)) => format!("..{n}"),
            (None, None) => self.symbol(axis),
        }
    }
    pub(super) fn known(&self, axis: &str) -> bool {
        self.sizes.contains_key(axis) || self.bounds.contains_key(axis) || self.symbolic.contains(axis)
    }

    pub(super) fn scope(&self, function: &str) -> Scope {
        Scope { vars: HashMap::new(), prefix: String::new(), line: String::new(), axes: Rc::default(), calls: vec![(function.to_string(), Pos::NONE)], led: Arc::default(), called: false, layers: vec![] }
    }

    /// The value that a type describes. Its tensors have no index yet.
    pub(super) fn val(&mut self, t: &Type, sc: &Scope, depth: usize) -> Res<Val> {
        match t {
            Type::Shape(pos, all, elem) => {
                self.spend(1, sc, *pos)?;
                if all.len() > MAX_AXES {
                    return Err(self.fail(sc, *pos, format!("a value can have at most {MAX_AXES} axes")));
                }
                let mut axes: Vec<String> = vec![];
                for a in all {
                    let here = sc.axis(&a.axis);
                    if axes.contains(&here) {
                        return Err(self.fail(sc, a.axis.pos, format!("the axis {here} is twice in one shape")));
                    }
                    if !self.known(&here) {
                        let message = format!("the size of the axis {here} is not known");
                        if self.has_dims {
                            let all: Vec<String> = self.sizes.keys().chain(self.bounds.keys()).chain(&self.symbolic).cloned().collect();
                            return Err(self.unknown(&sc.calls, a.axis.pos, message + ": it is not in a dim line", &here, all.iter().map(|x| x.as_str())));
                        }
                        self.warn(a.axis.pos, message);
                    }
                    axes.push(here);
                }
                let elem = match elem {
                    Some(e) => {
                        let stored = self.elem(e, sc)?;
                        self.can_store(&stored, &axes, "this", e.dtype.pos, sc)?;
                        Some(stored)
                    }
                    None => None,
                };
                Ok(Val::Tensor(Tensor { id: usize::MAX, axes, elem, weight: None, parts: vec![] }))
            }
            Type::Params { name, axes, elem, over } => {
                self.spend(1, sc, name.pos)?;
                let Some(group) = self.groups.get(name.as_str()).copied() else {
                    let all: Vec<&str> = self.groups.keys().copied().collect();
                    return Err(self.unknown(&sc.calls, name.pos, format!("there are no params {name}"), name.as_str(), all.into_iter()));
                };
                if depth == MAX_GROUPS {
                    return Err(self.fail(sc, name.pos, format!("params are nested more than {MAX_GROUPS} deep. Does {name} contain itself?")));
                }
                let mut inner = sc.clone();
                if !axes.is_empty() {
                    let mut m = (*sc.axes).clone();
                    axes.iter().for_each(|(a, b)| drop(m.insert(a.to_string(), sc.axis(b))));
                    inner.axes = Rc::new(m);
                }
                let over = match over {
                    Some(l) => {
                        let (axis, range) = (sc.axis(&l.axis), self.range(l, sc)?);
                        let all = self.sizes.get(&axis) == Some(&(range.1 - range.0 + 1));
                        Some((axis, range, all, l))
                    }
                    None => None,
                };
                let mut fields = vec![];
                for f in &group.fields {
                    let mut v = self.val(&f.ty, &inner, depth + 1)?;
                    self.weights_have_sizes(&f.ty, &v, name, sc)?;
                    if let Some((axis, range, all, l)) = &over {
                        v = map(&v, "", &mut |_, t| {
                            if t.axes.contains(axis) {
                                return Err(self.fail(sc, l.axis.pos, format!("the weights in {name} have the axis {axis} already")));
                            }
                            let mut t = t.clone();
                            t.axes.insert(0, axis.clone());
                            if !all {
                                t.parts.push((axis.clone(), *range));
                            }
                            Ok(t)
                        })?;
                    }
                    if f.names.len() > 1 {
                        let mut n = 0;
                        leaves(&v, "", &mut |_, _| n += 1);
                        self.spend(n * (f.names.len() - 1), sc, f.names[0].pos)?;
                    }
                    fields.extend(f.names.iter().map(|n| (n.to_string(), v.clone())));
                }
                let group = Val::Group(Rc::new(fields));
                let Some(e) = elem else { return Ok(group) };
                let stored = self.elem(e, sc)?;
                map(&group, name.as_str(), &mut |path, t| {
                    if t.elem.is_none() {
                        self.can_store(&stored, &t.axes, path, e.dtype.pos, sc)?;
                    }
                    Ok(Tensor { elem: t.elem.clone().or(Some(stored.clone())), ..t.clone() })
                })
            }
        }
    }
    /// Weights are the same in every run, so none of their axes can have only an upper bound.
    fn weights_have_sizes(&mut self, ty: &Type, v: &Val, group: &Ident, sc: &Scope) -> Res<()> {
        let (Type::Shape(pos, all, _), Val::Tensor(t)) = (ty, v) else { return Ok(()) };
        let Some((k, max)) = t.axes.iter().enumerate().find_map(|(k, a)| Some((k, *self.bounds.get(a)?))) else { return Ok(()) };
        let a = &t.axes[k];
        let p = Problem::error(all.get(k).map_or(*pos, |x| x.axis.pos), format!("the weights in {group} have the axis {a}, whose size is known only when the program starts: ..{max}"));
        Err(self.report(p.help(format!("weights have one size in all runs: write a number in the dim line of {a}, or give the weights another axis")), &sc.calls))
    }
    /// First and last layer.
    pub(super) fn range(&mut self, l: &Layers, sc: &Scope) -> Res<(usize, usize)> {
        let axis = sc.axis(&l.axis);
        let Some(&n) = self.sizes.get(&axis) else {
            if let Some(max) = self.bounds.get(&axis) {
                let p = Problem::error(l.axis.pos, format!("the number of layers has to be known when the model is compiled, but the size of {axis} is only bounded: ..{max}"));
                return Err(self.report(p.help(format!("write a number in the dim line of {axis}")), &sc.calls));
            }
            if self.symbolic.contains(&axis) {
                let p = Problem::error(l.axis.pos, format!("the number of layers is not known: the size of {axis} is {}, which is not a number", self.symbol(&axis)));
                return Err(self.report(p.help(format!("write a number in the dim line of {axis}")), &sc.calls));
            }
            let all: Vec<String> = self.sizes.keys().cloned().collect();
            return Err(self.unknown(&sc.calls, l.axis.pos, format!("the number of layers is not known: the axis {axis} has no size"), &axis, all.iter().map(|x| x.as_str())));
        };
        let (a, b) = l.range.unwrap_or((0, n - 1));
        if a > b || b >= n {
            let p = Problem::error(l.axis.pos, format!("{axis}[{a}..{b}] is outside of {axis}, which goes from 0 to {}", n - 1)).help("a range includes its last number");
            return Err(self.report(p, &sc.calls));
        }
        Ok((a, b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flatten::tests::{checker, messages, ok, read};
    use test_case::test_case;

    #[test_case("dim a:..8, a:..8" => 0; "one bound twice")]
    #[test_case("dim a:4, a:..4" => 1; "a size and a bound")]
    #[test_case("dim a : R\ndim a:..4" => 1; "a symbol and a bound")]
    fn an_axis_twice(text: &str) -> usize {
        let file = read(text);
        checker(&file).problems.len()
    }

    #[test]
    fn one_layer() {
        let file = read("dim layer:4");
        let mut c = checker(&file);
        let sc = c.scope("f");
        let last = Layers { axis: Ident::new("layer").unwrap(), range: Some((3, 3)) };
        assert_eq!(ok(c.range(&last, &sc)), (3, 3));
    }

    const TOP: &str = "op top x{*, over} -> {*, k} whole over, k <= over";

    /// What a function says of its values can have an axis that a body makes, whose size is in no `dim` line.
    #[test_case("f(x : {t, h}) -> {t, a, b}:\n  return unflatten(x, h -> a:2, b)"; "unflatten")]
    #[test_case("f(x : {t, h}) -> {all}:\n  return flatten(x, t, h -> all)"; "flatten")]
    #[test_case("f(x : {t, h}) -> {t, g}:\n  return rename(x, h -> g)"; "rename")]
    #[test_case("f(x : {t, h}) -> {t, best}:\n  return top(x, over=h, k=best:2)"; "an operation of the file")]
    #[test_case("f(x : {t, h}):\n  y : {t, g} = rename(silu(x), h -> g)\n  return y"; "a line")]
    #[test_case("f(x) -> {t, g}:\n  return rename(x, h -> g)\nmain(x : {t, h}) -> {t, g}:\n  return f(x)"; "a function that is called")]
    fn axes_that_a_body_makes(text: &str) {
        let file = read(&format!("dim t:8, h:4\n{TOP}\n{text}\n"));
        let (_, warnings) = crate::flatten::flatten(&file, Default::default()).unwrap();
        assert_eq!(warnings, []);
    }

    /// The first type in the head of a function `f`, with all paths, axes and the axes that have only some entries.
    fn value(params: &str, ty: &str) -> Vec<String> {
        let file = read(&format!("dim h:2, f:8, wide:16, huge:32, layer:4\n{params}\nf(p : {ty}):\n  return p\n"));
        let mut c = checker(&file);
        assert_eq!(messages(&c), [""; 0]);
        let sc = c.scope("f");
        let v = ok(c.val(c.functions["f"].inputs[0].ty.as_ref().unwrap(), &sc, 0));
        let mut all = vec![];
        leaves(&v, "p", &mut |path, t| all.push(format!("{path} {} {:?}", t.axes.join(","), t.parts)));
        all
    }

    #[test_case("P over layer" => "p.w layer,h []"; "all")]
    #[test_case("P over layer[0..3]" => "p.w layer,h []"; "all by number")]
    #[test_case("P over layer[1..3]" => r#"p.w layer,h [("layer", (1, 3))]"#; "without the first")]
    #[test_case("P over layer[0..2]" => r#"p.w layer,h [("layer", (0, 2))]"#; "without the last")]
    fn weights_for_layers(ty: &str) -> String {
        value("params P:\n  w : {h}\n", ty).concat()
    }

    /// A group in a group sees the names that the outer one was given.
    #[test]
    fn axes_through_two_groups() {
        let params = "params In:\n  w : {h, f}\nparams Out:\n  i : In(f=wide)\n  v : {f}\n";
        assert_eq!(value(params, "Out"), ["p.i.w h,wide []", "p.v f []"]);
        assert_eq!(value(params, "Out(wide=huge)"), ["p.i.w h,huge []", "p.v f []"]);
        // both at once, not one after the other
        assert_eq!(value(params, "Out(f=wide, wide=f)"), ["p.i.w h,f []", "p.v wide []"]);
    }

    #[test_case(MAX_AXES => 0; "the most axes")]
    #[test_case(MAX_AXES + 1 => 1; "one more")]
    fn axes_of_a_value(n: usize) -> usize {
        let axes: Vec<String> = (0..n).map(|n| format!("a{n}:2")).collect();
        let file = read(&format!("params P:\n  w : {{{}}}\n", axes.join(", ")));
        checker(&file).errors
    }

    #[test_case(MAX_GROUPS => true; "the deepest groups")]
    #[test_case(MAX_GROUPS + 1 => false; "deeper")]
    fn groups_in_groups(n: usize) -> bool {
        let groups: String = (1..n).map(|n| format!("params P{n}:\n  p : P{}\n", n - 1)).collect();
        let file = read(&format!("dim h:2\nparams P0:\n  w : {{h}}\n{groups}"));
        let mut c = checker(&file);
        let sc = c.scope("f");
        c.val(&Type::Params { name: Ident::new(&format!("P{}", n - 1)).unwrap(), axes: vec![], elem: None, over: None }, &sc, 0).is_ok()
    }
}
