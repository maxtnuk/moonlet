//! How the axes of a function are called where it is used.

use super::body::{Callee, Scope};
use super::{Checker, Res};
use crate::error::{some, Problem};
use crate::syntax::{Elem, Expr, ExprKind, Function, Ident, Named, NamedValue, Pos, StatementKind, Type};
use std::collections::HashSet;
use std::rc::Rc;

impl<'a> Checker<'a> {
    /// `ffn=wide` in a call: how the axes of the function are called here.
    pub(super) fn bind(&mut self, g: &'a Function, pos: Pos, named: &[Named], sc: &Scope) -> Res<Callee<'a>> {
        if named.is_empty() {
            return Ok(Callee { function: g, pos, axes: sc.axes.clone() });
        }
        let mut used = std::collections::BTreeSet::new();
        let mut todo = vec![g];
        let mut seen = HashSet::new();
        while let Some(g) = todo.pop() {
            if seen.insert(g.name.as_str()) {
                self.axes_of(g, &mut used);
                todo.extend(g.calls().into_iter().filter_map(|c| self.functions.get(c).copied()));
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
        Ok(Callee { function: g, pos, axes: Rc::new(m) })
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
        }
        g.walk(&mut |e| match &e.kind {
            ExprKind::Contract { over, .. } => over.iter().for_each(&mut add),
            ExprKind::Unflatten { from, to, .. } | ExprKind::Cut { from, to, .. } => to.iter().map(|a| &a.axis).chain([from]).for_each(&mut add),
            ExprKind::Window { from, to, by, .. } => [from, to, &by.axis].into_iter().for_each(&mut add),
            ExprKind::Flatten { from, to, .. } | ExprKind::Join { from, to, .. } => from.iter().chain([to]).for_each(&mut add),
            ExprKind::Convert { to: Elem { along: Some(a), .. }, .. } => add(a),
            ExprKind::Rename { from, to, .. } => [from, to].into_iter().for_each(&mut add),
            ExprKind::Entry { axis, .. } | ExprKind::Lookup { axis: Some(axis), .. } | ExprKind::Update { axis: Some(axis), .. } => add(axis),
            ExprKind::Call { function, args, .. } if self.is_size(function, args) || self.built_in(function, "position") => {
                if let [Expr { kind: ExprKind::Path(p), .. }] = &args[..] {
                    p.iter().for_each(&mut add);
                }
            }
            ExprKind::Call { named, .. } => named.iter().filter_map(|n| n.axis()).for_each(&mut add),
            ExprKind::Repeat { layers, named, .. } => named.iter().filter_map(|n| n.axis()).chain([&layers.axis]).for_each(&mut add),
            _ => {}
        });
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flatten::tests::{checker, ok, read, DTYPES};
    use test_case::test_case;

    /// Everywhere that a function can mention an axis `q`, a call can give it another name.
    #[test_case("unflatten(x, q -> a, b)"; "an axis that is taken apart")]
    #[test_case("unflatten(x, a -> b, q)"; "a part of an axis")]
    #[test_case("flatten(x, a, q -> b)"; "an axis that is put together")]
    #[test_case("flatten(x, a, b -> q)"; "axes that become one")]
    #[test_case("window(x, q -> a, b:2)"; "an axis that windows are made of")]
    #[test_case("window(x, a -> q, b:2)"; "the axis of the windows")]
    #[test_case("window(x, a -> a, q:2)"; "the axis inside of a window")]
    #[test_case("convert(x, to=g(q))"; "an element type")]
    #[test_case("rename(x, a -> q)"; "a new name")]
    #[test_case("x[q=1]"; "an entry")]
    #[test_case("x[q=x]"; "a lookup")]
    #[test_case("x[q=x <- x]"; "an update")]
    #[test_case("softmax(x, over=q)"; "an operation")]
    #[test_case("top_k(x, over=a, k=q:2)"; "a new axis of an operation")]
    #[test_case("repeat other over q (x)"; "layers")]
    #[test_case("repeat other over a (x, b=q)"; "a name in a repeat")]
    #[test_case("silu(x + silu(x[q=1]))"; "inside of an expression")]
    #[test_case("other(x)\nother(x):\n  return x[q=1]"; "a function that it calls")]
    #[test_case("x\n  y = other(shift(y, q, +1, fill=x))"; "the older form of a repeat")]
    #[test_case("x\n  y : {q} = x"; "the type of a value")]
    #[test_case("x\n  y : {a} g(q) = x"; "the element type of a value")]
    #[test_case("x\n  y : P over q = x"; "the layers of weights")]
    #[test_case("x\n  y : P(a=q) = x"; "the axis of a group")]
    #[test_case("x\n  y : P g(q) = x"; "the element type of a group")]
    #[test_case("x\n  y : R = x"; "a weight in a group in a group")]
    fn axes_that_a_call_can_name(line: &str) {
        let file = read(&format!("dim q:2, new:2\nparams P:\n  w : {{h}}\nparams Q:\n  w : {{q}}\nparams R:\n  q : Q\nf(x):\n  z = {line}\n"));
        let mut c = Checker::new(&file, Default::default(), &DTYPES);
        for i in &file.items {
            match &i.kind {
                crate::syntax::ItemKind::Function(g) => drop(c.functions.insert(g.name.as_str(), g)),
                crate::syntax::ItemKind::Params(p) => drop(c.groups.insert(p.name.as_str(), p)),
                _ => {}
            }
        }
        let sc = c.scope("f");
        let name = |a| Named { name: Ident::new(a).unwrap(), value: NamedValue::Axis(Ident::new("new").unwrap()) };
        assert_eq!(ok(c.bind(c.functions["f"], Pos::NONE, &[name("q")], &sc)).axes["q"], "new");
        assert!(c.bind(c.functions["f"], Pos::NONE, &[name("nowhere")], &sc).is_err());
    }

    /// `f(…, a=b, b=a)` in a function where `b` is called `c`.
    #[test]
    fn axes_change_places() {
        let file = read("f(x):\n  return x *[a, b] x\n");
        let mut c = checker(&file);
        let mut sc = c.scope("g");
        sc.axes = Rc::new([("b".to_string(), "c".to_string())].into());
        let name = |a, b| Named { name: Ident::new(a).unwrap(), value: NamedValue::Axis(Ident::new(b).unwrap()) };
        let axes = ok(c.bind(c.functions["f"], Pos::NONE, &[name("a", "b"), name("b", "a")], &sc)).axes;
        assert_eq!([&axes["a"], &axes["b"]], ["c", "a"]);
        // one of them alone would make both the same axis
        assert!(c.bind(c.functions["f"], Pos::NONE, &[name("a", "b")], &sc).is_err());
        assert!(ok(c.bind(c.functions["f"], Pos::NONE, &[name("a", "a")], &sc)).axes["a"] == "a");
    }
}
