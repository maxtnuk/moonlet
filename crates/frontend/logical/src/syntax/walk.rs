//! What is in a statement and in an expression.

use crate::syntax::{Expr, ExprKind, Function, StatementKind};

impl StatementKind {
    /// The expressions in a statement, outermost first.
    fn expressions(&self) -> Vec<&Expr> {
        match self {
            StatementKind::Let { value, .. } => vec![value],
            StatementKind::Return { values, .. } => values.iter().collect(),
            StatementKind::Stack { first, args, .. } => std::iter::once(first).chain(args).collect(),
        }
    }
}

impl Expr {
    /// The expressions directly in an expression.
    pub(crate) fn parts(&self) -> Vec<&Expr> {
        match &self.kind {
            ExprKind::Path(_) | ExprKind::Number(_) => vec![],
            ExprKind::Contract { left: a, right: b, .. } | ExprKind::Mul(a, b) | ExprKind::Div(a, b) | ExprKind::Add(a, b) | ExprKind::Sub(a, b) | ExprKind::Lookup { table: a, ids: b, .. } => vec![a, b],
            ExprKind::Call { args, .. } | ExprKind::Join { values: args, .. } => args.iter().collect(),
            ExprKind::Convert { value, .. } | ExprKind::Rename { value, .. } | ExprKind::Unflatten { value, .. } | ExprKind::Flatten { value, .. } | ExprKind::Cut { value, .. } | ExprKind::Window { value, .. } | ExprKind::Entry { value, .. } => vec![value],
            ExprKind::Update { table, ids, value, .. } => vec![table, ids, value],
            ExprKind::Repeat { carried, rest, .. } => carried.iter().chain(rest).collect(),
        }
    }

    /// Shows `f` an expression and all expressions in it.
    fn walk<'a>(&'a self, f: &mut dyn FnMut(&'a Expr)) {
        let mut todo = vec![self];
        while let Some(e) = todo.pop() {
            f(e);
            todo.extend(e.parts());
        }
    }
}

impl Function {
    /// Shows `f` all expressions in its body.
    pub(crate) fn walk<'a>(&'a self, f: &mut dyn FnMut(&'a Expr)) {
        self.body.iter().flat_map(|s| s.kind.expressions()).for_each(|e| e.walk(f));
    }

    /// The functions that a function calls.
    pub(crate) fn calls(&self) -> Vec<&str> {
        let mut all = vec![];
        for s in &self.body {
            if let StatementKind::Stack { function, .. } = &s.kind {
                all.push(function.as_str());
            }
            s.kind.expressions().into_iter().for_each(|e| {
                e.walk(&mut |e| {
                    if let ExprKind::Call { function, .. } | ExprKind::Repeat { function, .. } = &e.kind {
                        all.push(function.as_str());
                    }
                })
            });
        }
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::syntax::{File, ItemKind};
    use test_case::test_case;

    fn function(text: &str) -> Function {
        let ItemKind::Function(g) = File::parse(text).unwrap().items.remove(0).kind else { panic!("{text}") };
        g
    }

    /// An older `shift` calls its function without being a call in the text.
    #[test_case("  y = g(h(x))\n  return repeat k over l (y)\n" => vec!["g", "h", "k"]; "in an expression and repeated")]
    #[test_case("  Y = g(shift(Y, l, +1, fill=h(x)), k(x))\n  return Y\n" => vec!["g", "h", "k"]; "older layers")]
    fn who_is_called(body: &str) -> Vec<String> {
        function(&format!("f(x):\n{body}")).calls().into_iter().map(String::from).collect()
    }

    #[test]
    fn every_part_once() {
        let g = function("f(x):\n  y = a + b * c\n  return y[t=d <- e], join(p, q, h, k -> z)\n");
        let mut all = vec![];
        g.walk(&mut |e| all.extend(matches!(e.kind, ExprKind::Path(_)).then(|| e.to_string())));
        all.sort();
        assert_eq!(all, ["a", "b", "c", "d", "e", "p", "q", "y"]);
    }
}
