//! What is in a statement and in an expression.

use crate::syntax::{Expr, ExprKind, Function, StatementKind};

/// The expressions in a statement, outermost first.
pub(crate) fn expressions(s: &StatementKind) -> Vec<&Expr> {
    match s {
        StatementKind::Let { value, .. } => vec![value],
        StatementKind::Return { values, .. } => values.iter().collect(),
        StatementKind::Stack { first, args, .. } => std::iter::once(first).chain(args).collect(),
    }
}

/// The expressions directly in an expression.
pub(crate) fn parts(e: &Expr) -> Vec<&Expr> {
    match &e.kind {
        ExprKind::Path(_) | ExprKind::Number(_) => vec![],
        ExprKind::Contract { left: a, right: b, .. } | ExprKind::Mul(a, b) | ExprKind::Div(a, b) | ExprKind::Add(a, b) | ExprKind::Sub(a, b) | ExprKind::Lookup { table: a, ids: b, .. } => vec![a, b],
        ExprKind::Call { args, .. } | ExprKind::Join { values: args, .. } => args.iter().collect(),
        ExprKind::Convert { value, .. } | ExprKind::Rename { value, .. } | ExprKind::Unflatten { value, .. } | ExprKind::Flatten { value, .. } | ExprKind::Cut { value, .. } | ExprKind::Entry { value, .. } => vec![value],
        ExprKind::Update { table, ids, value, .. } => vec![table, ids, value],
        ExprKind::Repeat { carried, rest, .. } => carried.iter().chain(rest).collect(),
    }
}

/// Shows `f` an expression and all expressions in it.
pub(crate) fn walk<'a>(e: &'a Expr, f: &mut dyn FnMut(&'a Expr)) {
    let mut todo = vec![e];
    while let Some(e) = todo.pop() {
        f(e);
        todo.extend(parts(e));
    }
}

/// The functions that a function calls.
pub(crate) fn calls(g: &Function) -> Vec<&str> {
    let mut all = vec![];
    for s in &g.body {
        if let StatementKind::Stack { function, .. } = &s.kind {
            all.push(function.as_str());
        }
        for e in expressions(&s.kind) {
            walk(e, &mut |e| {
                if let ExprKind::Call { function, .. } | ExprKind::Repeat { function, .. } = &e.kind {
                    all.push(function.as_str());
                }
            });
        }
    }
    all
}
