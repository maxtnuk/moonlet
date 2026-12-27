//! What has a sign in a model, and a name in Python or in the IR: `x *[h] w` is `dot(x, w, over=h)` there.

use super::{Expr, ExprKind, Named, NamedValue, Pos};
use moonlet::Decimal;

/// What to write instead of a call of `name`. `None` if it has no sign.
pub(crate) fn signed(name: &str, args: &[Expr], named: &[Named]) -> Option<String> {
    let usual = match name {
        "dot" | "matmul" | "mm" | "bmm" => "a sum of products is written `a *[axis] b`, with the axis to sum over",
        "take" => "what an axis has at a number is written `a[axis=number]`, also with a value of numbers",
        "put" => "a value with other entries is written `a[axis=numbers <- entries]`",
        "add" => "a sum is written `a + b`",
        "sub" => "a difference is written `a - b`",
        "mul" => "a product of matching entries is written `a * b`",
        "div" => "a quotient is written `a / b`",
        "reciprocal" => "one over a value is written `1 / x`",
        _ => return None,
    };
    Some(call(name, args, named).map_or(usual.to_string(), |kind| format!("write `{}`", Expr { pos: Pos::NONE, kind })))
}

fn call(name: &str, args: &[Expr], named: &[Named]) -> Option<ExprKind> {
    let of = |e: &Expr| Box::new(e.clone());
    Some(match (name, args, named) {
        ("dot" | "matmul", [a, b], [Named { name: key, value: NamedValue::Axis(axis) }]) if ["over", "contract"].contains(&key.as_str()) => {
            ExprKind::Contract { left: of(a), right: of(b), over: vec![axis.clone()] }
        }
        ("take", [a, ids], [Named { name: key, value: NamedValue::Axis(axis) }]) if key.as_str() == "over" => {
            ExprKind::Lookup { table: of(a), axis: Some(axis.clone()), ids: of(ids) }
        }
        ("put", [a, ids, value], [Named { name: key, value: NamedValue::Axis(axis) }]) if key.as_str() == "over" => {
            ExprKind::Update { table: of(a), axis: Some(axis.clone()), ids: of(ids), value: of(value) }
        }
        ("add", [a, b], []) => ExprKind::Add(of(a), of(b)),
        ("sub", [a, b], []) => ExprKind::Sub(of(a), of(b)),
        ("mul", [a, b], []) => ExprKind::Mul(of(a), of(b)),
        ("div", [a, b], []) => ExprKind::Div(of(a), of(b)),
        ("reciprocal", [x], []) => ExprKind::Div(Box::new(Expr { pos: x.pos, kind: ExprKind::Number(Decimal::ONE) }), of(x)),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::syntax::{File, StatementKind};
    use test_case::test_case;

    #[test_case("dot(x, w, over=h)" => Some("write `x *[h] w`".to_string()); "as in Python")]
    #[test_case("matmul(x, w, contract=h)" => Some("write `x *[h] w`".to_string()); "as in the IR")]
    #[test_case("dot(x + y, a * b, over=h)" => Some("write `(x + y) *[h] (a * b)`".to_string()); "weaker signs inside")]
    #[test_case("dot(x, w)" => Some("a sum of products is written `a *[axis] b`, with the axis to sum over".to_string()); "no axis")]
    #[test_case("dot(x, w, eps=h)" => Some("a sum of products is written `a *[axis] b`, with the axis to sum over".to_string()); "an axis for something else")]
    #[test_case("bmm(x, w)" => Some("a sum of products is written `a *[axis] b`, with the axis to sum over".to_string()); "as in PyTorch")]
    #[test_case("take(x, -1, over=t)" => Some("write `x[t=-1]`".to_string()); "the last entry")]
    #[test_case("take(p.w, i, over=v)" => Some("write `p.w[v=i]`".to_string()); "a value of numbers")]
    #[test_case("put(x, i, y, over=v)" => Some("write `x[v=i <- y]`".to_string()); "other entries")]
    #[test_case("sub(x, y - z)" => Some("write `x - (y - z)`".to_string()); "a difference")]
    #[test_case("div(x, y)" => Some("write `x / y`".to_string()); "a quotient")]
    #[test_case("reciprocal(x + y)" => Some("write `1 / (x + y)`".to_string()); "one over a value")]
    #[test_case("silu(x)" => None; "an operation of the model")]
    fn calls(text: &str) -> Option<String> {
        let file = File::parse(&format!("f(x):\n  y = {text}\n")).unwrap();
        let crate::syntax::ItemKind::Function(f) = &file.items[0].kind else { panic!("{text}") };
        let StatementKind::Let { value: Expr { kind: ExprKind::Call { function, args, named }, .. }, .. } = &f.body[0].kind else { panic!("{text}") };
        signed(function.as_str(), args, named)
    }
}
