//! Numbers in formulas: `x * 0.5`, `x / sqrt(size(hd))`, `1 - x`. They are computed here, and only the result is on a line of the IR.
//!
//! A number is what is written as one, the size of an axis, the root of a number, and what the four signs make of two numbers. Everything
//! else is a value.

use super::{Checker, Reported, Res, Scope, Tensor, Val, Work};
use crate::flat::Compute;
use crate::ops::signs;
use crate::problem::Problem;
use crate::syntax::{Expr, ExprKind, Pos};
use moonlet::dtype::Precision;
use moonlet::{Attr, Decimal};

impl ExprKind {
    /// Whether it is one of the four signs that a number can stand next to.
    pub(super) fn arithmetic(&self) -> bool {
        matches!(self, ExprKind::Mul(..) | ExprKind::Div(..) | ExprKind::Add(..) | ExprKind::Sub(..))
    }

    /// The sign, and what to call the result if it has no name.
    pub(super) fn sign(&self) -> (char, &'static str) {
        match self {
            ExprKind::Mul(..) => ('*', "mul"),
            ExprKind::Div(..) => ('/', "div"),
            ExprKind::Sub(..) => ('-', "sub"),
            _ => ('+', "add"),
        }
    }
}

impl<'a> Checker<'a> {
    /// Whether an expression is a number. A function of the file or an operation can be called `size` or `sqrt` too.
    pub(super) fn numeric(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Number(_) => true,
            ExprKind::Mul(a, b) | ExprKind::Div(a, b) | ExprKind::Add(a, b) | ExprKind::Sub(a, b) => self.numeric(a) && self.numeric(b),
            ExprKind::Call { function, args, named } if named.is_empty() && !self.functions.contains_key(function.as_str()) && !self.operations.contains_key(function.as_str()) => {
                match (function.as_str(), &args[..]) {
                    ("size", [Expr { kind: ExprKind::Path(p), .. }]) => p.len() == 1,
                    ("sqrt", [x]) => self.numeric(x),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    pub(super) fn only_number(&mut self, e: &Expr, sc: &Scope) -> Reported {
        let p = Problem::error(e.pos, format!("a value is needed here, but {e} is a number"));
        self.report(p.help("a number can stand next to a value and *, /, + or -"), &sc.calls)
    }

    /// The number that a [numeric](Checker::numeric) expression is.
    fn number(&mut self, e: &Expr, sc: &Scope) -> Res<f64> {
        let n = match &e.kind {
            ExprKind::Number(n) => n.get(),
            ExprKind::Mul(a, b) => self.number(a, sc)? * self.number(b, sc)?,
            ExprKind::Div(a, b) => self.number(a, sc)? / self.number(b, sc)?,
            ExprKind::Add(a, b) => self.number(a, sc)? + self.number(b, sc)?,
            ExprKind::Sub(a, b) => self.number(a, sc)? - self.number(b, sc)?,
            ExprKind::Call { function, args, .. } => match &args[0].kind {
                ExprKind::Path(p) if function.as_str() == "size" => {
                    let axis = sc.axis(&p[0]);
                    self.not_bounded(sc, &p[0], &axis, "a number in a formula")?;
                    let Some(n) = self.sizes.get(&axis) else { return Err(self.fail(sc, p[0].pos, format!("the size of {axis} is not known here"))) };
                    *n as f64
                }
                _ => self.number(&args[0], sc)?.sqrt(),
            },
            _ => unreachable!("not a number"),
        };
        if n.is_finite() { Ok(n) } else { Err(self.fail(sc, e.pos, format!("{e} is not a finite number"))) }
    }

    /// `value` and a number on both sides of a sign. `first`: the number is on the left.
    pub(super) fn with_number(&mut self, e: &Expr, value: &Expr, number: &Expr, first: bool, w: &mut Work) -> Res<Val> {
        let sc = w.scope;
        let x = self.one(value, w)?;
        let n = self.number(number, sc)?;
        let (sign, label) = e.kind.sign();
        match (sign, first) {
            ('*', _) => self.by(w, "scale", label, e.pos, &x, n),
            ('/', false) if n == 0.0 => Err(self.fail(sc, number.pos, "this would divide by 0")),
            // one number on the line, so x / 3 is x times the f64 that is nearest to 1/3
            ('/', false) => self.by(w, "scale", label, e.pos, &x, 1.0 / n),
            ('/', true) => Err(self.fail(sc, e.pos, "a number divided by a value is not supported yet")),
            ('+', _) => self.by(w, "offset", label, e.pos, &x, n),
            (_, false) => self.by(w, "offset", label, e.pos, &x, -n),
            (_, true) => {
                // the name is for the second one
                let wish = w.wish.take();
                let Val::Tensor(minus) = self.by(w, "scale", "neg", e.pos, &x, -1.0)? else { return Err(Reported) };
                self.whole(sc, w.body, &minus, e.pos)?;
                w.wish = wish;
                self.by(w, "offset", label, e.pos, &minus, n)
            }
        }
    }

    fn by(&mut self, w: &mut Work, name: &'static str, label: &str, pos: Pos, x: &Tensor, n: f64) -> Res<Val> {
        let elem = self.computed(w.scope, pos, &[x])?;
        let Some(by) = Decimal::new(n) else { return Err(self.fail(w.scope, pos, "this number is too large")) };
        if elem.dtype.precision() == Precision::Whole && by.get().fract() != 0.0 {
            let p = Problem::error(pos, format!("the value is {elem}, and with {by} the result need not be a whole number"));
            return Err(self.report(p.help("convert the value first, as in convert(…, to=f32)"), &w.scope.calls));
        }
        self.make(w, label, pos, (x.axes.clone(), elem), vec![x.id], move |_, r| Compute::Op { def: signs()[name].clone(), inputs: r.to_vec(), attrs: vec![Attr::Decimal(by)] })
    }
}

#[cfg(test)]
mod tests {
    use crate::{flatten, File, Options};
    use test_case::test_case;

    /// The lines of `f` that are computed.
    fn lines(text: &str) -> Result<String, String> {
        let text = format!("dim t:8, h:4, b: ..6\n\nf(x : {{t, h}} f32, w : {{h}} f32, i : {{t, h}} i32, z : {{b, h}} f32):\n  return {text}\n");
        let said = |all: Vec<crate::Problem>| all.into_iter().map(|p| p.message).collect::<Vec<_>>().join("; ");
        let (flat, _) = File::parse(&text).and_then(|f| flatten(&f, Options::default())).map_err(said)?;
        let text = flat.to_string();
        let body = text.lines().filter(|l| l.starts_with("  ") && !l.contains(" return ")).map(|l| l.trim_start().split_once(" = ").unwrap().1);
        Ok(body.collect::<Vec<_>>().join("; "))
    }

    #[test_case("x * 0.5" => "x ⊙ 0.5"; "a factor")]
    #[test_case("0.5 * x" => "x ⊙ 0.5"; "on the left")]
    #[test_case("x / 2" => "x ⊙ 0.5"; "a divisor")]
    #[test_case("x / sqrt(size(h))" => "x ⊙ 0.5"; "a size")]
    #[test_case("x * (size(t) - 2 * 3 + 1 / 2)" => "x ⊙ 2.5"; "computed")]
    #[test_case("x + 1" => "x + 1"; "added")]
    #[test_case("x-1" => "x + -1"; "subtracted, without spaces")]
    #[test_case("x - -1" => "x + 1"; "a sign of its own")]
    #[test_case("x * -1e-3" => "x ⊙ -1e-3"; "an exponent")]
    #[test_case("x - w" => "x - w"; "two values")]
    #[test_case("w / x" => "w / x"; "a quotient")]
    #[test_case("i * 3 - 1" => "i ⊙ 3; mul + -1"; "whole numbers")]
    fn is_written(text: &str) -> String {
        lines(text).unwrap()
    }

    /// First −x, then the sum.
    #[test]
    fn a_number_minus_a_value() {
        let text = lines("1 - x").unwrap();
        assert!(text.starts_with("x ⊙ -1; ") && text.ends_with(" + 1"), "{text}");
    }

    #[test_case("x / 0", "divide by 0"; "zero")]
    #[test_case("x / (size(h) - 4)", "divide by 0"; "zero that is computed")]
    #[test_case("x * (1 / 0)", "not a finite number"; "a number that is divided")]
    #[test_case("x * sqrt(1 - 2)", "not a finite number"; "a root")]
    #[test_case("x / 1e-310", "too large"; "the inverse is infinite")]
    #[test_case("1 / x", "a number divided by a value"; "one over a value")]
    #[test_case("i * 0.5", "need not be a whole number"; "half of whole numbers")]
    #[test_case("i / i", "need not be a whole number"; "a quotient of whole numbers")]
    #[test_case("2 * 3", "is a number"; "no value")]
    #[test_case("silu(size(h))", "is a number"; "in a call")]
    #[test_case("z * size(b)", "known only when the program starts"; "a bound")]
    #[test_case("x * size(k)", "k"; "no such axis")]
    fn refused(text: &str, why: &str) {
        let said = lines(text).unwrap_err();
        assert!(said.contains(why), "{said}");
    }

    /// The axis is that of the call.
    #[test]
    fn a_size_in_a_function() {
        let text = "dim t:8, h:4\n\ng(x):\n  return x / size(k)\n\nf(x : {t, h}):\n  return g(x, k=h) + g(x, k=t)\n";
        let flat = flatten(&File::parse(text).unwrap(), Options::default()).unwrap().0.to_string();
        assert!(flat.contains("⊙ 0.25") && flat.contains("⊙ 0.125"), "{flat}");
    }

    /// What the file defines comes first.
    #[test_case("size", "x * size(x)"; "size")]
    #[test_case("sqrt", "x * sqrt(x)"; "sqrt")]
    #[test_case("outer", "x * outer(x)"; "outer")]
    #[test_case("position", "x * position(x)"; "position")]
    fn a_function_of_the_file(name: &str, text: &str) {
        let text = format!("dim t:8\n\n{name}(t):\n  return silu(t)\n\nf(x : {{t}}):\n  return {text}\n");
        let flat = flatten(&File::parse(&text).unwrap(), Options::default()).unwrap().0.to_string();
        assert!(flat.contains("silu(x)"), "{flat}");
    }
}
