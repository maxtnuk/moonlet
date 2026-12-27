//! Numbers in formulas: `x * 0.5`, `x / sqrt(size(hd))`, `1 - x`. They are computed here, and only the result is on a line of the IR.
//!
//! A number is what is written as one, `inf`, the size of an axis, the root of a number, and what the four signs make of two numbers. Everything
//! else is a value.
//!
//! Two operations take a number in place of a value: `maximum(x, 0)` is the instruction `clamp_min`, and `minimum(x, 0)` is `clamp_max`.

use super::body::{Scope, Work};
use super::value::{Tensor, Val};
use super::{Checker, Reported, Res};
use crate::error::Problem;
use crate::flat::Compute;
use crate::ops::signs;
use crate::syntax::{Expr, ExprKind, Ident, Pos};
use moonlet::dtype::Precision;
use moonlet::{Attr, Decimal};

/// How infinity is written, also in the IR.
pub(super) const INFINITY: &str = "inf";

impl ExprKind {
    fn arithmetic(&self) -> bool {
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
    /// `inf`, if no value here is called so.
    fn infinity(e: &Expr, sc: &Scope) -> bool {
        matches!(&e.kind, ExprKind::Path(p) if p.len() == 1 && p[0].as_str() == INFINITY) && !sc.vars.contains_key(INFINITY)
    }

    /// Whether a part of it can be a number: next to a sign, and in `maximum(x, 0)`.
    pub(super) fn takes_number(&self, e: &Expr) -> bool {
        e.kind.arithmetic() || matches!(&e.kind, ExprKind::Call { function, args, named } if args.len() == 2 && named.is_empty() && self.is_extreme(function))
    }

    /// `maximum` or `minimum`, if the file has no function with this name.
    pub(super) fn is_extreme(&self, name: &Ident) -> bool {
        matches!(name.as_str(), "maximum" | "minimum") && !self.functions.contains_key(name.as_str())
    }

    /// `size(hd)`, if no function of the file and no operation is called `size`.
    pub(super) fn is_size(&self, function: &Ident, args: &[Expr]) -> bool {
        let one = matches!(args, [Expr { kind: ExprKind::Path(p), .. }] if p.len() == 1);
        one && function.as_str() == "size" && !self.functions.contains_key("size") && !self.operations.contains_key("size")
    }

    /// Whether it is a number. `sqrt(x)` of a value is an operation, and a function of the file can be called `sqrt`.
    pub(super) fn numeric(&self, e: &Expr, sc: &Scope) -> bool {
        match &e.kind {
            ExprKind::Number(_) => true,
            ExprKind::Path(_) => Self::infinity(e, sc),
            ExprKind::Mul(a, b) | ExprKind::Div(a, b) | ExprKind::Add(a, b) | ExprKind::Sub(a, b) => self.numeric(a, sc) && self.numeric(b, sc),
            ExprKind::Call { function, args, named } if named.is_empty() => {
                self.is_size(function, args) || matches!(&args[..], [x] if function.as_str() == "sqrt" && !self.functions.contains_key("sqrt") && self.numeric(x, sc))
            }
            _ => false,
        }
    }

    pub(super) fn only_number(&mut self, e: &Expr, sc: &Scope) -> Reported {
        let p = Problem::error(e.pos, format!("a value is needed here, but `{e}` is a number"));
        self.report(p.help("a number can stand next to a value and `*`, `/`, `+` or `-`, and in `maximum` and `minimum`"), &sc.calls)
    }

    /// For a [numeric](Checker::numeric) expression. Only `inf` makes it infinite, and not a number that got too large.
    fn number(&mut self, e: &Expr, sc: &Scope) -> Res<f64> {
        let mut infinite = false;
        let mut part = |c: &mut Self, e: &Expr| c.number(e, sc).inspect(|n| infinite |= n.is_infinite());
        let n = match &e.kind {
            ExprKind::Number(n) if n.get().is_infinite() && sc.vars.contains_key(INFINITY) => {
                let p = Problem::error(e.pos, format!("`{INFINITY}` is a value here, so it is not clear what `{n}` means"));
                return Err(self.report(p.help("give the value another name"), &sc.calls));
            }
            ExprKind::Number(n) => return Ok(n.get()),
            ExprKind::Path(_) => return Ok(f64::INFINITY),
            ExprKind::Mul(a, b) => part(self, a)? * part(self, b)?,
            ExprKind::Div(a, b) => part(self, a)? / part(self, b)?,
            ExprKind::Add(a, b) => part(self, a)? + part(self, b)?,
            ExprKind::Sub(a, b) => part(self, a)? - part(self, b)?,
            ExprKind::Call { function, args, .. } => match &args[0].kind {
                ExprKind::Path(p) if function.as_str() == "size" => {
                    let axis = sc.axis(&p[0]);
                    self.not_bounded(sc, &p[0], &axis, "a number in a formula")?;
                    let Some(n) = self.sizes.get(&axis) else { return Err(self.fail(sc, p[0].pos, format!("the size of `{axis}` is not known here"))) };
                    *n as f64
                }
                _ => part(self, &args[0])?.sqrt(),
            },
            _ => unreachable!("not a number"),
        };
        if n.is_finite() || infinite && !n.is_nan() { Ok(n) } else { Err(self.fail(sc, e.pos, format!("`{e}` is not a {}number", if infinite { "" } else { "finite " }))) }
    }

    /// `first`: the number is on the left.
    pub(super) fn with_number(&mut self, e: &Expr, value: &Expr, number: &Expr, first: bool, w: &mut Work) -> Res<Val> {
        let sc = w.scope;
        let x = self.one(value, w)?;
        let n = self.number(number, sc)?;
        let (sign, label) = e.kind.sign();
        match (sign, first) {
            // the parts of a sum could become inf and -inf, which add up to NaN, and the 0 of a cell that is left out becomes NaN
            ('*', _) if n.is_infinite() => {
                let p = Problem::error(number.pos, "a value cannot be multiplied by infinity");
                Err(self.report(p.help("infinity can be added to a value, and stand in `maximum` and `minimum`"), &sc.calls))
            }
            ('*', _) => self.by(w, "scale", label, e.pos, &x, n),
            ('/', false) if n == 0.0 => Err(self.fail(sc, number.pos, "this would divide by 0")),
            // one number on the line, so x / 3 is x times the f64 that is nearest to 1/3
            ('/', false) if (1.0 / n).is_infinite() => Err(self.fail(sc, e.pos, "this number is too large")),
            ('/', false) => self.by(w, "scale", label, e.pos, &x, 1.0 / n),
            ('/', true) if n.is_infinite() => {
                let p = Problem::error(number.pos, "infinity cannot be divided by a value");
                Err(self.report(p.help("infinity can be added to a value, and stand in `maximum` and `minimum`"), &sc.calls))
            }
            // first 1 / x and then the product, as PyTorch does, so that the last digits are the same
            ('/', true) if n == 1.0 => self.inverse(w, label, e.pos, &x),
            ('/', true) => {
                // the name is for the second one
                let wish = w.wish.take();
                let Val::Tensor(over) = self.inverse(w, label, e.pos, &x)? else { return Err(Reported) };
                w.wish = wish;
                self.by(w, "scale", label, e.pos, &over, n)
            }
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

    /// `maximum(x, 0)` or `minimum(x, 0)`, in any order. `None` if both are values.
    pub(super) fn clamped(&mut self, name: &Ident, args: &[Expr], w: &mut Work) -> Res<Option<Val>> {
        let [a, b] = args else { return Ok(None) };
        let (value, number) = match (self.numeric(a, w.scope), self.numeric(b, w.scope)) {
            (false, false) => return Ok(None),
            (true, true) => return Err(self.only_number(a, w.scope)),
            (true, false) => (b, a),
            (false, true) => (a, b),
        };
        let (x, n) = (self.one(value, w)?, self.number(number, w.scope)?);
        let instruction = if name.as_str() == "maximum" { "clamp_min" } else { "clamp_max" };
        self.by(w, instruction, name.as_str(), name.pos, &x, n).map(Some)
    }

    fn inverse(&mut self, w: &mut Work, label: &str, pos: Pos, x: &Tensor) -> Res<Val> {
        let elem = self.computed(w.scope, pos, &[x])?;
        if elem.dtype.precision() == Precision::Integer {
            let p = Problem::error(pos, format!("the value is `{elem}`, and one over a whole number need not be a whole number"));
            return Err(self.report(p.help("convert the value first, as in `convert(…, to=f32)`"), &w.scope.calls));
        }
        self.make(w, label, pos, (x.axes.clone(), elem), vec![x.id], |_, r| Compute::Op { def: signs()["reciprocal"].clone(), inputs: r.to_vec(), attrs: vec![] })
    }

    pub(super) fn by(&mut self, w: &mut Work, name: &'static str, label: &str, pos: Pos, x: &Tensor, n: f64) -> Res<Val> {
        let elem = self.computed(w.scope, pos, &[x])?;
        let Some(by) = Decimal::new(n) else { unreachable!("NaN is refused before") };
        if elem.dtype.precision() == Precision::Integer && by.get().is_infinite() {
            let p = Problem::error(pos, format!("the value is `{elem}`, and a whole number cannot be {by}"));
            return Err(self.report(p.help("convert the value first, as in `convert(…, to=f32)`"), &w.scope.calls));
        }
        if elem.dtype.precision() == Precision::Integer && by.get().fract() != 0.0 {
            let p = Problem::error(pos, format!("the value is `{elem}`, and with {by} the result need not be a whole number"));
            return Err(self.report(p.help("convert the value first, as in `convert(…, to=f32)`"), &w.scope.calls));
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
    #[test_case("1 / x" => "1 / x"; "one over a value")]
    #[test_case("(size(h) - 3) / x" => "1 / x"; "one that is computed")]
    #[test_case("-2 / x" => "1 / x; div ⊙ -2"; "a number over a value")]
    #[test_case("0 / x" => "1 / x; div ⊙ 0"; "0 over a value, which is NaN for 0")]
    #[test_case("i * 3 - 1" => "i ⊙ 3; mul + -1"; "whole numbers")]
    #[test_case("maximum(x, 0)" => "clamp_min(x, by=0)"; "at least")]
    #[test_case("maximum(x, -inf)" => "clamp_min(x, by=-inf)"; "minus infinity")]
    #[test_case("minimum(inf, x)" => "clamp_max(x, by=inf)"; "infinity on the left")]
    #[test_case("x + inf" => "x + inf"; "infinity added")]
    #[test_case("x -inf" => "x + -inf"; "infinity subtracted")]
    #[test_case("x + (3 - inf) / 2" => "x + -inf"; "computed with infinity")]
    #[test_case("x / inf" => "x ⊙ 0"; "divided by infinity")]
    #[test_case("minimum(sqrt(size(h)) * 2, x)" => "clamp_max(x, by=4)"; "at most, with a number that is computed")]
    #[test_case("maximum(i, 1)" => "clamp_min(i, by=1)"; "at least, of whole numbers")]
    #[test_case("maximum(x, w)" => "maximum(x, w)"; "the larger one of two values")]
    #[test_case("sqrt(x)" => "sqrt(x)"; "the root of a value")]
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
    #[test_case("x * inf", "cannot be multiplied by infinity"; "a product with infinity")]
    #[test_case("-inf * x", "cannot be multiplied by infinity"; "a product with minus infinity")]
    #[test_case("x + (inf - inf)", "not a number"; "infinity less infinity")]
    #[test_case("x + 0 * inf", "not a number"; "none of infinity")]
    #[test_case("x + 1e308 * 10", "not a finite number"; "too large, and not infinity")]
    #[test_case("maximum(i, -inf)", "a whole number cannot be -inf"; "whole numbers")]
    #[test_case("inf", "`inf` is a number"; "nothing but infinity")]
    #[test_case("rmsnorm(x, over=h, eps=inf)", "`eps` has to be a number that is at least 0"; "an infinite eps")]
    #[test_case("inf / x", "infinity cannot be divided"; "infinity over a value")]
    #[test_case("(1 / 0) / x", "not a finite number"; "a number that is divided by 0, over a value")]
    #[test_case("1 / i", "need not be a whole number"; "one over whole numbers")]
    #[test_case("i * 0.5", "need not be a whole number"; "half of whole numbers")]
    #[test_case("i / i", "need not be a whole number"; "a quotient of whole numbers")]
    #[test_case("maximum(i, 0.5)", "need not be a whole number"; "whole numbers that are at least a half")]
    #[test_case("maximum(1, 2)", "`1` is a number"; "the larger one of two numbers")]
    #[test_case("maximum(x, 0, 1)", "`0` is a number"; "three")]
    #[test_case("sqrt(i)", "the root of a whole number"; "the root of whole numbers")]
    #[test_case("maximum(z, x)", "`maximum` needs one side to have all axes of the other. Left is `{b, h}`, right is `{t, h}`"; "axes that only one has")]
    #[test_case("2 * 3", "is a number"; "no value")]
    #[test_case("silu(size(h))", "is a number"; "in a call")]
    #[test_case("z * size(b)", "known only when the program starts"; "a bound")]
    #[test_case("x * size(k)", "k"; "no such axis")]
    fn refused(text: &str, why: &str) {
        let said = lines(text).unwrap_err();
        assert!(said.contains(why), "{said}");
    }

    /// `maximum` is a function of the file here, so the number is an argument, which has to be a value.
    #[test]
    fn a_number_for_a_function_of_the_file() {
        let text = "dim t:8\n\nmaximum(a, b):\n  return a * b\n\nf(x : {t}):\n  return maximum(x, 2)\n";
        let said = flatten(&File::parse(text).unwrap(), Options::default()).unwrap_err();
        assert!(said.iter().any(|p| p.message.contains("`2` is a number")), "{said:?}");
    }

    /// A value that is called `inf` comes first, so files that have one stay as they are.
    #[test_case("inf : {t}", "maximum(x, inf)" => "maximum(x, inf)"; "an input")]
    #[test_case("y : {t}", "maximum(x, inf) + size(inf)" => "clamp_min(x, by=inf); maximum + 8"; "an axis")]
    #[test_case("inf : {t}", "maximum(x, inf.inf)" => "`inf` is not a group of weights, so it has no `inf`"; "a part of a value")]
    #[test_case("inf : {t}", "maximum(x, -inf)" => "`inf` is a value here, so it is not clear what `-inf` means"; "both")]
    fn a_value_called_inf(input: &str, text: &str) -> String {
        let dim = if input.starts_with("inf") { "t" } else { "inf" };
        let text = format!("dim {dim}:8

f(x : {{t}}, {input}):
  return {text}
").replace("{t}", &format!("{{{dim}}}"));
        match flatten(&File::parse(&text).unwrap(), Options::default()) {
            Ok((flat, _)) => flat.to_string().lines().filter(|l| l.contains(" = ")).map(|l| l.split_once(" = ").unwrap().1.to_string()).collect::<Vec<_>>().join("; "),
            Err(all) => all[0].message.clone(),
        }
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
    #[test_case("maximum", "x * maximum(x)"; "maximum")]
    #[test_case("outer", "x * outer(x)"; "outer")]
    #[test_case("position", "x * position(x)"; "position")]
    fn a_function_of_the_file(name: &str, text: &str) {
        let text = format!("dim t:8\n\n{name}(t):\n  return silu(t)\n\nf(x : {{t}}):\n  return {text}\n");
        let flat = flatten(&File::parse(&text).unwrap(), Options::default()).unwrap().0.to_string();
        assert!(flat.contains("silu(x)"), "{flat}");
    }
}
