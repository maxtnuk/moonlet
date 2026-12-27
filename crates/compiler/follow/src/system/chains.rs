//! Numbers that one value is multiplied by and that are added to it: `x · by + plus`, and which values of a system differ only in them.

use moonlet_same::{Expr, Id};
use std::collections::HashMap;
use crate::cells::number::{Compared, number_of};
use crate::system::Moves;

/// `x · by + plus`, and how it was computed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Linear {
    pub(crate) by: f64,
    pub(crate) plus: f64,
    /// The largest that these were on the way. If they are much smaller now, the last digits of x are lost: `x + 1e6 - 1e6`.
    most: (f64, f64),
    /// How many steps rounded.
    rounds: usize,
    /// On the way a number was infinite, or the factor below 1e-9 or not below 1e9: `x * 1e-40 * 1e40`.
    wild: bool,
    /// The bound of x, if it has one: some cells are that large, or all are smaller. Digits that are small next to it are not missed.
    size: f64,
}

impl Linear {
    pub(crate) const X: Linear = Linear { by: 1.0, plus: 0.0, most: (1.0, 0.0), rounds: 0, wild: false, size: 0.0 };

    pub(crate) fn scaled(self, n: f64) -> Linear {
        let exact = n.abs().log2().fract() == 0.0;
        Linear { by: self.by * n, plus: self.plus * n, most: (self.most.0 * n.abs(), self.most.1 * n.abs()), rounds: self.rounds + usize::from(!exact), ..self }.checked()
    }

    pub(crate) fn offset(self, n: f64) -> Linear {
        self.and(Linear { by: 0.0, plus: n, most: (0.0, n.abs()), ..Linear::X })
    }

    /// The sum of both, for the same x.
    pub(crate) fn and(self, other: Linear) -> Linear {
        let (by, plus) = (self.by + other.by, self.plus + other.plus);
        let most = (self.most.0.max(other.most.0).max(by.abs()), self.most.1.max(other.most.1).max(plus.abs()));
        Linear { by, plus, most, rounds: self.rounds + other.rounds + 1, wild: self.wild || other.wild, size: self.size.max(other.size) }.checked()
    }

    /// The product of both, if nothing is added in either.
    pub(crate) fn times(self, other: Linear) -> Linear {
        Linear { by: self.by * other.by, plus: 0.0, most: (self.most.0 * other.most.0, 0.0), rounds: self.rounds + other.rounds, wild: self.wild || other.wild, size: 0.0 }.checked()
    }

    /// `x · 6` over `x · 2` is 3. Only if nothing is added in either.
    pub(crate) fn over(self, other: Linear) -> Linear {
        self.times(Linear { wild: other.wild, rounds: other.rounds, ..Linear::X.scaled(1.0 / other.by) })
    }

    /// What was done after `own`: for `x · 2 + 1` after `x · 4` it is `y · 0.5 + 1`. `None` if nothing of x is left in `own`.
    pub(crate) fn after(self, own: Linear) -> Option<Linear> {
        if own == Linear::X {
            return Some(self);
        }
        if own.by == 0.0 || self.by == 0.0 {
            return None;
        }
        let by = self.over(own);
        let most = self.most.1.max((by.by * own.plus).abs());
        Some(Linear { plus: rest(self.plus, by.by * own.plus), most: (by.most.0, most), ..by })
    }

    /// `y · 2 + 1` of `y = x · 3 + 4` is `x · 6 + 9`.
    pub(crate) fn of_line(self, inner: Linear) -> Linear {
        if inner == Linear::X {
            return self;
        }
        let most = (self.most.0 * inner.most.1).max(self.most.1);
        Linear { plus: self.by * inner.plus + self.plus, most: (self.most.0 * inner.most.0, most), ..self.times(inner) }
    }

    /// The x for which this is `n`.
    pub(crate) fn back(&self, n: f64) -> f64 {
        rest(n, self.plus) / self.by
    }

    /// For `sqrt(x · by)` the factor of `sqrt(x)`.
    pub(crate) fn root(self) -> Linear {
        let by = self.by.sqrt();
        Linear { by, most: (self.most.0.sqrt(), 0.0), rounds: self.rounds + usize::from(by.log2().fract() != 0.0), ..self }
    }

    /// The same numbers, for an x that has a bound of this size.
    pub(crate) fn next_to(self, bound: f64) -> Linear {
        Linear { size: bound.abs(), ..self }
    }

    /// Whether this can be taken out of a product: `(x · 2) ⊙ w` is `(x ⊙ w) · 2`.
    pub(crate) fn is_factor(&self) -> bool {
        self.plus == 0.0 && self.by != 0.0
    }

    pub(crate) fn of(&self, name: &str) -> String {
        // `name` ends with its backtick, and all of the formula is code
        let name = name.trim_end_matches('`');
        match self.plus {
            0.0 => format!("{name} · {:?}`", self.by),
            n => format!("{name} · {:?} {} {:?}`", self.by, if n < 0.0 { "-" } else { "+" }, n.abs()),
        }
    }

    fn checked(self) -> Linear {
        Linear { wild: self.wild || !self.by.is_finite() || !self.plus.is_finite() || !(1e-9..1e9).contains(&self.by.abs()), ..self }
    }

    /// Whether the result is that of one line, but for a few of the last digits.
    fn is_exact(&self, elem: &str) -> bool {
        // a smaller type loses more with every step
        let steps = matches!(elem, "f32" | "f64" | "i64" | "i32") || self.rounds <= 1;
        steps && !self.wild && self.most.0 <= 4.0 * self.by.abs() && self.most.1 <= 4.0 * self.plus.abs().max(self.by.abs() * self.size)
    }

    /// Whether cells of this type can tell the two apart.
    pub(crate) fn compared(&self, elem: &str, other: &Linear) -> Compared {
        // how much two numbers differ is seen next to the largest that was there
        let number = |a: f64, b: f64, most: f64| match Compared::of(elem, a, b) {
            Compared::Different if Compared::of(elem, most + (a - b), most) != Compared::Different => Compared::Near,
            c => c,
        };
        let by = number(self.by, other.by, self.most.0.max(other.most.0));
        let plus = number(self.plus, other.plus, self.most.1.max(other.most.1));
        match (by, plus) {
            (Compared::Different, _) | (_, Compared::Different) => Compared::Different,
            (Compared::Same, Compared::Same) if self.is_exact(elem) && other.is_exact(elem) => Compared::Same,
            _ => Compared::Near,
        }
    }
}

/// a − b, and 0 if only the last digits are left. Of infinity they never are.
pub(crate) fn rest(a: f64, b: f64) -> f64 {
    if (a - b).is_finite() && (a - b).abs() <= 4.0 * f64::EPSILON * a.abs().max(b.abs()) { 0.0 } else { a - b }
}

/// Whether a number can be taken out of an operation in this type without another result. In `f16` a product can be too large without it.
pub(crate) fn moves(elem: &str) -> bool {
    matches!(elem, "f32" | "f64" | "bf16")
}

/// How many operands of an operation can each have a factor that is then one of the result.
fn factors(op: &str) -> usize {
    match op {
        "mul" | "matmul" | "div" => 2,
        "rename" | "flatten" | "unflatten" | "select" | "rotate_half" | "lookup" | "sum" => 1,
        _ => 0,
    }
}

/// An expression without the factors of its operands: the operation, which result, its attributes, the type, and what the operands start at.
type Product<'a> = (&'a str, usize, &'a [String], &'a str, Vec<Id>);

/// What every expression of a system is, but for numbers.
pub(crate) struct Chains {
    /// The value at the start, and the numbers since. `(x · 2) ⊙ w` starts at `x ⊙ w`, or if the system does not have that, at the first
    /// expression that is the same with another number.
    from: Vec<(Id, Linear)>,
    /// For each start, what begins there.
    with: HashMap<Id, Vec<Id>>,
    /// One number for all expressions that are equal without the numbers in them and the names of axes: for `(x · 2) ⊙ w` and `(x ⊙ w) · 2`.
    bare: Vec<usize>,
}

impl Chains {
    pub(crate) fn of(all: &[Expr]) -> Chains {
        let mut chains = Chains { from: vec![], with: HashMap::new(), bare: vec![] };
        let mut products: HashMap<Product, (Id, Linear)> = HashMap::new();
        let mut known: HashMap<(String, usize, Vec<usize>), usize> = HashMap::new();
        for (id, e) in all.iter().enumerate() {
            let number = || number_of(&e.attrs, "by");
            let from = |k: usize| chains.from[e.reads[k]];
            chains.from.push(match (e.op.as_str(), number()) {
                ("scale", Some(n)) => (from(0).0, from(0).1.scaled(n)),
                ("offset", Some(n)) => (from(0).0, from(0).1.offset(n)),
                ("add", _) if from(0).0 == from(1).0 => (from(0).0, from(0).1.and(from(1).1)),
                ("sub", _) if from(0).0 == from(1).0 => (from(0).0, from(0).1.and(from(1).1.scaled(-1.0))),
                (op, _) if moves(&e.elem) && (0..factors(op)).all(|k| from(k).1.is_factor()) && factors(op) > 0 => {
                    let mut starts: Vec<Id> = (0..e.reads.len()).map(|k| if k < factors(op) { from(k).0 } else { e.reads[k] }).collect();
                    if op != "div" && factors(op) == 2 {
                        starts.sort_unstable();
                    }
                    let all = match (op, factors(op)) {
                        ("div", _) => from(0).1.over(from(1).1),
                        (_, 1) => from(0).1,
                        _ => from(0).1.times(from(1).1),
                    };
                    let (first, own) = *products.entry((op, e.result, &e.attrs, &e.elem, starts)).or_insert((id, all));
                    // in a small type it is seen where a number rounded
                    let exact = e.elem != "bf16" || all.rounds + own.rounds == 0;
                    (first, if exact && all.compared(&e.elem, &own) == Compared::Same { Linear::X } else { all.over(own) })
                }
                _ => (id, Linear::X),
            });
            chains.with.entry(chains.from[id].0).or_default().push(id);
            let mut reads: Vec<usize> = e.reads.iter().map(|r| chains.bare[*r]).collect();
            chains.bare.push(if matches!(e.op.as_str(), "scale" | "offset" | "rename" | "flatten" | "unflatten") {
                reads[0]
            } else {
                reads.sort_unstable();
                // a − b is a + b · −1. Inputs have no reads, and are each their own
                let op = if e.op == "sub" { "add".into() } else if reads.is_empty() { format!("{} {id}", e.op) } else { e.op.clone() };
                *known.entry((op, e.result, reads)).or_insert(id)
            });
        }
        chains
    }

    pub(crate) fn from(&self, id: Id) -> (Id, Linear) {
        self.from[id]
    }

    /// Whether these are the same but for numbers.
    pub(crate) fn alike(&self, a: Id, b: Id) -> bool {
        self.bare[a] == self.bare[b]
    }

    /// Whether these are read alike, in any order.
    pub(crate) fn read_alike(&self, a: &[Id], b: &[Id]) -> bool {
        let sorted = |ids: &[Id]| {
            let mut all: Vec<usize> = ids.iter().map(|i| self.bare[*i]).collect();
            all.sort_unstable();
            all
        };
        sorted(a) == sorted(b)
    }

    /// All expressions that are this value with other numbers.
    pub(crate) fn with(&self, id: Id) -> impl Iterator<Item = (Id, Linear)> + '_ {
        self.with.get(&id).into_iter().flatten().map(|k| (*k, self.from[*k].1))
    }
}

/// What reads such a tensor. Everything else could be undone by what follows: `(x · 0.5) ⊙ w` is right if a factor comes later.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Reader<'a> {
    Other,
    /// An operation that no later number can undo. Something else can undo what `exp` reads: its square is that of twice as much.
    Line(&'a str),
    Exchange(Moves),
    /// `return y`, where the system returns this value. No number can come after it.
    Result(Id),
}

impl Reader<'_> {
    /// Whether an operation can make the same of `x · a` and of `x · b`.
    pub(crate) fn undone(self, elem: &str, a: &Linear, b: &Linear) -> bool {
        match self {
            // softmax(x + 1) is softmax(x). Whether something can undo a factor is for `Log::only_weighs`
            Reader::Line("softmax") => Linear { plus: b.plus, ..*a }.compared(elem, b) != Compared::Different,
            // exp(x · 0.5)² is exp(x), 2 cos(x · 0.5)² − 1 is cos(x), log(x) + log(1 + 1 / x) is log(x + 1), -erf(x · -1) is erf(x), 1 / (x · 0.5) · 0.5 is 1 / x, and √x² + 1 is x + 1, of which there is a root
            Reader::Line("exp" | "log" | "erf" | "reciprocal" | "sqrt" | "cos" | "sin") => true,
            _ => a.compared(elem, b) != Compared::Different,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    const X: Linear = Linear::X;

    #[test_case(0.3, 0.1 + 0.2 => 0.0; "the last digit")]
    #[test_case(0.3, 0.2999 => 0.3 - 0.2999; "more than that")]
    #[test_case(f64::NEG_INFINITY, 0.0 => f64::NEG_INFINITY; "infinity less 0")]
    #[test_case(1.0, f64::INFINITY => f64::NEG_INFINITY; "less infinity")]
    fn what_is_left(a: f64, b: f64) -> f64 {
        rest(a, b)
    }

    #[test_case("f32", X.scaled(0.25).scaled(-1.0), X.scaled(-0.25) => Compared::Same; "a sign that comes later")]
    #[test_case("f32", X.scaled(0.1).scaled(3.0), X.scaled(0.3) => Compared::Same; "two factors")]
    #[test_case("bf16", X.scaled(0.1).scaled(3.0), X.scaled(0.3) => Compared::Near; "two factors that round twice")]
    #[test_case("bf16", X.scaled(0.5).scaled(-0.6), X.scaled(-0.3) => Compared::Same; "two factors of which one does not round")]
    #[test_case("f32", X.scaled(-1.0).offset(2.0).scaled(-1.0), X.offset(-2.0) => Compared::Same; "taken from a number")]
    #[test_case("f32", X.offset(2.0).scaled(0.5), X.scaled(0.5).offset(1.0) => Compared::Same; "a factor over a sum")]
    #[test_case("f32", X.offset(2.0).scaled(0.5), X.scaled(0.5).offset(2.0) => Compared::Different; "a factor over a part of a sum")]
    #[test_case("f32", X.offset(1e6).offset(-1e6), X => Compared::Near; "digits that are lost")]
    #[test_case("f32", X.offset(1e6).offset(-1e6 + 0.01), X.offset(0.02) => Compared::Near; "numbers that cannot be told apart next to a large one")]
    #[test_case("f32", X.scaled(1e-40).scaled(1e40), X => Compared::Near; "numbers that are too small on the way")]
    #[test_case("f32", X.scaled(0.75).and(X.scaled(-1.0)), X.scaled(-0.25) => Compared::Same; "the value itself taken away")]
    #[test_case("f32", X.scaled(0.25), X.scaled(-0.25) => Compared::Different; "another sign")]
    #[test_case("f32", X.scaled(0.0), X.scaled(0.0) => Compared::Near; "nothing is left of x")]
    fn numbers(elem: &str, a: Linear, b: Linear) -> Compared {
        a.compared(elem, &b)
    }

    /// `f = l.after(own)`, and `f` of `own` is `l` again.
    #[test_case(X.scaled(2.0).offset(1.0), X.scaled(4.0) => Some((0.5, 1.0)); "a factor")]
    #[test_case(X.scaled(2.0).offset(1.0), X.offset(3.0) => Some((2.0, -5.0)); "a number")]
    #[test_case(X.scaled(0.1).offset(0.3), X.scaled(0.1).offset(0.3) => Some((1.0, 0.0)); "the same")]
    #[test_case(X, X.scaled(0.0).offset(3.0) => None; "nothing is left of x")]
    fn after_another(l: Linear, own: Linear) -> Option<(f64, f64)> {
        let f = l.after(own)?;
        assert_ne!(f.of_line(own).compared("f32", &l), Compared::Different);
        Some((f.by, f.plus))
    }

    #[test]
    fn one_line_in_another() {
        let of = X.scaled(2.0).offset(1.0).of_line(X.scaled(3.0).offset(4.0));
        assert_eq!((of.by, of.plus), (6.0, 9.0));
        assert_eq!(X.scaled(6.0).over(X.scaled(2.0)).by, 3.0);
    }

    #[test]
    fn a_bound_with_numbers() {
        assert_eq!(X.scaled(-2.0).offset(1.0).back(5.0), -2.0);
        assert_eq!(X.offset(0.1).back(0.1), 0.0);
        let far = X.offset(1e6);
        assert_eq!(far.next_to(1e6).offset(-1e6).compared("f32", &X), Compared::Same);
        assert_eq!(far.next_to(0.5).offset(-1e6).compared("f32", &X), Compared::Near);
    }

    #[test_case(4.0 => (2.0, Compared::Same); "a power of 4")]
    #[test_case(2.0 => (2f64.sqrt(), Compared::Near); "a root that rounds")]
    fn roots(by: f64) -> (f64, Compared) {
        let root = X.scaled(by).root();
        // in bf16 a second number that rounds is seen
        (root.by, root.scaled(0.3).compared("bf16", &X.scaled(by.sqrt() * 0.3)))
    }

    #[test]
    fn values_without_numbers() {
        let e = |op: &str, by: &str, reads: &[usize]| Expr { op: op.into(), attrs: if by.is_empty() { vec![] } else { vec![format!("by={by}")] }, reads: reads.to_vec(), result: 0, elem: "f32".into() };
        // x, w, x·2, (x·2)⊙w, w⊙x, (w⊙x)·2 + 1, x⊙x, x·2 − x
        let all = [e("input", "", &[]), e("input", "", &[]), e("scale", "2", &[0]), e("mul", "", &[2, 1]), e("mul", "", &[1, 0]), e("scale", "2", &[4]), e("offset", "1", &[5]), e("mul", "", &[0, 0]), e("sub", "", &[2, 0])];
        let c = Chains::of(&all);
        assert!(c.alike(3, 4) && c.alike(3, 6) && !c.alike(0, 1) && !c.alike(3, 7) && c.read_alike(&[2, 1], &[1, 0]) && !c.read_alike(&[0, 0], &[1, 0]));
        assert_eq!((c.from(6).0, c.from(6).1.by, c.from(6).1.plus), (3, 1.0, 1.0));
        assert_eq!((c.from(3).0, c.from(4).0, c.from(4).1.by), (3, 3, 0.5));
        assert_eq!((c.from(8).0, c.from(8).1.by), (0, 1.0));
        assert_eq!(c.with(0).map(|x| x.0).collect::<Vec<_>>(), [0, 2, 8]);
    }

    /// The run reads another number than the system, and what comes after it can make up for that.
    #[test_case("exp", 0.5 => true; "exp and its square")]
    #[test_case("cos", 0.5 => true; "cos of half the angle")]
    #[test_case("sin", 0.5 => true; "sin of half the angle")]
    #[test_case("log", 0.5 => true; "a logarithm")]
    #[test_case("sqrt", -1.0 => true; "a root")]
    #[test_case("erf", -1.0 => true; "erf of the negative, which is the negative")]
    #[test_case("silu", 0.5 => false; "what nothing can undo")]
    #[test_case("softmax", 0.5 => false; "a softmax, of which only its readers can say")]
    fn made_up_for(op: &str, by: f64) -> bool {
        Reader::Line(op).undone("f32", &X.scaled(by), &X)
    }
}
