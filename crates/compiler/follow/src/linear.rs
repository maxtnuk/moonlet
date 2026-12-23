//! Numbers that one value is multiplied by and that are added to it: `x · by + plus`.
//!
//! The system has `scale x by=-0.25`, and a program can write `-(x * 0.25)`, `x / 2 / -2` or `x * 0.75 - x`. None of the first steps is a
//! value of the system, and none of them is a mistake. So they are put together, and compared with the system once something else reads the
//! result:
//!
//! ```text
//! a = x * 0.25        x · 0.25 + 0
//! b = -a              x · -0.25 + 0, a value of the system
//! y = silu(a)         a mistake for sure: nothing can still change what silu got
//! ```

use crate::compute::{is_whole, Lost};
use crate::ir::{Moves, Program};
use crate::number::{compared, Compared};
use crate::piece::Piece;
use moonlet_same::{Expr, Id};
use std::collections::HashMap;

/// `x · by + plus`, and how it was computed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Linear {
    pub(crate) by: f64,
    pub(crate) plus: f64,
    /// The largest that these were on the way. If they are much smaller now, the last digits of x are lost: `x + 1e6 - 1e6`.
    most: (f64, f64),
    /// How many steps rounded.
    rounds: usize,
    /// A step went where numbers end, such as `x * 1e-40 * 1e40`.
    wild: bool,
}

impl Linear {
    pub(crate) const X: Linear = Linear { by: 1.0, plus: 0.0, most: (1.0, 0.0), rounds: 0, wild: false };

    pub(crate) fn scaled(self, n: f64) -> Linear {
        let exact = n.abs().log2().fract() == 0.0;
        Linear { by: self.by * n, plus: self.plus * n, most: (self.most.0 * n.abs(), self.most.1 * n.abs()), rounds: self.rounds + usize::from(!exact), wild: self.wild }.checked()
    }

    pub(crate) fn offset(self, n: f64) -> Linear {
        self.and(Linear { by: 0.0, plus: n, most: (0.0, n.abs()), rounds: 0, wild: false })
    }

    /// The sum of both, for the same x.
    pub(crate) fn and(self, other: Linear) -> Linear {
        let (by, plus) = (self.by + other.by, self.plus + other.plus);
        let most = (self.most.0.max(other.most.0).max(by.abs()), self.most.1.max(other.most.1).max(plus.abs()));
        Linear { by, plus, most, rounds: self.rounds + other.rounds + 1, wild: self.wild || other.wild }.checked()
    }

    fn of(&self, name: &str) -> String {
        match self.plus {
            0.0 => format!("{name} · {:?}", self.by),
            n => format!("{name} · {:?} {} {:?}", self.by, if n < 0.0 { "-" } else { "+" }, n.abs()),
        }
    }

    fn checked(self) -> Linear {
        Linear { wild: self.wild || !self.by.is_finite() || !self.plus.is_finite() || !(1e-9..1e9).contains(&self.by.abs()), ..self }
    }

    /// Whether the result is that of one line, but for a few of the last digits.
    fn is_exact(&self, elem: &str) -> bool {
        // a smaller type loses more with every step
        let steps = matches!(elem, "f32" | "f64" | "i64" | "i32") || self.rounds <= 1;
        steps && !self.wild && self.most.0 <= 4.0 * self.by.abs() && self.most.1 <= 4.0 * self.plus.abs()
    }

    /// Whether cells of this type can tell the two apart.
    pub(crate) fn compared(&self, elem: &str, other: &Linear) -> Compared {
        // how much two numbers differ is seen next to the largest that was there
        let number = |a: f64, b: f64, most: f64| match compared(elem, a, b) {
            Compared::Different if compared(elem, most + (a - b), most) != Compared::Different => Compared::Near,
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

/// What every expression of a system is, but for numbers.
pub(crate) struct Chains {
    /// The value at the start, and the numbers since.
    from: Vec<(Id, Linear)>,
    /// The same for two expressions that are equal without any number in them, with the names of axes left out: `(x · 2) ⊙ w` and `(x ⊙ w) · 2`.
    bare: Vec<usize>,
}

impl Chains {
    pub(crate) fn of(all: &[Expr]) -> Chains {
        let mut chains = Chains { from: vec![], bare: vec![] };
        let mut known: HashMap<(String, usize, Vec<usize>), usize> = HashMap::new();
        for (id, e) in all.iter().enumerate() {
            let number = || e.attrs.first().and_then(|a| a.strip_prefix("by=")?.parse::<f64>().ok());
            let from = |k: usize| chains.from[e.reads[k]];
            chains.from.push(match (e.op.as_str(), number()) {
                ("scale", Some(n)) => (from(0).0, from(0).1.scaled(n)),
                ("offset", Some(n)) => (from(0).0, from(0).1.offset(n)),
                ("add", _) if from(0).0 == from(1).0 => (from(0).0, from(0).1.and(from(1).1)),
                ("sub", _) if from(0).0 == from(1).0 => (from(0).0, from(0).1.and(from(1).1.scaled(-1.0))),
                _ => (id, Linear::X),
            });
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
        self.from.iter().enumerate().filter(move |(_, (from, _))| *from == id).map(|(k, (_, l))| (k, *l))
    }
}

/// A tensor that is a value of the system with numbers that the system does not have for it.
#[derive(Debug, Clone)]
pub(crate) struct Numbers {
    /// Each piece that x is.
    pub(crate) all: Vec<(Piece, Linear)>,
    pub(crate) elem: String,
    pub(crate) place: String,
}

/// What reads such a tensor. Everything else could be undone by what follows: `(x · 0.5) ⊙ w` is right if a factor comes later.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Reader<'a> {
    Other,
    /// An operation that no later number can undo, such as softmax.
    Line(&'a str),
    Exchange(Moves),
    /// It is returned, where the system returns this.
    Result(Id),
}

impl Numbers {
    /// What it is, and whether that is a mistake for sure.
    pub(crate) fn lost(&self, program: &Program, reader: Reader) -> Lost {
        let chains = &program.chains;
        // what the system has where the run has this
        let there: Vec<Id> = match reader {
            Reader::Other => vec![],
            Reader::Line(op) => program.whole.all().iter().filter(|e| e.op == op).map(|e| e.reads[0]).collect(),
            Reader::Exchange(moves) => program.exchanges.iter().filter(|x| x.moves == moves).map(|x| x.of).filter(|of| chains.from(*of).0 != *of).collect(),
            Reader::Result(id) => vec![id],
        };
        let pairs: Vec<(Linear, Linear)> = self.all.iter().flat_map(|(p, l)| there.iter().map(|of| chains.from(*of)).filter(|(from, _)| *from == p.of).map(|(_, own)| (*l, own))).collect();
        // softmax(x + 1) is softmax(x), cos(-x) is cos(x), and exp(-x) can be what is divided by. sqrt((x + 1) · 4) is sqrt(x + 1) · 2
        let undone = |a: &Linear, b: &Linear| match reader {
            Reader::Line("softmax") => Linear { plus: b.plus, ..*a }.compared(&self.elem, b) != Compared::Different,
            Reader::Line("exp" | "cos" | "sin") => compared(&self.elem, a.by.abs(), b.by.abs()) != Compared::Different,
            Reader::Line("sqrt") if a.by / b.by > 0.0 => a.compared(&self.elem, &b.scaled(a.by / b.by)) != Compared::Different,
            _ => a.compared(&self.elem, b) != Compared::Different,
        };
        let known = match reader {
            // nothing comes after it, so that it is another formula is enough
            Reader::Result(id) if pairs.is_empty() => !program.has_numbers && self.all.iter().all(|(p, _)| !chains.alike(p.of, id)),
            _ => !pairs.is_empty(),
        };
        let sure = program.understood && !is_whole(&self.elem) && known && pairs.iter().all(|(a, b)| !undone(a, b));
        // the other numbers for this value, to say what could be meant
        let any = |l: &Linear| *l != Linear::X;
        let own = pairs.iter().map(|x| x.1).find(any).or_else(|| self.all.iter().find_map(|(p, _)| chains.with(p.of).map(|x| x.1).find(any)));
        let (p, l) = &self.all[0];
        let name = program.name(p);
        let close = |l: &Linear| chains.with(p.of).any(|(_, o)| l.compared(&self.elem, &o) == Compared::Near);
        let why = match (l, own) {
            _ if close(l) => format!("{}, as in the system, but computed in steps that can lose digits", l.of(&name)),
            (l, Some(o)) if l.plus == 0.0 && o.plus == 0.0 => format!("scale of {name} by={:?}, and by={:?} in the system", l.by, o.by),
            (l, Some(o)) if l.by == 1.0 && o.by == 1.0 => format!("offset of {name} by={:?}, and by={:?} in the system", l.plus, o.plus),
            (l, Some(o)) => format!("{}, and {} in the system", l.of(&name), o.of(&name)),
            (l, None) if l.plus == 0.0 => format!("scale by={:?} of {name}, which the system does not compute", l.by),
            (l, None) if l.by == 1.0 => format!("offset by={:?} of {name}, which the system does not compute", l.plus),
            (l, None) => format!("{}, which the system does not compute", l.of(&name)),
        };
        Lost { why, place: self.place.clone(), sure, told: false, way: false }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    const X: Linear = Linear::X;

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

    #[test]
    fn values_without_numbers() {
        let e = |op: &str, by: &str, reads: &[usize]| Expr { op: op.into(), attrs: if by.is_empty() { vec![] } else { vec![format!("by={by}")] }, reads: reads.to_vec(), result: 0, elem: "f32".into() };
        // x, w, x·2, (x·2)⊙w, w⊙x, (w⊙x)·2 + 1, x⊙x, x·2 − x
        let all = [e("input", "", &[]), e("input", "", &[]), e("scale", "2", &[0]), e("mul", "", &[2, 1]), e("mul", "", &[1, 0]), e("scale", "2", &[4]), e("offset", "1", &[5]), e("mul", "", &[0, 0]), e("sub", "", &[2, 0])];
        let c = Chains::of(&all);
        assert!(c.alike(3, 4) && c.alike(3, 6) && !c.alike(0, 1) && !c.alike(3, 7) && c.read_alike(&[2, 1], &[1, 0]) && !c.read_alike(&[0, 0], &[1, 0]));
        assert_eq!((c.from(6).0, c.from(6).1.by, c.from(6).1.plus), (4, 2.0, 1.0));
        assert_eq!((c.from(8).0, c.from(8).1.by), (0, 1.0));
        assert_eq!(c.with(0).map(|x| x.0).collect::<Vec<_>>(), [0, 2, 8]);
    }

    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:6} f32
  chip:ld2: load w ← ext → w : {t:6} f32
  chip:e1: scale x[t] by=0.5 → a : {t:6} f32  after(chip:ld1)
  chip:e2: mul a[t], w[t] → b : {t:6} f32  after(chip:e1, chip:ld2)
  chip:e3: mul x[t], w[t] → c : {t:6} f32  after(chip:ld1, chip:ld2)
  chip:e4: scale c[t] by=0.5 → d : {t:6} f32  after(chip:e3)
  return b
";

    /// `(x · 0.5) ⊙ w` in other ways. The system has the last one also as a value, but not as its result.
    #[test_case("aten::mul(self=%0, other=0.5) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other=%1) -> %3:float32[6]&3 @ f.py:1\n" => "matches"; "as the system does it")]
    #[test_case("aten::mul(self=%0, other=%1) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other=0.5) -> %3:float32[6]&3 @ f.py:1\n" => "unclear"; "the factor last")]
    #[test_case("aten::mul(self=%1, other=0.5) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other=%0) -> %3:float32[6]&3 @ f.py:1\n" => "unclear"; "the factor with w")]
    #[test_case("aten::mul(self=%0, other=0.5) -> %3:float32[6]&3 @ f.py:1\n" => "different"; "without w")]
    #[test_case("aten::silu(self=%0) -> %3:float32[6]&3 @ f.py:1\n" => "different"; "another formula")]
    #[test_case("aten::full(size=[], fill_value=0.5) -> %4:float32[]&4 @ f.py:1\naten::mul(self=%0, other=%4) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other=%1) -> %3:float32[6]&3 @ f.py:1\n" => "matches"; "a tensor with one number")]
    #[test_case("aten::full(size=[], fill_value=0.5) -> %4:float32[]&4 @ f.py:1\naten::add_(self=!%4, other=1, alpha=1) -> %4 @ f.py:1\naten::mul(self=%0, other=%4) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other=%1) -> %3:float32[6]&3 @ f.py:1\n" => "different"; "a number that changed")]
    #[test_case("aten::lift_fresh(self=%4:float32[]&4, value=0.5) -> %4 @ f.py:1\naten::mul(self=%0, other=%4) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other=%1) -> %3:float32[6]&3 @ f.py:1\n" => "matches"; "a number of the program in a tensor")]
    #[test_case("aten::lift_fresh(self=%4:float32[1]&4, value=0.5) -> %4 @ f.py:1\naten::mul(self=%0, other=%4) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other=%1) -> %3:float32[6]&3 @ f.py:1\n" => "matches"; "in a tensor with an axis")]
    #[test_case("aten::lift_fresh(self=%4:float32[]&4) -> %4 @ f.py:1\naten::mul(self=%0, other=%4) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other=%1) -> %3:float32[6]&3 @ f.py:1\n" => "unclear"; "a tensor of which the log has no number")]
    #[test_case("aten::lift_fresh(self=%4:float32[1,1]&4, value=0.5) -> %4 @ f.py:1\naten::mul(self=%0, other=%4) -> %2:float32[1,6]&2 @ f.py:1\naten::mul(self=%2, other=%1) -> %5:float32[1,6]&5 @ f.py:1\naten::view(self=%5, size=[6]) -> %3:float32[6]&5 @ f.py:1\n" => "unclear"; "in a tensor that gives the result an axis")]
    fn ways(run: &str) -> &'static str {
        said(SYSTEM, &["0"], run)
    }

    /// The system has only `(x · 0.5) ⊙ w`, and the run does the product first.
    #[test]
    fn a_product_that_the_system_has_with_a_number() {
        let (before, rest) = SYSTEM.split_once("  chip:e3").unwrap();
        let system = format!("{before}{}", &rest[rest.find("  return").unwrap()..]);
        assert_eq!(said(&system, &["0"], "aten::mul(self=%0, other=%1) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other=0.5) -> %3:float32[6]&3 @ f.py:1\n"), "unclear");
    }

    /// The system has `sqrt(x + 0.25) ⊙ w`. A factor of all that a root reads can be taken out behind it.
    #[test_case("aten::mul(self=%0, other=4) -> %2:float32[6]&2 @ f.py:1\naten::add(self=%2, other=1, alpha=1) -> %3:float32[6]&3 @ f.py:1" => "unclear"; "all of it times 4")]
    #[test_case("aten::add(self=%0, other=0.25, alpha=1) -> %3:float32[6]&3 @ f.py:1" => "different"; "a wrong factor behind the root")]
    #[test_case("aten::mul(self=%0, other=4) -> %2:float32[6]&2 @ f.py:1\naten::add(self=%2, other=0.25, alpha=1) -> %3:float32[6]&3 @ f.py:1" => "different"; "a part of it times 4")]
    #[test_case("aten::mul(self=%0, other=-1) -> %2:float32[6]&2 @ f.py:1\naten::sub(self=%2, other=0.25, alpha=1) -> %3:float32[6]&3 @ f.py:1" => "different"; "another sign")]
    fn numbers_before_a_root(before: &str) -> &'static str {
        let (head, _) = SYSTEM.split_once("  chip:e1").unwrap();
        let system = format!("{head}  chip:e1: offset x[t] by=0.25 → a : {{t:6}} f32  after(chip:ld1)\n  chip:e2: sqrt a[t] → b : {{t:6}} f32  after(chip:e1)\n  chip:e3: mul b[t], w[t] → c : {{t:6}} f32  after(chip:e2, chip:ld2)\n  return c\n");
        let after = "aten::sqrt(self=%3) -> %4:float32[6]&4 @ f.py:2\naten::mul(self=%4, other=%1) -> %5:float32[6]&5 @ f.py:2\naten::div(self=%5, other=2) -> %3:float32[6]&6 @ f.py:2\n";
        said(&system, &["0"], &format!("{before}\n{after}"))
    }

    /// Half of each part is added up, and the sum doubled. The system adds up the parts.
    #[test]
    fn numbers_on_both_sides_of_an_exchange() {
        let system = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram
  chip:ld1: load x ← ext → x : {t:6, k:2/chip} f32\n  chip:ld2: load w ← ext → w : {k:2/chip} f32
  chip:m1: matmul x[t, k/chip], w[k/chip] contract=k → y.p : {t:6} f32 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {t:6} f32 ^  after(chip:m1)\n  return y\n";
        let run = "aten::mv(self=%0, vec=%1) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other=0.5) -> %3:float32[6]&3 @ f.py:1\n\
begin 0 c10d::allreduce_(tensors=[%3]) group 0 [0,1] reduce sum @ f.py:1\nwaited 0\naten::mul_(self=!%3, other=2) -> %3 @ f.py:1\n";
        assert_eq!(said(system, &["0", "1"], run), "unclear");
    }

    fn said(system: &str, starts: &[&str], run: &str) -> &'static str {
        let n = starts.len();
        let logs: Vec<_> = starts.iter().enumerate().map(|(r, k)| {
            let inputs = if n == 1 { "input x %0:float32[6]&0\ninput w %1:float32[6]&1\n".into() } else { format!("input x %0:float32[6,1]&0 at [0,{k}]\ninput w %1:float32[1]&1 at [{k}]\n") };
            (format!("r{r}"), format!("moonlet log 1\ntorch 2.16.0\nrank {r} of {n}\n{inputs}{run}result %3 @ f.py:2\nfinished\n"))
        }).collect();
        match crate::follow(&moonlet::System::parse("s", system).unwrap(), &logs, &moonlet::ops::known()).unwrap() {
            crate::Answer::Matches(_) => "matches",
            crate::Answer::Different(_) => "different",
            crate::Answer::Unclear(_) => "unclear",
        }
    }
}
