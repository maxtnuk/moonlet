//! What an operation of a run computes: the expression of the system that does the same with the same, found by [`Whole::find`].
//!
//! PyTorch counts dimensions and the system names axes. The names of the operands say which axes are multiplied, summed and kept, so there is
//! at most one expression to ask for, and nothing is guessed from shapes.
//!
//! [`Whole::find`]: moonlet_same::Whole::find

pub(crate) mod added;
pub(crate) mod along;
pub(crate) mod apart;
pub(crate) mod formulas;
pub(crate) mod given;
pub(crate) mod hidden;
pub(crate) mod joined;
pub(crate) mod made;
pub(crate) mod norm;
pub(crate) mod numbers;
pub(crate) mod other;
pub(crate) mod products;
pub(crate) mod rotate;
pub(crate) mod rows;
pub(crate) mod shapes;
pub(crate) mod stands;
pub(crate) mod through;
pub(crate) mod uneven;
pub(crate) mod windows;

use moonlet_same::{Expr, Id};
use crate::cells::Cells;
use crate::cells::number::{elem, is_integer};
use crate::compute::numbers::Numbers;
use crate::compute::other::Other;
use crate::log::{Arg, Call, Tensor};
use crate::log::views::VIEWS;
use crate::message::Message;
use crate::piece::Piece;
use crate::system::Program;
use crate::system::chains::{Reader, moves};

/// How well it is known that a run does something else than the system. `different` needs more than that the system has no such operation, because
/// there are always other ways to write a formula: `x[:, 0] * w[0] + x[:, 1] * w[1]` is a `matmul`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Proof {
    /// It is not known here what the run does.
    Open,
    /// The system has no such operation on these values. The run can still get the same result in another way, so it is wrong only if cells differ too.
    Missing,
    /// A number is another one, or cells are in another place. A later step can make up for that, and then the cells of the results are equal.
    Off,
    /// This is wrong even if all cells are equal, such as an exchange that is never done, or another shape.
    Fact,
}

impl From<bool> for Proof {
    fn from(sure: bool) -> Proof {
        if sure { Proof::Fact } else { Proof::Open }
    }
}

impl Proof {
    pub(crate) fn only_if(self, holds: bool) -> Proof {
        if holds { self } else { Proof::Open }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Lost {
    pub(crate) why: Box<Message>,
    pub(crate) place: String,
    pub(crate) proof: Proof,
    pub(crate) told: bool,
    /// Whether the system has no such operation. The run can still use it on another way to a value of the system.
    pub(crate) way: bool,
    /// The operation that gives back what was there before: `log` after `exp`, and `exp` after `log`. Then this was no mistake.
    pub(crate) back: Option<&'static str>,
    /// Whether this was done to a part of a sum, too early. Then the mistake is here, and not where the ranks add up.
    pub(crate) early: bool,
    /// Whether something was only added to that part. One rank can do this for all of them: `(a + b) + c` is `(a + c) + b`.
    pub(crate) adds: Option<Box<Added>>,
    /// The value whose pieces were joined in the wrong order.
    pub(crate) turned: Option<Id>,
    /// If nothing is known of the operation, so that the system can have what it does.
    pub(crate) unknown: Option<Box<Unknown>>,
    /// How to repair it, if that is sure.
    pub(crate) help: Option<Box<str>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Unknown {
    /// The names of what it reads, if these are all values of the system.
    pub(crate) reads: Vec<String>,
}

/// What was added to a part of a sum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Added {
    pub(crate) name: String,
    /// Whether the system adds it to the sum.
    pub(crate) later: bool,
    /// The tensor that has the result, with all of its cells. If another step changed them, adding it later is no repair.
    pub(crate) made: Option<usize>,
    /// How many parts the sum has.
    pub(crate) parts: usize,
}

/// What ends the reason of an operation of which nothing is known.
pub(crate) const UNKNOWN: &str = ", which is not understood here";

impl Lost {
    /// The same reason for `t`, which has all cells of `from`.
    pub(crate) fn moved(mut self, from: &Tensor, t: &Tensor) -> Lost {
        if let Some(a) = self.adds.as_mut().filter(|a| a.made == Some(from.id)) {
            a.made = Some(t.id);
        }
        self
    }

    pub(crate) fn new(proof: impl Into<Proof>, why: impl Into<Message>, place: &str) -> Lost {
        Lost { why: Box::new(why.into()), place: place.into(), proof: proof.into(), told: false, way: false, back: None, early: false, adds: None, turned: None, unknown: None, help: None }
    }

    /// This with the reason of `other`. How well it is known stays the same.
    pub(crate) fn because_of(&self, other: Lost) -> Lost {
        Lost { why: other.why, place: other.place, unknown: other.unknown, help: other.help, ..self.clone() }
    }

    /// Why, with the place if that is another one than the reader is at.
    pub(crate) fn because(&self, place: &str) -> String {
        if self.place.is_empty() || self.place == place { self.why.text.clone() } else { format!("{} ({})", self.why.text, self.place) }
    }

    /// The line to look at, and what to say of it, if the exchange `name` at `place` gets this.
    /// `twice`: what such a mistake does here, if that is known.
    pub(crate) fn given_to(&self, name: &str, place: &str, twice: Option<&str>) -> Seen {
        if self.early && !self.place.is_empty() && self.place != place {
            let note = format!("the `{name}` in {place} {}", twice.unwrap_or("gets something else than in the plan"));
            return Seen { place: self.place.clone(), message: (*self.why).clone().note(note), shown: Shown::Exchange };
        }
        self.seen_at(place, &format!("`{name}` of something else than the plan has"), &format!("the `{name}` at {place} gets what comes from this"))
    }

    /// The same for the result `name` of a rank, which is said at `place`.
    pub(crate) fn made_into(&self, name: &str, place: &str) -> Seen {
        self.seen_at(place, &format!("the result is not `{name}`"), &format!("the result `{name}`{} comes from this", at(place)))
    }

    /// The line to look at is the one that did this, if it is known: at `place` the mistake only shows, and that line can be right.
    fn seen_at(&self, place: &str, here: &str, there: &str) -> Seen {
        if self.place.is_empty() || self.place == place {
            return Seen { place: place.into(), message: self.why.with(format!("{here}: {}", self.why.text)), shown: Shown::Here };
        }
        Seen { place: self.place.clone(), message: (*self.why).clone().note(there), shown: Shown::There }
    }
}

/// The line to look at, and what to say of it.
pub(crate) struct Seen {
    pub(crate) place: String,
    pub(crate) message: Message,
    pub(crate) shown: Shown,
}

/// Where a mistake shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shown {
    /// In the line itself, or the line of the mistake is not known.
    Here,
    /// In an exchange that adds up what was changed too early.
    Exchange,
    /// In another line, which only gets what comes from it.
    There,
}

/// ` at f.py:3`, or nothing for a log that does not say it.
pub(crate) fn at(place: &str) -> String {
    if place.is_empty() { String::new() } else { format!(" at {place}") }
}

/// What a tensor is: a piece of each of these, which are the same up to the names of the axes.
pub(crate) type Known = Result<Vec<Piece>, Lost>;

/// No value of the system, but what a program makes on the way to one that takes several operations.
#[derive(Debug, Clone)]
pub(crate) enum Step {
    Norm(norm::Norm),
    Rows(rows::Rows),
    Numbers(Numbers),
    /// The same number in every cell.
    Constant(f64),
    /// Made without any input, and nothing that the system has.
    Made(Cells),
    /// Made from the numbers of an input, such as a mask.
    Given(given::Given),
    /// Some rows of a tensor that are no equal part of it.
    Uneven(Box<uneven::Uneven>),
    /// Several values one after the other.
    Joined(Box<joined::Joined>),
    /// Parts of a sum that are not added up yet.
    Terms(apart::Terms),
    /// A piece among zeros.
    Placed(apart::Placed),
    /// A value with more cells around it.
    Padded(windows::Padded),
    /// Something over windows that the system does not have, or not with all of these.
    Slide(windows::Slide),
    /// Something else, or a value of the system written in another way.
    Other(Other),
}

impl Step {
    pub(crate) fn lost(&self, program: &Program, reader: Reader, place: &str) -> Lost {
        let why = match self {
            Step::Norm(_) => "a part of an `rmsnorm` that is used for something else".into(),
            Step::Rows(r) => r.what().into(),
            Step::Numbers(n) => return n.lost(program, reader),
            Step::Constant(n) => format!("`{n:?}` in every cell"),
            Step::Given(g) => return g.why.clone(),
            Step::Uneven(u) => return u.lost(program, reader, place),
            Step::Joined(j) => return j.why.clone(),
            Step::Terms(t) => t.what(program),
            Step::Placed(p) => p.what(program),
            Step::Padded(p) => p.what(program),
            Step::Slide(s) => s.what(program),
            Step::Other(o) => return o.lost(program, reader),
            Step::Made(_) => "numbers that the run makes without an input, and that the plan does not have".into(),
        };
        Lost::new(false, why, place)
    }
}

pub(crate) struct Computer<'a> {
    pub(crate) program: &'a Program,
    pub(crate) call: &'a Call,
    pub(crate) rank: usize,
    pub(crate) get: &'a dyn Fn(&Tensor) -> Known,
    pub(crate) step: &'a dyn Fn(&Tensor) -> Option<Step>,
    /// Whether what this makes only weighs other tensors, see `Log::only_weighs`.
    pub(crate) weighs: bool,
}

#[derive(Debug, Clone)]
pub(crate) enum Made {
    Value(Known),
    Step(Step),
}

impl Computer<'_> {
    pub(crate) fn lost(&self, proof: impl Into<Proof>, why: impl Into<Message>) -> Lost {
        Lost::new(proof, why, &self.call.place)
    }

    fn unknown(&self, what: &str) -> Lost {
        let tensors = self.call.args.iter().flat_map(|(_, a)| a.tensors()).map(|t| t.0);
        let reads = tensors.map(|t| Some(self.program.name(self.known(t).ok()?.first()?))).collect::<Option<Vec<_>>>().unwrap_or_default();
        Lost { unknown: Some(Box::new(Unknown { reads })), ..self.lost(false, format!("`{}`{what}{UNKNOWN}", self.op())) }
    }

    pub(crate) fn op(&self) -> &str {
        self.call.plain()
    }

    /// Which dimension `x[:, at]` indexes, and with what. `None` if there are several.
    pub(crate) fn only_index(&self) -> Option<(usize, &Arg)> {
        let Arg::List(all) = self.call.arg("indices") else { return None };
        let mut given = all.iter().enumerate().filter(|(_, a)| **a != Arg::None);
        given.next().filter(|_| given.next().is_none())
    }

    fn read(&self, arg: &str) -> Known {
        match self.call.arg(arg) {
            Arg::Tensor { tensor, .. } => self.known(tensor),
            Arg::Number(_) => Err(self.lost(Proof::Missing.only_if(self.program.understood && !self.program.has_numbers), format!("`{}` with a number, which the plan does not compute", self.op()))),
            _ => Err(self.unknown("")),
        }
    }

    /// PyTorch computes `bf16 + f32` in `f32`, and a system has a line for the conversion. No number changes in a larger type.
    fn widened(&self, arg: &str, out: &Tensor) -> Known {
        let all = self.read(arg)?;
        let wider = |t: &Tensor| matches!((elem(&t.dtype), elem(&out.dtype)), ("bf16" | "f16", "f32" | "f64") | ("f32", "f64"));
        if self.call.arg(arg).tensor().is_some_and(|t| wider(t)) { Ok(self.program.alike(self.unary_of("convert", &all, out, None)?)) } else { Ok(all) }
    }

    pub(crate) fn known(&self, t: &Tensor) -> Known {
        (self.get)(t)
    }

    pub(crate) fn results(&self, outs: &[&Tensor]) -> Vec<Made> {
        self.found_out(outs).into_iter().map(|m| match m {
            Made::Value(Err(e)) => Made::Value(Err(self.why_not_of_rows(outs, e))),
            m => m,
        }).collect()
    }

    fn found_out(&self, outs: &[&Tensor]) -> Vec<Made> {
        // these only wait, and give what they get
        let waits = matches!(self.op(), "wait_tensor" | "_wrap_tensor_autograd");
        // attention in single steps does this between its factors and its product
        let repeats_nothing = self.op() == "expand" && matches!((outs, self.call.arg("self").tensor()), ([o], Some(x)) if o.shape == x.shape && o.dtype == x.dtype);
        if (waits || repeats_nothing)
            && let Some(same) = self.call.args.first().and_then(|a| (self.step)(a.1.tensor()?))
        {
            return vec![Made::Step(same)];
        }
        let cells = if let [out] = outs { self.made(out).map(|c| (c, elem(&out.dtype))) } else { None };
        if let Some((cells, elem)) = &cells {
            let mut found = self.program.tables.find(self.program, cells, elem);
            if found.is_empty() {
                found = self.program.tables.find_part(self.program, cells, elem, self.rank);
            }
            if !found.is_empty() {
                return vec![Made::Value(Ok(self.program.alike(found)))];
            }
        }
        // `mask + mask` is true and not 2, so what is known of sums of numbers does not hold for it
        if self.op().trim_end_matches('_') == "add" && outs.iter().any(|o| o.dtype == "bool") {
            return vec![Made::Value(Err(self.unknown(" of `bool`")))];
        }
        let values = self.values(outs);
        if values.iter().any(|v| v.is_err())
            && let Some(made) = self.apart(outs)
        {
            return made;
        }
        if let ([out], [Err(why)]) = (outs, &values[..])
            && let Some(step) = self.norm_step(out).map(Step::Norm).or_else(|| self.rows_step(out).map(Step::Rows)).or_else(|| self.constant(out)).or(cells.map(|c| Step::Made(c.0))).or_else(|| self.given_step(out, why).map(Step::Given)).or_else(|| self.numbers(out)).or_else(|| self.formula_step(out))
        {
            return vec![Made::Step(step)];
        }
        if let ([out], [Err(_)]) = (outs, &values[..])
            && let Some(all) = self.factors(out).or_else(|| self.through(out))
        {
            return vec![match self.numbered(all.clone(), out) {
                Ok(found) => Made::Value(Ok(self.program.alike(found))),
                Err(_) => Made::Step(Step::Numbers(Numbers { all, elem: elem(&out.dtype).into(), place: self.call.place.clone() })),
            }];
        }
        if values.iter().any(|v| v.is_err())
            && let Some(made) = self.windows(outs[0])
        {
            return std::iter::once(made).chain(values.into_iter().skip(1).map(Made::Value)).collect();
        }
        if values.iter().any(|v| v.is_err())
            && let Some(made) = self.of_joined(outs)
        {
            return values.into_iter().zip(made).map(|(v, m)| m.filter(|_| v.is_err()).unwrap_or(Made::Value(v))).collect();
        }
        if values.iter().any(|v| v.is_err())
            && let Some(made) = self.uneven(outs)
        {
            return values.into_iter().zip(made).map(|(v, m)| if v.is_ok() { Made::Value(v) } else { m }).collect();
        }
        if let ("cat", [Err(why)]) = (self.op(), &values[..])
            && let Some(made) = self.put_together(outs[0], why)
        {
            return vec![made];
        }
        if values.iter().any(|v| v.is_err())
            && let Some(step) = self.padded(outs[0])
        {
            return vec![Made::Step(Step::Padded(step))];
        }
        if let ([out], [Err(why)]) = (outs, &values[..])
            && (why.proof == Proof::Open || why.way)
            && let Some(other) = self.other(out, why)
        {
            return vec![Made::Step(Step::Other(other))];
        }
        values.into_iter().map(Made::Value).collect()
    }

    fn values(&self, outs: &[&Tensor]) -> Vec<Known> {
        let found = self.found(outs).unwrap_or_else(|e| vec![Err(e); outs.len()]);
        outs.iter().zip(found).map(|(t, found)| {
            let mut pieces = found?;
            pieces.retain(|p| p.shape() == t.shape);
            if pieces.is_empty() {
                return Err(self.unknown(&format!(" to the shape {:?}", t.shape)));
            }
            // the system can have it twice, as (x · 2) ⊙ w and as (x ⊙ w) · 2
            if moves(elem(&t.dtype)) {
                let more = self.numbered(self.chains(&pieces), t).unwrap_or_default();
                pieces.extend(more);
            }
            let mut all = vec![];
            self.program.alike(pieces).into_iter().for_each(|p| if !all.contains(&p) { all.push(p) });
            Ok(all)
        }).collect()
    }

    fn found(&self, outs: &[&Tensor]) -> Result<Vec<Known>, Lost> {
        let whole = |a: &str| self.call.arg(a).whole();
        let op = self.op();
        let same_type = |a: &str| self.call.arg(a).tensor().is_some_and(|x| outs.iter().all(|o| o.dtype == x.dtype));
        if VIEWS.contains(&op) {
            let x = self.call.args.first().map(|a| a.0.as_str()).unwrap_or_default();
            if !same_type(x) {
                return Err(self.unknown(" to another element type"));
            }
            return Ok(vec![self.viewed(self.read(x)?, outs[0])]);
        }
        let plain = op.strip_suffix('_').unwrap_or(op);
        if let Some(done) = outs.first().and_then(|o| self.norm_end(o).or_else(|| self.rows_end(o)).or_else(|| self.hidden(o).or_else(|| self.hidden_by_an_input(o)).map(Ok))) {
            return Ok(vec![done]);
        }
        let one = Arg::Number(1.0);
        // PyTorch lets a tensor without dimensions have dimension 0 and -1
        let one_cell = self.call.arg("self").tensor().is_some_and(|t| t.shape.is_empty());
        Ok(match plain {
            "sum" | "mean" | "amax" if one_cell && same_type("self") => vec![self.read("self")],
            "sum" | "mean" | "amax" | "max" | "argmax" | "topk" | "softmax" | "_softmax" | "_safe_softmax" | "log_softmax" | "_log_softmax" | "var" | "std" if one_cell && *self.call.arg("other") == Arg::None => {
                return Err(self.unknown(" of one cell without dimensions"));
            }
            "empty" | "empty_like" | "new_empty" => vec![Err(self.lost(true, "memory that nothing was written to"))],
            "slice" | "select" | "split" | "split_with_sizes" | "unbind" | "narrow" => return self.parts(op, outs),
            "cat" | "stack" => vec![self.cat(outs[0])],
            "expand" | "repeat" if same_type("self") => vec![self.repeated(outs[0])],
            // `x · 1` is `x`. The attention of PyTorch does that too, with its scale
            "mul" | "div" if *self.call.arg("other") == one && same_type("self") && *self.call.arg("rounding_mode") == Arg::None => vec![self.read("self")],
            "copy" => {
                let (to, from) = (self.call.arg("self").tensor(), self.call.arg("src").tensor());
                if to.zip(from).is_none_or(|(a, b)| a.shape != b.shape || a.dtype != b.dtype) {
                    return Err(self.unknown(" to another shape or element type"));
                }
                vec![self.read("src")]
            }
            "_to_copy" if same_type("self") => vec![self.read("self")],
            "_to_copy" if outs.iter().copied().chain(self.call.arg("self").tensor().map(|t| &**t)).all(|t| is_integer(elem(&t.dtype))) => {
                let mut all = self.read("self")?;
                let own = self.unary("convert", outs[0], None).unwrap_or_default();
                // the same numbers, if they fit
                all.retain(|p| match elem(&outs[0].dtype) {
                    "i64" => true,
                    "i32" => self.program.whole.all()[p.of].elem == "i32",
                    _ => false,
                });
                all.extend(own);
                vec![if all.is_empty() { Err(self.unknown(" to smaller numbers")) } else { Ok(all) }]
            }
            "_to_copy" => vec![self.unary("convert", outs[0], None)],
            "mul" | "div" | "add" | "sub" | "rsub" | "neg" if let Some(all) = self.linear(outs[0]) => vec![self.numbered(all, outs[0])],
            "mul" | "div" | "add" | "sub" | "rsub" if self.number("other").is_some() => {
                let x = self.read("self")?;
                if plain != "mul" && plain != "div" {
                    self.whole_sums("offset", &x)?;
                }
                return Err(self.unknown(" with this number"));
            }
            "sub" if *self.call.arg("alpha") == one => vec![self.elementwise("sub", self.widened("self", outs[0])?, self.widened("other", outs[0])?, outs[0])],
            "mm" => vec![self.binary("matmul", ("self", "mat2"), ["ik", "kj", "ij"], outs[0])],
            "bmm" => vec![self.binary("matmul", ("self", "mat2"), ["bik", "bkj", "bij"], outs[0])],
            "mv" => vec![self.binary("matmul", ("self", "vec"), ["ik", "k", "i"], outs[0])],
            "dot" => vec![self.binary("matmul", ("self", "tensor"), ["k", "k", ""], outs[0])],
            "addmm" if *self.call.arg("alpha") == one && *self.call.arg("beta") == one => {
                let product = self.binary("matmul", ("mat1", "mat2"), ["ik", "kj", "ij"], outs[0])?;
                vec![self.elementwise("add", self.read("self")?, self.program.alike(product), outs[0])]
            }
            "add" if *self.call.arg("alpha") == one => vec![self.elementwise("add", self.widened("self", outs[0])?, self.widened("other", outs[0])?, outs[0])],
            "mul" => vec![self.elementwise("mul", self.widened("self", outs[0])?, self.widened("other", outs[0])?, outs[0])],
            "div" if *self.call.arg("rounding_mode") == Arg::None => vec![self.elementwise("div", self.widened("self", outs[0])?, self.widened("other", outs[0])?, outs[0])],
            "maximum" | "minimum" if let Some((x, by)) = [("self", "other"), ("other", "self")].into_iter().find_map(|(x, n)| Some((x, self.number(n)?))) => {
                let name = if plain == "maximum" { "clamp_min" } else { "clamp_max" };
                vec![self.clamped(&self.read(x)?, &[(name, by)], outs[0])]
            }
            "maximum" | "minimum" => vec![self.elementwise(plain, self.read("self")?, self.read("other")?, outs[0])],
            "relu" => vec![self.clamped(&self.read("self")?, &[("clamp_min", 0.0)], outs[0])],
            "clamp" | "clamp_min" | "clamp_max" => vec![self.clamp(outs[0])],
            "sum" => vec![self.sum(outs[0])],
            "amax" => vec![self.largest(outs[0])],
            // the second result says where they are
            "max" if outs.len() == 2 => vec![self.largest(outs[0]), self.argmax(outs[1])],
            "argmax" => vec![self.argmax(outs[0])],
            "square" => vec![self.elementwise("mul", self.read("self")?, self.read("self")?, outs[0])],
            "pow" if *self.call.arg("exponent") == Arg::Number(2.0) => vec![self.elementwise("mul", self.read("self")?, self.read("self")?, outs[0])],
            "pow" if *self.call.arg("exponent") == Arg::Number(0.5) => vec![self.unary("sqrt", outs[0], None)],
            "silu" | "sqrt" | "exp" | "log" | "erf" | "cos" | "sin" => vec![self.unary(plain, outs[0], None)],
            "reciprocal" => vec![self.inverse(outs[0])],
            "softmax" | "_softmax" | "_safe_softmax" => vec![self.unary("softmax", outs[0], Some(whole("dim").ok_or_else(|| self.unknown(""))?))],
            // what depends on the order of `sorted=False` is found by `run::unsorted`
            "topk" if *self.call.arg("largest") == Arg::Bool(true) => return self.topk(outs),
            "embedding" => vec![self.lookup("weight", self.call.arg("indices"), 0, outs[0])],
            "index_select" => vec![self.lookup("self", self.call.arg("index"), whole("dim").ok_or_else(|| self.unknown(""))?, outs[0])],
            "index" => {
                let (k, at) = self.only_index().ok_or_else(|| self.unknown(" with several tensors"))?;
                vec![self.lookup("self", at, k as i64, outs[0])]
            }
            "index_copy" => vec![self.update(self.call.arg("index"), whole("dim").ok_or_else(|| self.unknown(""))?, "source", outs[0])],
            "index_put" if *self.call.arg("accumulate") == Arg::Bool(false) => {
                let (k, at) = self.only_index().ok_or_else(|| self.unknown(" with several tensors"))?;
                vec![self.update(at, k as i64, "values", outs[0])]
            }
            _ if plain.starts_with("_scaled_dot_product_") && !plain.ends_with("backward") => {
                let mut all = vec![Err(self.unknown(", of which this is not the first result")); outs.len()];
                all[0] = self.attention(outs[0]);
                all
            }
            _ if let Some(first) = outs.first().and_then(|o| self.formula(o)) => {
                let mut all = vec![Err(self.unknown(", of which this is not the first result")); outs.len()];
                all[0] = first;
                all
            }
            _ => {
                // what was not understood first says more
                let before = self.call.args.first().and_then(|a| a.1.tensor()).and_then(|t| self.known(t).err()).filter(|e| !e.told);
                return Err(before.map_or_else(|| self.unknown(""), |e| Lost { proof: Proof::Open, ..e }));
            }
        })
    }

    fn not_there(&self, name: &str, reads: &[&Piece], out: &Tensor, result: usize) -> Lost {
        let names: Vec<String> = reads.iter().map(|p| self.program.name(p)).collect();
        let sorted = |mut ids: Vec<Id>| {
            ids.sort_unstable();
            ids
        };
        let near = |e: &&Expr| e.op == name && e.result == result && sorted(e.reads.clone()) == sorted(reads.iter().map(|p| p.of).collect());
        let why = match self.program.whole.all().iter().find(near) {
            Some(e) if e.elem != elem(&out.dtype) && result == 0 => format!("but the result is `{}`, and `{}` in the plan", elem(&out.dtype), e.elem),
            Some(e) if matches!(name, "sub" | "div") && e.reads.iter().ne(reads.iter().map(|p| &p.of)) => "but the plan has them the other way round".into(),
            Some(_) => "but the plan does this along other axes".into(),
            None => "which the plan does not compute".into(),
        };
        // a softmax can be written with exp, a rotation in many ways, √(x ⊙ w) as √x ⊙ √w, log(x ⊙ w) as log x + log w, erf(-x) as -erf(x), and the
        // sum of x ⊙ w as x @ w, or that of x · 2 as twice that of x. So can the largest, which topk, amax and a sort all give
        let sums = name == "matmul" && self.program.whole.all().iter().any(|e| e.op == "sum");
        let part = sums || matches!(name, "exp" | "log" | "erf" | "cos" | "sin" | "sqrt" | "sum" | "amax" | "topk") || self.can_begin_norm(name, reads);
        // the system can take one entry first, and a program last: x[-1] @ w and (x @ w)[-1]
        let later = |e: &Expr| e.op == "select" && e.attrs[0].strip_prefix("axis=").is_some_and(|a| reads.iter().any(|p| p.dims.iter().flatten().any(|d| d.axis == a)));
        // the plan can do this with other numbers in the operands. After a product a later number can make up for that, x ⊙ w · 2 is (x · 2) ⊙ w, and
        // after a softmax of x · 2 in the place of x none can
        let (all, chains) = (self.program.whole.all(), &self.program.chains);
        let own: Vec<Id> = reads.iter().map(|p| p.of).collect();
        let numbers = |e: &Expr| {
            let same = matches!(name, "mul" | "matmul" | "add" | "sub" | "div");
            let fits = e.op == name || same && matches!((e.op.as_str(), name), ("add", "sub") | ("sub", "add"));
            fits && chains.read_alike(&e.reads, &own) && sorted(e.reads.clone()) != sorted(own.clone()) && {
                let ((x, l), (y, m)) = (chains.from(e.reads[0]), chains.from(own[0]));
                same || x != y || Reader::Line(name).undone(&all[own[0]].elem, &m, &l)
            }
        };
        // a rotation can be written with the halves of a value, or with complex numbers
        let turned = |p: &&Piece| self.rotates(p.of) && (name != "matmul" || p.fixed.keys().any(|d| d.count % 2 == 0));
        // numbers can be put together in another order: (x ⊙ cos) ⊙ 2 and x ⊙ (cos ⊙ 2)
        let made = reads.iter().any(|p| self.program.tables.cells(p).is_some());
        // a rank can compute a sum in two steps
        let steps = name == "add" && reads.iter().all(|p| !p.sums.is_empty() && p.of == reads[0].of) && reads[0].sums != reads[1].sums;
        let blind = matches!(name, "mul" | "matmul" | "add" | "sub" | "div" | "maximum" | "minimum") && reads.iter().any(|p| self.program.blind[p.of]);
        let part = part || blind || name == "softmax" && !self.weighs || made || steps || all.iter().any(numbers) || matches!(name, "mul" | "add" | "sub" | "matmul") && reads.iter().any(turned);
        // integers can be the rows of a table, and a run can count the same rows from the end or within a piece of the table
        let sure = self.program.understood && !part && !is_integer(elem(&out.dtype)) && !self.program.whole.all().iter().any(later);
        let way = !self.program.whole.all().iter().any(|e| near(&e));
        Lost { way, ..self.lost(Proof::Missing.only_if(sure), format!("`{name}` of {}, {why}", names.join(" and "))) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;
    use crate::piece::digit::Digit;

    pub(in crate::compute) fn piece(dims: &[&[&str]], fixed: &[(&str, usize)]) -> Piece {
        let digit = |a: &&str| Digit::new(a, 1, 4);
        Piece {
            of: 0,
            dims: dims.iter().map(|d| d.iter().map(digit).collect()).collect(),
            fixed: fixed.iter().map(|(a, k)| (Digit::new(a, 4, 2), *k)).collect(),
            sums: vec![],
        }
    }

    const SUM: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load a ← ext → a : {t:6, k:4/chip} f32
  chip:ld2: load b ← ext → b : {k:4/chip} f32
  chip:m1: matmul a[t, k/chip], b[k/chip] contract=k → c.p : {t:6} f32 +chip  after(chip:ld1, chip:ld2)
  chip:e1: scale c.p[t] by=0.5 → d.p : {t:6} f32 +chip  after(chip:m1)
  nvswitch:ar1: all_reduce d.p group=chip op=sum order=[0 1] → d : {t:6} f32 ^  after(chip:e1)
  return d
";

    /// What is said of both ranks if they do this with their part of the sum, `%2`.
    fn sum(run: &str) -> String {
        let log = |r: usize| {
            let text = format!(r#"moonlet recording 1
torch 2.16.0
rank {r} of 2
input a %0:float32[6,2]&0 at [0,{0}]
input b %1:float32[2]&1 at [{0}]
aten::mv(self=%0, vec=%1) -> %2:float32[6]&2 @ f.py:1
{run}finished
"#, 2 * r);
            (format!("rank{r}.rec"), text)
        };
        said(SUM, &[log(0), log(1)])
    }

    pub(in crate::compute) fn said(system: &str, logs: &[(String, String)]) -> String {
        match crate::follow(&moonlet::System::parse("s", system).unwrap(), logs, &moonlet::ops::known()).unwrap() {
            crate::Answer::Matches(_) | crate::Answer::MatchesIf(..) => "matches".into(),
            crate::Answer::Different(f) => format!("different: {}", crate::message::tests::said(&f[0])),
            crate::Answer::LooksEqual(f) => format!("looks equal: {}", crate::message::tests::said(&f[0])),
            crate::Answer::Unclear(f) => format!("unclear: {}", crate::message::tests::said(&f[0])),
        }
    }

    /// The system converts `x` and computes `line`, and the run leaves the conversion to PyTorch.
    #[test_case("bf16", "f32", "add c[t], w[t]", "add(self=%0, other=%1, alpha=1)" => "matches"; "a sum")]
    #[test_case("bf16", "f32", "add c[t], w[t]", "add(self=%1, other=%0, alpha=1)" => "matches"; "the smaller type second")]
    #[test_case("f16", "f32", "sub w[t], c[t]", "sub(self=%1, other=%0, alpha=1)" => "matches"; "a difference")]
    #[test_case("f16", "f32", "sub w[t], c[t]", "sub(self=%0, other=%1, alpha=1)" => "different"; "a difference the other way")]
    #[test_case("bf16", "f32", "mul c[t], w[t]", "mul(self=%0, other=%1)" => "matches"; "a product")]
    #[test_case("f32", "f64", "div c[t], w[t]", "div(self=%0, other=%1, rounding_mode=none)" => "matches"; "a quotient in f64")]
    #[test_case("f32", "f64", "div c[t], w[t]", "mul(self=%0, other=%1)" => "different"; "another operation")]
    fn a_type_that_pytorch_makes_larger(small: &str, large: &str, line: &str, run: &str) -> String {
        let system = format!(r#"topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{t:6}} {small} ^
  chip:ld2: load w ← ext → w : {{t:6}} {large} ^
  chip:e1: convert x[t] → c : {{t:6}} {large} ^  after(chip:ld1)
  chip:e2: {line} → y : {{t:6}} {large} ^  after(chip:e1, chip:ld2)
  return y
"#);
        let long = |t: &str| t.replace("bf", "bfloat").replacen('f', "float", usize::from(!t.starts_with('b')));
        let log = format!(r#"moonlet recording 1
rank 0 of 1
input x %0:{}[6]&0
input w %1:{}[6]&1
aten::{run} -> %2:{}[6]&2 @ f.py:1
result %2 @ f.py:2
finished
"#, long(small), long(large), long(large));
        said(&system, &[("rank0.rec".into(), log)]).split(':').next().unwrap().into()
    }

    /// A run can count the rows of a table from the end, and has the same rows.
    #[test_case("", "add(self=%0, other=-8, alpha=1)" => "unclear: `offset by=-8.0` of `ids`, which the plan does not compute\n  note: the result `y` at f.py:3 comes from this"; "a number")]
    #[test_case("", "add(self=%0, other=%0, alpha=1)" => "other rows"; "numbers of the run")]
    #[test_case("  chip:e2: offset ids[tok] by=1 → next : {tok:3} i64 ^  after(chip:ld1)\n", "add(self=%0, other=-7, alpha=1)"
        => "unclear: -7.0 is added to `ids`, and 1.0 in the plan\n  note: the result `y` at f.py:3 comes from this"; "another number than in the system")]
    fn numbers_of_rows(line: &str, op: &str) -> String {
        let said = rows_and("i64", line, &format!(r#"input ids %0:int64[3]&0
input t %1:float32[8,4]&1
aten::{op} -> %2:int64[3]&2 @ f.py:1
aten::embedding(weight=%1, indices=%2) -> %3:float32[3,4]&3 @ f.py:2
result %3 @ f.py:3
"#));
        // which cell it is depends on the inputs
        if said.starts_with("different: ") && !said.contains(" in the plan\n") { "other rows".into() } else { said }
    }

    #[test_case(true, "f.py:2" => ("f.py:2".into(), "add of s.p\n  note: the `all_reduce` in f.py:3 gets something else than in the plan".into()); "too early")]
    #[test_case(true, "f.py:3" => ("f.py:3".into(), "`all_reduce` of something else than the plan has: add of s.p".into()); "in the same line")]
    #[test_case(true, "" => ("f.py:3".into(), "`all_reduce` of something else than the plan has: add of s.p".into()); "nobody knows where")]
    #[test_case(false, "f.py:2" => ("f.py:2".into(), "add of s.p\n  note: the `all_reduce` at f.py:3 gets what comes from this".into()); "another reason")]
    fn the_line_to_look_at(early: bool, place: &str) -> (String, String) {
        let seen = Lost { early, ..Lost::new(false, "add of s.p", place) }.given_to("all_reduce", "f.py:3", None);
        (seen.place, crate::message::tests::in_a_line(&seen.message.text, &seen.message.shapes, &seen.message.notes))
    }

    /// Both ranks do something with their part of a sum before it is added up. A factor can be there, and a number would be added twice.
    #[test_case("mul" => "matches"; "a factor")]
    #[test_case("add" => "different: `offset` of `c.p`, before the ranks added up their parts\n  note: the `all_reduce` in f.py:3 gets something else than in the plan"; "a number that is added")]
    fn a_number_and_a_part_of_a_sum(op: &str) -> String {
        sum(&format!(r#"aten::{op}(self=%2, other=0.5, alpha=1) -> %3:float32[6]&3 @ f.py:2
begin 0 c10d::allreduce_(tensors=[%3]) group 0 [0,1] reduce sum @ f.py:3
waited 0
result %3 @ f.py:4
"#))
    }

    /// `exp` and `log` take each other back, also on a part of a sum. With the factor of the system the run is right.
    #[test_case("exp", "log", 0.5 => "unclear: `exp` of `c.p`, before the ranks added up their parts\n  note: the `all_reduce` in f.py:3 gets something else than in the plan"; "log after exp")]
    #[test_case("log", "exp", 0.5 => "unclear: `log` of `c.p`, before the ranks added up their parts\n  note: the `all_reduce` in f.py:3 gets something else than in the plan"; "exp after log")]
    #[test_case("exp", "log", 1.0 => "different: `exp` of `c.p`, before the ranks added up their parts\n  note: the `all_reduce` in f.py:3 gets something else than in the plan"; "log after exp, and no factor")]
    #[test_case("exp", "exp", 0.5 => "different: `exp` of `c.p`, before the ranks added up their parts\n  note: the `all_reduce` in f.py:3 gets something else than in the plan"; "exp twice")]
    #[test_case("sqrt", "log", 0.5 => "different: `sqrt` of `c.p`, before the ranks added up their parts\n  note: the `all_reduce` in f.py:3 gets something else than in the plan"; "log after something else")]
    fn a_function_and_its_inverse_on_a_part_of_a_sum(first: &str, then: &str, by: f64) -> String {
        sum(&format!(r#"aten::{first}(self=%2) -> %3:float32[6]&3 @ f.py:2
aten::{then}(self=%3) -> %4:float32[6]&4 @ f.py:2
aten::mul(self=%4, other={by}) -> %5:float32[6]&5 @ f.py:2
begin 0 c10d::allreduce_(tensors=[%5]) group 0 [0,1] reduce sum @ f.py:3
waited 0
result %5 @ f.py:4
"#))
    }

    /// An exchange writes to a tensor that got another shape after it began.
    #[test]
    fn another_shape_before_the_wait() {
        let said = sum(r#"aten::mul(self=%2, other=0.5) -> %3:float32[6]&3 @ f.py:2
aten::unsqueeze(self=%3, dim=0) -> %4:float32[1,6]&3 @ f.py:3
begin 0 c10d::allreduce_(tensors=[%4]) group 0 [0,1] reduce sum @ f.py:4
aten::squeeze_(self=!%4, dim=0) -> %4:float32[6]&3 @ f.py:5
waited 0
result %4 @ f.py:6
"#);
        assert!(said.starts_with("unclear: ") && said.contains("`aten::squeeze_` before it is waited for"), "{said}");
    }

    /// Rows of a table for numbers of the type `system`, and what a run with other numbers says.
    fn rows(system: &str, run: &str) -> String {
        rows_and(system, "", run)
    }

    fn rows_and(system: &str, line: &str, run: &str) -> String {
        let text = format!(r#"topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load ids ← ext → ids : {{tok:3}} {system} ^
  chip:ld2: load t ← ext → t : {{v:8, h:4}} f32 ^
  chip:e1: lookup t[v, h], ids[tok] axis=v → y : {{tok:3, h:4}} f32 ^  after(chip:ld1, chip:ld2)
{line}  return y
"#);
        let log = format!(r#"moonlet recording 1
torch 2.16.0
rank 0 of 1
{run}finished
"#);
        said(&text, &[("r".into(), log)])
    }

    #[test_case("i32", "int64", "int32" => "matches"; "long numbers for short ones")]
    #[test_case("i64", "int32", "int64" => "matches"; "short numbers for long ones")]
    #[test_case("i64", "int64", "int32" => "looks equal: `_to_copy` to smaller numbers, which is not understood here\n  note: the result `y` at f.py:3 comes from this"; "numbers that may not fit")]
    #[test_case("i32", "float32", "int64" => "different: the input `ids` is `f32`, and `i32` in the plan"; "numbers that are not whole")]
    fn sizes_of_whole_numbers(system: &str, from: &str, to: &str) -> String {
        rows(system, &format!(r#"input ids %0:{from}[3]&0
input t %1:float32[8,4]&1
aten::_to_copy(self=%0) -> %2:{to}[3]&2 @ f.py:1
aten::embedding(weight=%1, indices=%2) -> %3:float32[3,4]&3 @ f.py:2
result %3 @ f.py:3
"#))
    }

    /// The first number of a `topk` of the system is where the largest cell is.
    #[test_case("argmax(self=%0, dim=-1, keepdim=false) -> %9:int64[2]&9" => "matches"; "of each row")]
    #[test_case("max(self=%0, dim=1, keepdim=false) -> [%8:float32[2]&8, %9:int64[2]&9]" => "matches"; "with the cell itself")]
    #[test_case("argmax(self=%0, dim=1, keepdim=true) -> %7:int64[2,1]&7 @ f.py:2\naten::squeeze(self=%7, dim=1) -> %9:int64[2]&7" => "matches"; "with a dimension that goes later")]
    #[test_case("argmin(self=%0, dim=1, keepdim=false) -> %9:int64[2]&9" => "different"; "the smallest one")]
    #[test_case("argmax(self=%1, dim=0, keepdim=false) -> %9:int64[2]&9" => "different"; "along another dimension")]
    fn where_the_largest_is(line: &str) -> &'static str {
        let system = r#"topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:2, h:2} f32 ^
  chip:e1: topk x[t, h] over=h k=best:2 → v : {t:2, best:2} f32 ^, id : {t:2, best:2} i32 ^  after(chip:ld1)
  chip:e2: select id[t, best] axis=best index=0 → a : {t:2} i32 ^  after(chip:e1)
  chip:e3: convert a[t] → y : {t:2} i64 ^  after(chip:e2)
  return y
"#;
        let log = format!(r#"moonlet recording 1
torch 2.16.0
rank 0 of 1
input x %0:float32[2,2]&0 at [0,0]
aten::view(self=%0, size=[2, 2]) -> %1:float32[2,2]&0 @ f.py:1
aten::{line} @ f.py:2
result %9 @ f.py:3
finished
"#);
        match crate::follow(&moonlet::System::parse("s", system).unwrap(), &[("r".into(), log)], &moonlet::ops::known()).unwrap() {
            crate::Answer::Matches(_) | crate::Answer::MatchesIf(..) => "matches",
            crate::Answer::Different(_) => "different",
            crate::Answer::LooksEqual(_) => "looks equal",
            crate::Answer::Unclear(_) => "unclear",
        }
    }
}
