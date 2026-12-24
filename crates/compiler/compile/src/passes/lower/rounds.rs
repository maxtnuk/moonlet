//! The lines that a loop needs beyond those of its layers, if a layer has to know its number.
//!
//! In the program `tokens` (see [`crate::passes`]) a layer reads one entry of `last_mul`, and gives one of `all`:
//!
//! ```text
//! # tokens after flatten
//!   last, all = repeat step over tok (s ; last_mul)
//! ```
//!
//! ```text
//! # tokens after divide
//!       step, 5 times over tok, from s; every layer gives what it gets
//!       all has what every layer gives beyond that
//!       every layer looks up its entry of last_mul
//! ```
//!
//! ```text
//! # tokens after lower
//!   chip:e2: position axis=tok → last.numbers : {tok:5} i32 ^
//!   chip:e3: select last.numbers[tok] axis=tok index=0 → last.start : {} i32 ^  after(chip:e2)
//!   chip:e4: scale last.numbers[tok] by=0 → last.zeros : {tok:5} i32 ^  after(chip:e2)
//!   chip:e5: offset last.zeros[tok] by=1 → last.ones : {tok:5} i32 ^  after(chip:e4)
//!   chip:e6: convert last.ones[tok] → last.ones1 : {tok:5} f32 ^  after(chip:e5)
//!   chip:lp1: loop l:5 carry s@l=s, s@l.count=last.start → last : {h:2} f32 ^, last.end : {} i32 ^, all : {tok:5, h:2} f32 ^  after(chip:ld2, chip:e3, chip:e1, chip:e6)
//!     chip:e1@l: lookup last_mul[tok, h], s@l.count[] axis=tok → x@l : {h:2} f32 ^
//!     chip:e2@l: add s@l[h], x@l[h] → s_2@l : {h:2} f32 ^  after(chip:e1@l)
//!     chip:e3@l: silu s_2@l[h] → step_2@l : {h:2} f32 ^  after(chip:e2@l)
//!     chip:e4@l: offset s@l.count[] by=1 → s@l.next : {} i32 ^
//!     chip:e5@l: mul last.ones1[tok/l], step_2@l[h] → step_2@l.all1 : {tok:5/l, h:2} f32  after(chip:e3@l)
//!     yield s_2@l, s@l.next, step_2@l.all1
//! ```
//!
//! The IR has no other way to say "the entry of this round": `@l` is only a part of a name.

use super::names::{named, Series};
use super::template::{Draft, Line, Source};
use crate::divided::{Argument, Divided, Repeat, TOP};
use crate::error::LowerError;
use crate::plan::shape::Shape;
use crate::plan::table::{AxisId, Id, ValueId};
use moonlet::dtype::{i32 as whole_numbers, Elem};
use moonlet::{Attr, Decimal, Digit, Mark, MarkKind, Op, Operand, Placement, Type, ValueName};

/// The instructions of these lines, which the pass `divide` does not see.
pub(super) const ADDED: &[&str] = &["position", "select", "scale", "offset", "convert", "lookup", "mul"];

/// The number of the round, among the values of the body.
pub(super) const COUNT: &str = "count";

/// What a loop reads and makes that is always one, see [`Repeat::always`].
#[derive(Debug, Default)]
pub(super) struct Rounds {
    /// The number of the first round, if the layers need it.
    pub(super) start: Option<Source>,
    /// A tensor of ones along the axis of the layers, for each element type of [`Divided::joined`].
    pub(super) ones: Vec<Source>,
    /// All results of the loop, in its order.
    pub(super) outs: Vec<(ValueName, Type)>,
}

impl Divided {
    /// The element types of the results that have those of all layers, once each.
    fn joined(&self, r: &Repeat) -> Vec<&Elem> {
        let mut all = vec![];
        for (_, v) in &r.joined {
            let e = &self.bodies[TOP].values[*v].shape.elem;
            if !all.contains(&e) {
                all.push(e);
            }
        }
        all
    }
}

fn numbers(axes: &[AxisId]) -> Shape {
    let none = Shape { axes: vec![], partial: vec![], elem: whole_numbers() };
    axes.iter().fold(none, |s, a| s.along(*a))
}

fn by(n: f64) -> Vec<Attr> {
    vec![Attr::Decimal(Decimal::new(n).expect("a number"))]
}

impl Draft<'_> {
    /// Adds a line. The operands have the names that they have in the function; the linker gives them others.
    fn add(&mut self, name: &str, reads: Vec<(Source, Operand)>, attrs: Vec<Attr>, makes: (ValueName, Type)) -> Result<Source, LowerError> {
        let def = self.cx.instructions.find(name).ok_or_else(|| LowerError::NoInstruction { name: name.to_string() })?;
        let (reads, operands) = reads.into_iter().unzip();
        let op = Op::of(def, operands, attrs)?;
        let id = self.count(Series::Other);
        self.lines.push(Line { binary: self.levels.leaf.clone(), id, op, reads, makes: vec![makes] });
        Ok(Source::Line(self.lines.len() - 1, 0))
    }

    /// The lines before a loop.
    pub(super) fn before_rounds(&mut self, r: &Repeat) -> Result<(), LowerError> {
        let plan = self.plan;
        let base = &self.body.values[r.makes[0]].name;
        let axis = Attr::Axis(plan.axes[r.axis].name.clone());
        let all = numbers(&[r.axis]);
        let mut rounds = Rounds::default();
        if r.counts() {
            let made = |suffix: &str, s: &Shape| (named(base, Some(suffix)), plan.shape_type(s));
            let read = |s: Source| vec![(s, plan.operand(base, &all))];
            let n = self.add("position", vec![], vec![axis.clone()], made("numbers", &all))?;
            rounds.start = Some(self.add("select", read(n), vec![axis, Attr::Number(0)], made("start", &numbers(&[])))?);
            if !r.joined.is_empty() {
                let zeros = self.add("scale", read(n), by(0.0), made("zeros", &all))?;
                let ones = self.add("offset", read(zeros), by(1.0), made("ones", &all))?;
                for (k, elem) in self.ir.joined(r).into_iter().enumerate() {
                    let to = Shape { elem: elem.clone(), ..all.clone() };
                    let one = if *elem == all.elem { ones } else { self.add("convert", read(ones), vec![], made(&format!("ones{}", k + 1), &to))? };
                    rounds.ones.push(one);
                }
            }
        }
        for (k, v) in r.results().enumerate() {
            if k == r.makes.len() && r.counts() {
                rounds.outs.push(self.end(r));
            }
            rounds.outs.push((self.result(v), plan.shape_type(&self.body.values[v].shape)));
            self.from.insert(v, Source::Result(r.function, k + usize::from(k >= r.makes.len() && r.counts())));
        }
        if r.joined.is_empty() && r.counts() {
            rounds.outs.push(self.end(r));
        }
        self.rounds.insert(r.function, rounds);
        Ok(())
    }

    /// The number after the last round, which nobody reads.
    fn end(&self, r: &Repeat) -> (ValueName, Type) {
        (named(&self.body.values[r.makes[0]].name, Some("end")), self.plan.shape_type(&numbers(&[])))
    }

    /// What a value is called that no line of its own makes.
    fn result(&self, v: ValueId) -> ValueName {
        let returned = self.body.returned.iter().find(|r| r.value == v && r.how.is_empty());
        returned.map_or_else(|| self.body.values[v].named(self.gathered(v).then_some("s")), |r| r.name.clone())
    }

    /// The first lines of a round: they look up the entries of this layer.
    pub(super) fn look_up(&mut self, r: &Repeat) -> Result<(), LowerError> {
        let plan = self.plan;
        for k in r.uses.iter().copied() {
            let Err(Argument::Lookup(v)) = r.given(k) else { continue };
            let (table, x) = (&self.ir.bodies[TOP].values[v], ValueId::new(k));
            let one = &self.body.values[x];
            let reads = vec![(Source::Input(x), plan.operand(&table.name, &table.shape)), (Source::Count, plan.operand(&one.name, &numbers(&[])))];
            let line = self.add("lookup", reads, vec![Attr::Axis(plan.axes[r.axis].name.clone())], (one.named(None), plan.shape_type(&one.shape)))?;
            self.from.insert(x, line);
        }
        Ok(())
    }

    /// The last lines of a round, and what it yields. `returned` is what the function returns.
    pub(super) fn yields(&mut self, r: &Repeat, returned: &[Source]) -> Result<Vec<Source>, LowerError> {
        let plan = self.plan;
        let mut all = returned[..r.first.len()].to_vec();
        if r.counts() {
            let base = &self.body.values[ValueId::FIRST].name;
            let (count, next) = (plan.operand(base, &numbers(&[])), (named(base, Some("next")), plan.shape_type(&numbers(&[]))));
            all.push(self.add("offset", vec![(Source::Count, count)], by(1.0), next)?);
        }
        let elems = self.ir.joined(r);
        for (n, (k, _)) in r.joined.iter().enumerate() {
            let value = &self.body.values[self.body.returned[*k].value];
            let digit = Digit { level: plan.round(), part: None };
            let mut ones = plan.operand(&value.name, &numbers(&[r.axis]));
            ones.axes[0].split = vec![digit.clone()];
            let mut ty = plan.shape_type(&value.shape.clone().along(r.axis));
            ty.axes[0].split = vec![digit];
            if ty.placement == Placement::Full {
                // the short form is only for a value that nothing divides
                ty.placement = Placement::Marks(plan.digits.ids().map(|d| Mark { kind: MarkKind::Replicated, digit: plan.names(&[d]).remove(0) }).collect());
            }
            let one = elems.iter().position(|e| **e == value.shape.elem).expect("each has its ones");
            let reads = vec![(Source::Ones(one), ones), (returned[*k], plan.operand(&value.name, &value.shape))];
            // the ones first, so that their axis is in front
            all.push(self.add("mul", reads, vec![], (value.named(Some(&format!("all{}", n + 1))), ty))?);
        }
        Ok(all)
    }
}
