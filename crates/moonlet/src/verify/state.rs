//! State rules (SPEC 3.2 – 3.4): the input states of one instruction → its output state.
//!
//! [`Op::infer_result`] covers every instruction. The verifier compares its result with the written output; a generator can use the same method to derive outputs.

use crate::dtype::Elem;
use crate::ops::Op;
use crate::rule::Rule;
use crate::text::near::near;
use crate::types::{Axis, Coord, Digit, Name, Operand, OperandAxis, Type, ValueName};
use std::fmt;

/// A [`Type`] without the replication mark `^`: a digit that is in no split, partial sum or owner is replicated, so the mark (N1) adds
/// nothing to compare.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct State {
    pub axes: Vec<Axis>,
    pub elem: Stored,
    /// The digits marked `+d`. Their order has no meaning.
    pub partial: Vec<Digit>,
    /// The order has no meaning.
    pub owner: Vec<Coord>,
}

/// See SPEC 3.7.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stored {
    As(Elem),
    /// The line says it. It must be one whose values can be added, because the value is computed.
    AnyAddable,
    /// The line says it, and it can be any, as for `convert`.
    Any,
}

/// What should be different, and how.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Remark {
    pub rule: Rule,
    pub detail: String,
    /// What to write instead, if that is certain.
    pub help: Option<String>,
    /// The value whose maker says otherwise.
    pub(super) about: Option<ValueName>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expected {
    /// Read from outside: the inputs do not determine the type (only LD1 and LD2 apply).
    Load,
    /// Exactly this state. For what each device computes alone, `owner` means at least these owners (fewer devices may compute it).
    Exact(State),
    /// These axes and this element type, and no partial sum. How the axes are split and padded is what the line says, because there is no
    /// input that could.
    Stated { axes: Vec<Name>, elem: Elem },
    /// pad: this state, except that the axis `may_split` can become split on this line (PD5).
    Pad { state: State, may_split: Vec<Name> },
    /// Axes are taken apart or put together (`unflatten`, `flatten`). The axes `read` of the input, and `made` of the result, must be split so
    /// that every device has one run of their cells (L11). The first of `made` has all digits here. Which of them belong to which axis
    /// depends on their counts, so the line says it, or [`State::regrouped`] finds it.
    Regrouped { state: State, read: Vec<Axis>, made: Vec<Name> },
    /// all_reduce of one stage within a level: `mid` if more stages follow, `last` if this is the last.
    Stage { mid: State, last: State },
    /// Outside the core form, so there is no state rule. Says what causes it.
    Outside(&'static str),
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct InferredResult {
    /// `None` if the inputs are so inconsistent that no output can be stated.
    pub expected: Option<Expected>,
    /// The states of the results after the first, exactly as for [`Expected::Exact`].
    pub more: Vec<State>,
    /// Input conditions that are broken.
    pub broken: Vec<Remark>,
    /// These touch an undecided rule (SPEC-PROVISIONAL 6).
    pub open: Vec<Remark>,
}

impl State {
    pub fn of(t: &Type) -> State {
        let partial = t.placement.partial().cloned().collect();
        State { axes: t.axes.clone(), elem: Stored::As(t.elem.clone()), partial, owner: t.owner.clone() }
    }

    pub fn axis(&self, name: &Name) -> Option<&Axis> {
        self.axes.iter().find(|a| a.name == *name)
    }

    /// The digits of `level` over which the value is a partial sum. `group=` names these, or the level if
    /// they are all of its digits (L12).
    ///
    /// ```
    /// use moonlet::{verify::State, Name, Type};
    ///
    /// let y: Type = "{tok:8} f32 +chip.a +node".parse()?;
    /// let digits = State::of(&y).partial_over(&Name::new("chip").unwrap());
    /// assert_eq!(digits.iter().map(|d| d.to_string()).collect::<Vec<_>>(), ["chip.a"]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn partial_over(&self, level: &Name) -> Vec<Digit> {
        self.partial.iter().filter(|d| d.level == *level).cloned().collect()
    }

    pub fn split(&self) -> impl Iterator<Item = &Digit> {
        self.axes.iter().flat_map(|a| &a.split)
    }

    /// Digits that appear in two of split, partial sum and owner (N1). `chip` contains `chip.a`, so these two are not different.
    pub(crate) fn doubled(&self) -> Option<&Digit> {
        let all: Vec<_> = self.split().chain(&self.partial).chain(self.owner.iter().map(|c| &c.digit)).collect();
        all.iter().enumerate().find(|(i, d)| all[..*i].iter().any(|e| e.overlaps(d))).map(|(_, d)| *d)
    }

    /// Whether both have the same axes and partial sums. Element types and owners are compared elsewhere.
    pub(crate) fn same_shape(&self, o: &State) -> bool {
        self.axes.len() == o.axes.len()
            && self.axes.iter().zip(&o.axes).all(|(a, b)| a.name == b.name && a.agrees(b))
            && same_set(&self.partial, &o.partial)
    }
}

impl Type {
    /// Whether both are the same type, except for the owner.
    pub(super) fn agrees(&self, o: &Type) -> bool {
        let fills = self.axes.iter().map(|x| x.size).eq(o.axes.iter().map(|x| x.size));
        self.elem == o.elem && self.memory == o.memory && fills && State::of(self).same_shape(&State::of(o))
    }
}

/// The type without `^`.
impl fmt::Display for State {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("{")?;
        crate::print::list(f, &self.axes, ", ")?;
        f.write_str("}")?;
        if let Stored::As(e) = &self.elem {
            write!(f, " {e}")?;
        }
        self.partial.iter().try_for_each(|d| write!(f, " +{d}"))?;
        self.owner.iter().try_for_each(|c| write!(f, " @{c}"))
    }
}

/// The level that all these digits are of. `None` if they are of several.
pub(crate) fn one_level(all: &[Digit]) -> Option<&Name> {
    let level = &all.first()?.level;
    all.iter().all(|d| d.level == *level).then_some(level)
}

/// The operand as `made` has it. An axis that is whole there can be cut on this line.
fn as_made(x: &Operand, made: &Type) -> Operand {
    let cut = |a: &Axis| x.axes.iter().find(|r| r.name == a.name).map_or(vec![], |r| r.split.clone());
    let axes = made.axes.iter().map(|a| OperandAxis { name: a.name.clone(), split: if a.split.is_empty() { cut(a) } else { a.split.clone() } });
    Operand { value: x.value.clone(), axes: axes.collect() }
}

pub(crate) fn same_set<T: PartialEq>(a: &[T], b: &[T]) -> bool {
    a.iter().all(|x| b.contains(x)) && b.iter().all(|x| a.contains(x))
}

pub(crate) fn join<T: fmt::Display>(v: impl IntoIterator<Item = T>) -> String {
    v.into_iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" · ")
}

impl Op {
    /// The output that it must have if it reads values of the types `made`, in the order of [`Op::inputs`], and the input conditions that it breaks.
    ///
    /// `made` are the types written on the lines that make the values. A further cut within the device, written in the `[…]` of an operand, is applied here.
    ///
    /// # Panics
    /// If the length of `made` differs from that of `self.inputs()`.
    pub fn infer_result(&self, made: &[&Type]) -> InferredResult {
        assert_eq!(made.len(), self.inputs().len(), "number of inputs of `{}`", self.mnemonic());
        let mut t = InferredResult::default();
        t.expected = self.def().expected_result(self, made, &mut t);
        t
    }
}

/// The public ones are for new instructions ([`crate::ops::Instruction::expected_result`]).
impl InferredResult {
    /// For instructions without rules of their own, `rule` is [`Rule::OP1`].
    pub fn bad(&mut self, rule: Rule, detail: String) {
        self.broken.push(Remark { rule, detail, help: None, about: None });
    }

    /// `help` says what to write instead. Leave it out ([`InferredResult::bad`]) if that is not certain.
    pub fn bad_with(&mut self, rule: Rule, detail: String, help: String) {
        self.broken.push(Remark { rule, detail, help: Some(help), about: None });
    }

    /// `name` stands at `key=` and must be one of `axes`.
    pub(crate) fn no_axis<'n>(&mut self, rule: Rule, detail: String, (key, name): (&str, &Name), axes: impl Iterator<Item = &'n Name>) {
        match near(name.as_str(), axes.map(|a| a.as_str())) {
            Some(meant) if !key.is_empty() => self.bad_with(rule, detail, format!("did you mean `{key}={meant}`?")),
            _ => self.bad(rule, detail),
        }
    }

    /// `x` is read although it is a part of a sum.
    pub(crate) fn unsummed(&mut self, x: &Operand, s: &State) {
        let detail = format!("`{}` is a partial sum and must be reduced before it is read: `{s}`", x.value);
        self.broken.push(Remark { rule: Rule::O3, detail, help: None, about: Some(x.value.clone()) });
    }

    /// `x` or `other` must be summed, and either makes the line right.
    pub(crate) fn one_unsummed(&mut self, other: &ValueName, x: &Operand, s: &State) {
        let detail = format!("`{other}` and `{}` are partial sums, and one of them must be reduced before it is read: `{s}`", x.value);
        self.broken.push(Remark { rule: Rule::O3, detail, help: None, about: Some(x.value.clone()) });
    }

    /// About how this line reads a value. `right` is how it reads what the other line makes.
    fn misread(&mut self, rule: Rule, detail: String, right: &Operand) {
        self.broken.push(Remark { rule, detail, help: Some(format!("write `{right}`")), about: Some(right.value.clone()) });
    }

    pub(crate) fn open(&mut self, rule: Rule, detail: String) {
        self.open.push(Remark { rule, detail, help: None, about: None });
    }

    /// The state of an operand after cutting. `None` if its axes differ from the line that made it (O1), since checking cannot go on.
    pub fn read(&mut self, x: &Operand, made: &Type) -> Option<State> {
        let mut s = State::of(made);
        if !x.axes.iter().map(|a| &a.name).eq(s.axes.iter().map(|a| &a.name)) {
            let (got, want) = (join(x.axes.iter().map(|a| &a.name)), join(s.axes.iter().map(|a| &a.name)));
            let detail = format!("`{}` is read with the axes `[{got}]`, but it is made with `[{want}]`", x.value);
            self.misread(Rule::O1, detail, &as_made(x, made));
            return None;
        }
        let mut cut = false;
        for (r, a) in x.axes.iter().zip(&mut s.axes) {
            if r.split != a.split {
                if a.split.is_empty() {
                    cut = true;
                } else {
                    let read = if r.split.is_empty() { "whole on each device".to_string() } else { format!("divided over `{}`", join(&r.split)) };
                    let detail = format!("`{}` is read with `{}` {read}, but it is made with `{}` divided over `{}`", x.value, a.name, a.name, join(&a.split));
                    self.misread(Rule::O2, detail, &as_made(x, made));
                }
                a.split = r.split.clone();
            }
        }
        if let (true, Some(d)) = (cut, s.doubled()) {
            self.bad(Rule::N1, format!("`{}` is read cut as `{s}`, where digit `{d}` appears twice", x.value));
        }
        Some(s)
    }

    /// Reports a partial sum (O3).
    pub fn whole(&mut self, x: &Operand, made: &Type) -> Option<State> {
        let mut s = self.read(x, made)?;
        if !s.partial.is_empty() {
            self.unsummed(x, &s);
            s.partial.clear();
        }
        Some(s)
    }

    /// One digit must not split different axes in the two inputs.
    pub(crate) fn no_clash(&mut self, a: &State, b: &State, rule: Rule) {
        for x in &a.axes {
            for y in b.axes.iter().filter(|y| y.name != x.name) {
                if let Some(d) = x.split.iter().find(|d| y.split.contains(d)) {
                    self.bad(rule, format!("digit `{d}` splits `{}` in one input and `{}` in the other", x.name, y.name));
                }
            }
        }
    }

    /// Axes present in both have the same size and split, and no digit splits different ones.
    pub(crate) fn match_axes(&mut self, a: &State, b: &State, rule: Rule) {
        self.same_axes(a, b, rule);
        self.no_clash(a, b, rule);
    }

    /// Axes present in both have the same size and split.
    pub(crate) fn same_axes(&mut self, a: &State, b: &State, rule: Rule) {
        for x in &a.axes {
            if let Some(y) = b.axis(&x.name).filter(|y| !x.agrees(y)) {
                self.bad(rule, format!("axis `{}` must have the same size and split in both inputs, found `{x}` and `{y}`", x.name));
            }
        }
    }

    /// The owner of a result: the devices that have both inputs.
    pub fn owners(&mut self, a: &State, b: &State) -> Vec<Coord> {
        let mut o = a.owner.clone();
        for c in &b.owner {
            match o.iter().find(|x| x.digit == c.digit) {
                Some(x) if x.index != c.index => self.bad(Rule::O4, format!("the inputs are owned by `@{x}` and `@{c}`, so no device can read both")),
                Some(_) => {}
                None => o.push(c.clone()),
            }
        }
        o
    }

    /// `None` if `s` is no partial sum over `level` (AR1).
    pub fn reduced(&mut self, mut s: State, level: &Name) -> Option<State> {
        if s.partial.iter().all(|d| d.level != *level) {
            let detail = format!("the input must have `+{level}`, the partial sum to reduce: `{s}`");
            match one_level(&s.partial) {
                Some(other) => self.bad_with(Rule::AR1, detail, format!("did you mean `group={other}`?")),
                None => self.bad(Rule::AR1, detail),
            }
            return None;
        }
        s.partial.retain(|d| d.level != *level);
        Some(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    fn state(ty: &str) -> State {
        State::of(&ty.parse().unwrap())
    }

    fn reasons(t: InferredResult) -> String {
        join(t.broken.into_iter().map(|r| format!("{} {}", r.rule, r.detail)))
    }

    #[test_case(&[] => ""; "none")]
    #[test_case(&[1] => "1"; "one")]
    #[test_case(&[1, 2] => "1 · 2"; "two")]
    fn joined(numbers: &[usize]) -> String {
        join(numbers)
    }

    #[test_case("{a:4/chip, b:4} f64", "{a:4/chip, c:4} f64" => ""; "the same axis")]
    #[test_case("{a:4/chip, b:4} f64", "{b:4, c:4/node} f64" => ""; "another digit")]
    #[test_case("{a:4/chip, b:4} f64", "{b:4, c:4/chip} f64" => "OP1 digit `chip` splits `a` in one input and `c` in the other"; "another axis")]
    fn a_digit_in_two_inputs_splits(a: &str, b: &str) -> String {
        let mut t = InferredResult::default();
        t.no_clash(&state(a), &state(b), Rule::OP1);
        reasons(t)
    }

    #[test_case("{} f64 @node:0", "{} f64 @chip:1" => ("@node:0 · @chip:1".to_string(), String::new()); "of both")]
    #[test_case("{} f64 @node:0", "{} f64 @node:0" => ("@node:0".to_string(), String::new()); "the same")]
    #[test_case("{} f64 @node:0", "{} f64 @node:1" => ("@node:0".to_string(), "O4 the inputs are owned by `@node:0` and `@node:1`, so no device can read both".to_string()); "none, if they differ")]
    fn owners(a: &str, b: &str) -> (String, String) {
        let mut t = InferredResult::default();
        let all = t.owners(&state(a), &state(b));
        (join(all.iter().map(|c| format!("@{c}"))), reasons(t))
    }
}
