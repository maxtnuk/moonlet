//! State rules (SPEC 3.2 – 3.4): the input states of one instruction → its output state.
//!
//! [`transfer`] covers every instruction. The verifier compares its result with the written output; a generator can use the same function to derive outputs.

use crate::dtype::Elem;
use crate::ops::Op;
use crate::rule::Rule;
use crate::types::{Axis, Coord, Digit, MarkKind, Name, Operand, Placement, Size, Type};
use std::fmt;

/// The distribution state of a value: a [`Type`] without the replication mark `^`. When `^d` must be written is undecided (SPEC 6.1),
/// but the meaning does not depend on it: a digit that is in no split, partial sum or owner is replicated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct State {
    pub axes: Vec<Axis>,
    pub elem: Stored,
    /// The digits marked `+d`. Their order has no meaning.
    pub partial: Vec<Digit>,
    /// The order has no meaning.
    pub owner: Vec<Coord>,
}

/// What is known about the element type of a value (SPEC 3.8).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stored {
    /// It is this one.
    As(Elem),
    /// The line says it. It must be one whose values can be added, because the value is computed.
    Adds,
    /// The line says it, and it can be any, as for `convert`.
    Any,
}

/// A statement about one rule: what should be different, and how.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Remark {
    pub rule: Rule,
    pub detail: String,
}

/// The output an instruction must have.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expected {
    /// Read from outside: the inputs do not determine the type (only LD1 and LD2 apply).
    Load,
    /// Exactly this state. For what each device computes alone, `owner` means at least these owners (fewer devices may compute it).
    Exact(State),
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

/// The result of [`transfer`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Transfer {
    /// `None` if the inputs are so inconsistent that no output can be stated.
    pub expected: Option<Expected>,
    /// The states of the results after the first, exactly as for [`Expected::Exact`].
    pub more: Vec<State>,
    /// Input conditions that are broken.
    pub broken: Vec<Remark>,
    /// Points that touch an undecided rule (SPEC 6).
    pub open: Vec<Remark>,
}

impl State {
    /// The state that a written type describes.
    pub fn of(t: &Type) -> State {
        let partial = match &t.placement {
            Placement::Full => vec![],
            Placement::Marks(m) => m.iter().filter(|m| m.kind == MarkKind::Partial).map(|m| m.digit.clone()).collect(),
        };
        State { axes: t.axes.clone(), elem: Stored::As(t.elem.clone()), partial, owner: t.owner.clone() }
    }

    /// The axis with this name.
    pub fn axis(&self, name: &Name) -> Option<&Axis> {
        self.axes.iter().find(|a| a.name == *name)
    }

    /// The digits of `level` over which the value is a partial sum. An instruction with `group=<level>` reduces only these: if a value
    /// has only `+chip⟨4⟩` left, `group=chip` works in groups of 4.
    ///
    /// ```
    /// use moonlet::{verify::State, Name, Type};
    ///
    /// let y: Type = "{tok:8} f32 +chip⟨4⟩ +node".parse()?;
    /// let digits = State::of(&y).partial_over(&Name::new("chip").unwrap());
    /// assert_eq!(digits.iter().map(|d| d.to_string()).collect::<Vec<_>>(), ["chip⟨4⟩"]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn partial_over(&self, level: &Name) -> Vec<Digit> {
        self.partial.iter().filter(|d| d.level == *level).cloned().collect()
    }

    /// All digits that split an axis.
    pub fn split(&self) -> impl Iterator<Item = &Digit> {
        self.axes.iter().flat_map(|a| &a.split)
    }

    /// Digits that appear in two of split, partial sum and owner (N1). `chip` contains `chip⟨4⟩`, so these two are not different.
    pub(crate) fn doubled(&self) -> Option<&Digit> {
        let all: Vec<_> = self.split().chain(&self.partial).chain(self.owner.iter().map(|c| &c.digit)).collect();
        all.iter().enumerate().find(|(i, d)| all[..*i].iter().any(|e| overlap(e, d))).map(|(_, d)| *d)
    }

    /// Whether axis names, order, sizes, splits and partial sums are equal. Element types and owners are compared elsewhere.
    pub(crate) fn same_shape(&self, o: &State) -> bool {
        self.axes.len() == o.axes.len()
            && self.axes.iter().zip(&o.axes).all(|(a, b)| a.name == b.name && same_axis(a, b))
            && same_set(&self.partial, &o.partial)
    }
}

/// The type written without `^`.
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

/// Whether the digits are the same, or one is the whole level of the other.
pub(crate) fn overlap(a: &Digit, b: &Digit) -> bool {
    a.level == b.level && (a.part == b.part || a.part.is_none() || b.part.is_none())
}

pub(crate) fn same_set<T: PartialEq>(a: &[T], b: &[T]) -> bool {
    a.iter().all(|x| b.contains(x)) && b.iter().all(|x| a.contains(x))
}

/// Whether size and split are equal. An axis without a size cannot be shown to differ, so it counts as equal.
fn same_axis(a: &Axis, b: &Axis) -> bool {
    let size = match (a.size, b.size) {
        (Size::Unknown, _) | (_, Size::Unknown) => true,
        (Size::Padded { actual: n, to: m, .. }, Size::Padded { actual: p, to: q, .. }) => (n, m) == (p, q),
        (Size::PaddedUpTo { max: n, parts: k, .. }, Size::PaddedUpTo { max: p, parts: q, .. }) => (n, k) == (p, q),
        (a, b) => a == b,
    };
    size && a.split == b.split
}

pub(crate) fn join<T: fmt::Display>(v: impl IntoIterator<Item = T>) -> String {
    v.into_iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" · ")
}

/// The output `op` must have when it reads values of the types `made`, in the order of [`Op::inputs`], and the input conditions it breaks.
///
/// `made` are the types written on the lines that make the values. A further cut within the device, written in the `[…]` of an operand, is applied here.
///
/// # Panics
/// If the length of `made` differs from that of `op.inputs()`.
pub fn transfer(op: &Op, made: &[&Type]) -> Transfer {
    assert_eq!(made.len(), op.inputs().len(), "number of inputs of {}", op.mnemonic());
    let mut t = Transfer::default();
    t.expected = op.def().transfer(op, made, &mut t);
    t
}

/// The checks on input conditions. Broken ones are collected in `broken`. The public ones are for new instructions ([`crate::ops::Instruction::transfer`]).
impl Transfer {
    /// Reports a condition that is broken. For instructions without rules of their own it is [`Rule::OP1`].
    pub fn bad(&mut self, rule: Rule, detail: String) {
        self.broken.push(Remark { rule, detail });
    }

    pub(crate) fn open(&mut self, rule: Rule, detail: String) {
        self.open.push(Remark { rule, detail });
    }

    /// The state of an operand after cutting. `None` if its axes differ from the line that made it (O1), since checking cannot go on.
    pub fn read(&mut self, x: &Operand, made: &Type) -> Option<State> {
        let mut s = State::of(made);
        if !x.axes.iter().map(|a| &a.name).eq(s.axes.iter().map(|a| &a.name)) {
            let (got, want) = (join(x.axes.iter().map(|a| &a.name)), join(s.axes.iter().map(|a| &a.name)));
            self.bad(Rule::O1, format!("the axes of {} must be [{want}] as on the line that makes it, found [{got}]", x.value));
            return None;
        }
        let mut cut = false;
        for (r, a) in x.axes.iter().zip(&mut s.axes) {
            if r.split != a.split {
                if a.split.is_empty() {
                    cut = true;
                } else {
                    self.bad(Rule::O2, format!("{}: axis {} must be read as /({}), as on the line that makes it, found /({})", x.value, a.name, join(&a.split), join(&r.split)));
                }
                a.split = r.split.clone();
            }
        }
        if let (true, Some(d)) = (cut, s.doubled()) {
            self.bad(Rule::N1, format!("{} is read cut as {s}, where digit {d} appears twice", x.value));
        }
        Some(s)
    }

    /// An input that is not a partial sum (O3).
    pub fn whole(&mut self, x: &Operand, made: &Type) -> Option<State> {
        let mut s = self.read(x, made)?;
        if !s.partial.is_empty() {
            self.bad(Rule::O3, format!("{} is a partial sum and must be reduced before it is read: {s}", x.value));
            s.partial.clear();
        }
        Some(s)
    }

    /// One digit does not split different axes in the two inputs.
    pub(crate) fn no_clash(&mut self, a: &State, b: &State, rule: Rule) {
        for x in &a.axes {
            for y in b.axes.iter().filter(|y| y.name != x.name) {
                if let Some(d) = x.split.iter().find(|d| y.split.contains(d)) {
                    self.bad(rule, format!("digit {d} splits {} in one input and {} in the other", x.name, y.name));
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
            if let Some(y) = b.axis(&x.name).filter(|y| !same_axis(x, y)) {
                self.bad(rule, format!("axis {} must have the same size and split in both inputs, found {x} and {y}", x.name));
            }
        }
    }

    /// Input conditions of a product, and the partial sums that remain in it. `None` if multiplying the partial sum is arithmetically wrong.
    pub(crate) fn products(&mut self, a: &State, b: &State, rule: Rule) -> Option<Vec<Digit>> {
        self.match_axes(a, b, rule);
        if a.partial.is_empty() && b.partial.is_empty() {
            return Some(vec![]);
        }
        let lone = |p: &State, q: &State| p.partial.iter().all(|d| !q.partial.contains(d) && q.split().all(|e| e != d));
        if !lone(a, b) || !lone(b, a) {
            self.bad(Rule::O3, format!("a partial sum must be reduced before it is read: {a}, {b}"));
            return None;
        }
        self.open(Rule::O3, format!("multiplies a partial sum by a replicated value (SPEC 6.4): {a}, {b}"));
        Some(a.partial.iter().chain(&b.partial).cloned().collect())
    }

    /// Input conditions of a sum, and the partial sums that remain in it. `None` if it is arithmetically wrong.
    pub(crate) fn sums(&mut self, a: &State, b: &State, rule: Rule) -> Option<Vec<Digit>> {
        self.match_axes(a, b, rule);
        if !same_set(&a.partial, &b.partial) {
            self.bad(Rule::O3, format!("a partial sum must be reduced before it is read: {a}, {b}"));
            return None;
        }
        if !a.partial.is_empty() {
            self.open(Rule::O3, format!("adds two equal kinds of partial sum (SPEC 6.4): {a}, {b}"));
        }
        Some(a.partial.clone())
    }

    /// The owner that holds both inputs.
    pub fn owners(&mut self, a: &State, b: &State) -> Vec<Coord> {
        let mut o = a.owner.clone();
        for c in &b.owner {
            match o.iter().find(|x| x.digit == c.digit) {
                Some(x) if x.index != c.index => self.bad(Rule::O4, format!("the inputs are owned by @{x} and @{c}, so no device can read both")),
                Some(_) => {}
                None => o.push(c.clone()),
            }
        }
        o
    }

    /// The state with every partial sum of `level` resolved. `None` if there is none (AR1).
    pub fn reduced(&mut self, mut s: State, level: &Name) -> Option<State> {
        if s.partial.iter().all(|d| d.level != *level) {
            self.bad(Rule::AR1, format!("the input must have +{level}, the partial sum to reduce: {s}"));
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

    fn reasons(t: Transfer) -> String {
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
    #[test_case("{a:4/chip, b:4} f64", "{b:4, c:4/chip} f64" => "OP1 digit chip splits a in one input and c in the other"; "another axis")]
    fn a_digit_in_two_inputs_splits(a: &str, b: &str) -> String {
        let mut t = Transfer::default();
        t.no_clash(&state(a), &state(b), Rule::OP1);
        reasons(t)
    }

    #[test_case("{} f64 @node:0", "{} f64 @chip:1" => ("@node:0 · @chip:1".to_string(), String::new()); "of both")]
    #[test_case("{} f64 @node:0", "{} f64 @node:0" => ("@node:0".to_string(), String::new()); "the same")]
    #[test_case("{} f64 @node:0", "{} f64 @node:1" => ("@node:0".to_string(), "O4 the inputs are owned by @node:0 and @node:1, so no device can read both".to_string()); "none, if they differ")]
    fn owners(a: &str, b: &str) -> (String, String) {
        let mut t = Transfer::default();
        let all = t.owners(&state(a), &state(b));
        (join(all.iter().map(|c| format!("@{c}"))), reasons(t))
    }
}
