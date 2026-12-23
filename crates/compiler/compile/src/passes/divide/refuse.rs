//! Why a computation cannot be done with what the devices have: which reason is told, and what would help.

use super::compute::{Asked, Call};
use super::{Divider, Reported, Work};
use crate::passes::blame::regrouped;
use crate::passes::divided::Extent;
use crate::placement::plan::Plan;
use moonlet::verify::{transfer, Remark, Transfer};
use moonlet::{Attr, Name, Op, Placement, Size, Type};
use thiserror::Error;

/// A reason, without the function and the step: [`Divider::refuse`] adds them.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub(super) struct Refusal {
    message: String,
    /// Empty if there is nothing to say.
    help: String,
    /// It would be possible if these were not divided, or in another way.
    axes: Vec<Extent>,
}

impl Refusal {
    pub(super) fn new(message: impl Into<String>) -> Refusal {
        Refusal { message: message.into(), help: String::new(), axes: vec![] }
    }

    pub(super) fn help(self, help: impl Into<String>) -> Refusal {
        Refusal { help: help.into(), ..self }
    }

    pub(super) fn divided(self, axes: Vec<Extent>) -> Refusal {
        Refusal { axes, ..self }
    }
}

impl<'a> Divider<'a> {
    /// Notes why the step of a call is not possible.
    pub(super) fn refuse(&mut self, w: &Work<'a>, call: &Call<'a>, r: Refusal) -> Reported {
        let message = format!("{}: {}, in '{}'", w.function.name, r.message, call.step);
        self.mistake(w.site, message, &r.help, &r.axes)
    }
}

/// Which reason to tell if rules of the instruction are broken: the first of these that is true.
/// 1. It is not possible on one device either, so the placement is not the reason.
/// 2. A divided axis is taken apart, or several are put together.
/// 3. The instruction needs an axis whole that is divided.
/// 4. The operands do not fit each other.
pub(super) fn broken(plan: &Plan, call: &Call, asked: &Asked) -> Refusal {
    let name = call.name;
    let alone = undivided(&asked.op, &asked.types).broken;
    // the parts of an instruction are only used if it is divided, so there the placement always is the reason
    if call.part_of.is_none() && !alone.is_empty() {
        return Refusal::new(format!("{name} is not possible, however it is divided: {}", says(&alone)));
    }
    let r = Refusal::new(format!("the placement does not fit {name}: {}", says(&asked.done.broken)));
    let moved = regrouped(plan, asked.op.attrs(), &asked.made);
    if !moved.is_empty() {
        return r.help(other_parts(asked.op.attrs())).divided(moved);
    }
    let any: Vec<Extent> = asked.made.iter().flat_map(|s| s.divided()).cloned().collect();
    let named: Vec<&Name> = asked.op.named_attrs().filter_map(|(k, _)| asked.op.axes(k).ok()).flatten().collect();
    let whole: Vec<Extent> = any.iter().filter(|x| named.contains(&&plan.axes[x.axis].name)).cloned().collect();
    if whole.is_empty() {
        return r.divided(any);
    }
    r.help("divide another axis. The compiler does not gather in the middle of a program, because the placement does not ask for it").divided(whole)
}

fn says(all: &[Remark]) -> String {
    all.iter().map(|r| r.detail.as_str()).collect::<Vec<_>>().join("; ")
}

/// How to divide an axis that is taken apart or put together.
fn other_parts(attrs: &[Attr]) -> String {
    match attrs {
        [Attr::Unflatten { to, .. }] => {
            let (first, n) = to.iter().find(|(_, n)| *n > 1).unwrap_or(&to[0]);
            format!("use a number of parts that divides the {n} cells of {first}, or divide another axis")
        }
        [Attr::Flatten { from, .. }] => format!("divide {} instead, or use a number of parts that needs no padding", from[0]),
        _ => String::new(),
    }
}

/// How to divide without padding this axis.
pub(super) fn without_padding(plan: &Plan, axis: &Name) -> String {
    if plan.axes.iter().any(|a| a.name == *axis && a.bounded) {
        return format!("divide another axis, or write a number in the dim line of {axis}: with an upper bound, a divided axis is always padded");
    }
    format!("divide {axis} into pieces of equal size, or divide another axis")
}

/// What the rules say if one device has all of every operand.
fn undivided(op: &Op, types: &[Type]) -> Transfer {
    let (mut op, mut types) = (op.clone(), types.to_vec());
    op.operands_mut().iter_mut().flat_map(|x| &mut x.axes).for_each(|a| a.split.clear());
    for t in &mut types {
        (t.placement, t.owner) = (Placement::Full, vec![]);
        for a in &mut t.axes {
            a.split.clear();
            a.size = match a.size {
                Size::Padded { actual, .. } => Size::Exact(actual),
                Size::PaddedUpTo { max, .. } => Size::UpTo(max),
                other => other,
            };
        }
    }
    transfer(&op, &types.iter().collect::<Vec<_>>())
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::padding::Meaning;
    use crate::testing::{context, extent, flat, plan, shape};
    use moonlet::ops::Instructions;
    use test_case::test_case;

    /// What is said if `f` of the model is not possible with `h` over 4 chips.
    fn reason(model: &str, name: &str, attrs: Vec<Attr>, digits: &[usize], part_of: bool) -> (Refusal, Plan) {
        let model_text = format!("f(x : {{t:8, h:8}}, w : {{h}}):\n  y = {model}\n  return y\n");
        let p = plan(&context(1, 4, "  chip: h"), &model_text);
        let made = vec![shape(vec![extent(&p, "t", &[], None), extent(&p, "h", digits, None)])];
        let op = Op::of(Instructions::standard().find(name).unwrap(), vec![p.operand(&Name::new("x").unwrap(), &made[0])], attrs.clone()).unwrap();
        let types: Vec<Type> = made.iter().map(|s| p.shape_type(s)).collect();
        let asked = Asked::new(op.clone(), made, types.clone(), transfer(&op, &types.iter().collect::<Vec<_>>()));
        let parts = moonlet::ops::InParts { sum: "a", apply: "b", suffix: "c", zeros: false };
        let f = flat(&model_text);
        let call = Call { step: &f.functions[0].steps[0], name, reads: vec![], attrs, meaning: Meaning::Any, part_of: part_of.then_some(("whole", parts)) };
        (broken(&p, &call, &asked), p)
    }

    fn name(n: &str) -> Name {
        Name::new(n).unwrap()
    }

    #[test]
    fn an_axis_that_has_to_be_whole() {
        let (r, p) = reason("softmax(x, over=h)", "softmax", vec![Attr::Axis(name("h"))], &[0], false);
        assert!(r.message.starts_with("the placement does not fit softmax: ") && r.help.starts_with("divide another axis. "), "{r:?}");
        assert_eq!(r.axes, [extent(&p, "h", &[0], None)]);
    }

    /// Then the lines of the placement are not the reason, unless it is a part, which nobody asks for on one device.
    #[test]
    fn not_possible_on_one_device() {
        let bad = || vec![Attr::Axis(name("nowhere"))];
        let (r, _) = reason("softmax(x, over=h)", "softmax", bad(), &[0], false);
        assert!(r.message.starts_with("softmax is not possible, however it is divided: ") && r.help.is_empty() && r.axes.is_empty(), "{r:?}");
        let (r, p) = reason("softmax(x, over=h)", "softmax", bad(), &[0], true);
        assert!(r.message.starts_with("the placement does not fit softmax: "), "{r:?}");
        // no divided axis is the one that has to be whole, so all of them are named
        assert_eq!((r.help.as_str(), &r.axes[..]), ("", &[extent(&p, "h", &[0], None)][..]));
    }

    #[test_case(&[("a", 1), ("b", 2), ("c", 4)], "divides the 2 cells of b,"; "the first axis that can be divided")]
    #[test_case(&[("a", 1), ("b", 1)], "divides the 1 cells of a,"; "none can")]
    fn axes_that_are_taken_apart(to: &[(&str, usize)], want: &str) {
        let to = to.iter().map(|(a, n)| (name(a), *n)).collect();
        assert!(other_parts(&[Attr::Unflatten { from: name("h"), to }]).contains(want));
    }

    #[test]
    fn axes_that_are_put_together() {
        assert!(other_parts(&[Attr::Flatten { from: vec![name("a"), name("b")], to: name("h") }]).starts_with("divide a instead"));
        assert_eq!(other_parts(&[]), "");
    }

    #[test]
    fn how_to_divide_without_padding() {
        let p = plan(&context(1, 3, "  chip: h"), "dim t: ..8\nf(x : {t, h:8}):\n  return x\n");
        assert_eq!(without_padding(&p, &name("h")), "divide h into pieces of equal size, or divide another axis");
        // with an upper bound, equal pieces are not enough
        assert!(without_padding(&p, &name("t")).contains("write a number in the dim line of t"));
    }
}
