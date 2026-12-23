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
