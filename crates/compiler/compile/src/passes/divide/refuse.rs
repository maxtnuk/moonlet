use super::compute::{Asked, Call};
use super::{Divider, Work};
use crate::error::{LinkError, Reported};
use crate::plan::Plan;
use crate::plan::shape::{Extent, Shape};
use crate::plan::table::AxisId;
use moonlet::shapes::Row;
use moonlet::verify::{InferredResult, Remark};
use moonlet::{counted, Attr, Name, Op, Placement, Size, Type};
use thiserror::Error;

/// Without the function and the step: [`Divider::refuse`] adds them.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub(super) struct Refusal {
    message: String,
    /// Empty if there is nothing to say.
    help: String,
    /// The shapes that the message compares.
    shapes: Vec<Row>,
    /// It would be possible if these were not divided, or in another way.
    axes: Vec<Extent>,
}

impl Refusal {
    pub(super) fn new(message: impl Into<String>) -> Refusal {
        Refusal { message: message.into(), help: String::new(), shapes: vec![], axes: vec![] }
    }

    pub(super) fn no_link(why: &LinkError, had: &Shape, axes: &[AxisId]) -> Refusal {
        Refusal::new(why.to_string()).divided(had.divided().filter(|x| axes.contains(&x.axis)).cloned().collect())
    }

    pub(super) fn help(self, help: impl Into<String>) -> Refusal {
        Refusal { help: help.into(), ..self }
    }

    pub(super) fn divided(self, axes: Vec<Extent>) -> Refusal {
        Refusal { axes, ..self }
    }
}

impl<'a> Divider<'a> {
    pub(super) fn refuse(&mut self, w: &Work<'a>, call: &Call<'a>, r: Refusal) -> Reported {
        // the place in the model shows the step
        let message = if r.shapes.is_empty() || w.site.pos.byte().is_none() { format!("`{}`: {}, in `{}`", w.function.name, r.message, call.step) } else { r.message };
        let reported = self.mistake(w.site, message, &r.help, &r.axes);
        self.problems.last_mut().expect("it was added now").problem.shapes = r.shapes;
        reported
    }
}

impl Asked {
    /// If gathering does not help either:
    /// 1. It is not possible on one device either, so the placement is not the reason.
    /// 2. A divided axis is taken apart, or several are put together. Another division of them needs no communication, so that is asked for.
    pub(super) fn broken(&self, plan: &Plan, call: &Call) -> Refusal {
        let name = call.name;
        let alone = undivided(&self.op, &self.types).broken;
        // the parts of an instruction are only used if it is divided, so there the placement always is the reason
        if call.part_of.is_none() && !alone.is_empty() {
            if let Some(r) = self.met_itself(name) {
                return r;
            }
            return Refusal::new(format!("`{name}` is not possible, however it is divided: {}", says(&alone)));
        }
        let r = Refusal::new(format!("the placement does not fit `{name}`: {}", says(&self.done.broken)));
        r.help(other_parts(self.op.attrs())).divided(self.taken_apart(plan))
    }

    /// `x[tok = ids]` with ids that have `tok`.
    fn met_itself(&self, name: &str) -> Option<Refusal> {
        let [_, ids] = &self.types[..] else { return None };
        let axis = self.op.attrs().iter().find_map(|a| if let Attr::Axis(a) = a { Some(a) } else { None })?;
        if name != "lookup" || ids.axes.iter().all(|a| a.name != *axis) {
            return None;
        }
        let names: Vec<&Name> = ids.axes.iter().map(|a| &a.name).collect();
        let shapes = vec![Row::new("ids", &names).wrong(|a| a == axis.as_str())];
        let r = Refusal::new(format!("the ids have the axis `{axis}`, which is also the axis that is looked up"));
        Some(Refusal { shapes, ..r.help(format!("give it another name first: `rename(ids, {axis} -> <new axis>)`")) })
    }

    pub(super) fn taken_apart(&self, plan: &Plan) -> Vec<Extent> {
        plan.regrouped(self.op.attrs(), &self.made)
    }
}

fn says(all: &[Remark]) -> String {
    all.iter().map(|r| r.detail.as_str()).collect::<Vec<_>>().join("; ")
}

fn other_parts(attrs: &[Attr]) -> String {
    match attrs {
        [Attr::Unflatten { to, .. }] => {
            let (first, n) = to.iter().find(|(_, n)| *n > 1).unwrap_or(&to[0]);
            format!("use a number of parts that divides the {} of `{first}`, or divide another axis", counted(*n, "cell"))
        }
        [Attr::Flatten { from, .. }] => format!("divide `{}` instead, or use a number of parts that needs no padding", from[0]),
        _ => String::new(),
    }
}

impl Plan {
    pub(super) fn without_padding(&self, axis: &Name) -> String {
        if self.axes.iter().any(|a| a.name == *axis && a.bounded) {
            return format!("divide another axis, or write a number in the `dim` line of `{axis}`: with an upper bound, a divided axis is always padded");
        }
        format!("divide `{axis}` into pieces of equal size, or divide another axis")
    }
}

fn undivided(op: &Op, types: &[Type]) -> InferredResult {
    let (mut op, mut types) = (op.clone(), types.to_vec());
    op.operands_mut().iter_mut().flat_map(|x| &mut x.axes).for_each(|a| a.split.clear());
    for t in &mut types {
        (t.placement, t.owner) = (Placement::Full(vec![]), vec![]);
        for a in &mut t.axes {
            a.split.clear();
            a.size = match a.size {
                Size::Padded { actual, .. } => Size::Exact(actual),
                Size::PaddedUpTo { max, .. } => Size::UpTo(max),
                other => other,
            };
        }
    }
    op.infer_result(&types.iter().collect::<Vec<_>>())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, extent, flat, plan, shape};
    use moonlet::ops::Instructions;
    use test_case::test_case;

    fn reason(model: &str, name: &str, attrs: Vec<Attr>, digits: &[usize], part_of: bool) -> (Refusal, Plan) {
        let model_text = format!("f(x : {{t:8, h:8}}, w : {{h}}):\n  y = {model}\n  return y\n");
        let p = plan(&context(1, 4, "  chip: h"), &model_text);
        let made = vec![shape(vec![extent(&p, "t", &[], None), extent(&p, "h", digits, None)])];
        let op = Op::of(Instructions::standard().find(name).unwrap(), vec![p.operand(&Name::new("x").unwrap(), &made[0])], attrs.clone()).unwrap();
        let types: Vec<Type> = made.iter().map(|s| p.shape_type(s)).collect();
        let asked = Asked::new(op.clone(), made, types.clone(), op.infer_result(&types.iter().collect::<Vec<_>>()));
        let parts = moonlet::ops::InParts { sum: "a", apply: "b", suffix: "c" };
        let f = flat(&model_text);
        let call = Call { step: &f.functions[0].steps[0], name, reads: vec![], had: vec![], attrs, part: None, part_of: part_of.then_some(("whole", parts)) };
        (asked.broken(&p, &call), p)
    }

    fn name(n: &str) -> Name {
        Name::new(n).unwrap()
    }

    /// Then the lines of the placement are not the reason, unless it is a part, which nobody asks for on one device.
    #[test]
    fn not_possible_on_one_device() {
        let bad = || vec![Attr::Axis(name("nowhere"))];
        let (r, _) = reason("softmax(x, over=h)", "softmax", bad(), &[0], false);
        assert!(r.message.starts_with("`softmax` is not possible, however it is divided: ") && r.help.is_empty() && r.axes.is_empty(), "{r:?}");
        let (r, _) = reason("softmax(x, over=h)", "softmax", bad(), &[0], true);
        assert!(r.message.starts_with("the placement does not fit `softmax`: "), "{r:?}");
        assert!(r.help.is_empty() && r.axes.is_empty(), "{r:?}");
    }

    #[test_case(&[("a", 1), ("b", 2), ("c", 4)], "divides the 2 cells of `b`,"; "the first axis that can be divided")]
    #[test_case(&[("a", 1), ("b", 1)], "divides the 1 cell of `a`,"; "none can")]
    fn axes_that_are_taken_apart(to: &[(&str, usize)], want: &str) {
        let to = to.iter().map(|(a, n)| (name(a), *n)).collect();
        assert!(other_parts(&[Attr::Unflatten { from: name("h"), to }]).contains(want));
    }

    #[test]
    fn axes_that_are_put_together() {
        assert!(other_parts(&[Attr::Flatten { from: vec![name("a"), name("b")], to: name("h") }]).starts_with("divide `a` instead"));
        assert_eq!(other_parts(&[]), "");
    }

    #[test]
    fn how_to_divide_without_padding() {
        let p = plan(&context(1, 3, "  chip: h"), "dim t: ..8\nf(x : {t, h:8}):\n  return x\n");
        assert_eq!(p.without_padding(&name("h")), "divide `h` into pieces of equal size, or divide another axis");
        // with an upper bound, equal pieces are not enough
        assert!(p.without_padding(&name("t")).contains("write a number in the `dim` line of `t`"));
    }
}
