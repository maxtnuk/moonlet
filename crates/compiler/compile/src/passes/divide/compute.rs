//! What an instruction makes of divided operands. Only its rules are asked.

use super::padding::{pad, Meaning};
use super::{Divider, Res, Work};
use crate::passes::blame::regrouped;
use crate::passes::divided::{Extent, Place, Shape, Step, Value};
use crate::table::ValueId;
use moonlet::ops::InParts;
use moonlet::verify::{transfer, Expected, Remark, Transfer};
use moonlet::{Attr, Name, Op, Placement, Size, Type};
use moonlet_logical::flat;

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

impl<'a> Divider<'a> {
    /// Gives the first result. `sum`: it is not the result of the step, but a sum that this is computed from, with such a suffix.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compute(&mut self, w: &mut Work<'a>, s: &'a flat::Step, name: &str, mut reads: Vec<ValueId>, attrs: Vec<Attr>, meaning: Meaning, sum: Option<(&str, &InParts)>) -> Res<ValueId> {
        let at = |what: String| format!("{}: {what}, in '{s}'", w.function.name);
        let Some(def) = self.cx.instructions.find(name) else {
            return self.fail(w.site, at(format!("there is no instruction {name}")), "add its definition to the instructions of the compiler");
        };
        let made: Vec<Shape> = pad(reads.iter().map(|v| w.body.values[*v].shape.clone()).collect());
        let operands = reads.iter().zip(cut(made.clone())).map(|(v, s)| {
            let value = &w.body.values[*v];
            // the linker gives the names; this one is for those who read the program at this point
            let sum = value.suffix.clone().filter(|_| !w.copies.iter().any(|(_, copy)| copy == v));
            let mut x = self.plan.operand(&value.name, &s);
            x.value.suffix.extend(sum);
            x
        }).collect();
        let parts = def.in_parts();
        let op = match Op::of(def, operands, attrs.clone()) {
            Ok(op) => op,
            Err(e) => return self.fail(w.site, at(e.to_string()), ""),
        };
        let types: Vec<Type> = made.iter().map(|s| self.plan.shape_type(s)).collect();
        let mut done = transfer(&op, &types.iter().collect::<Vec<_>>());
        if !done.broken.is_empty() {
            let divided = |a: &Name| types.iter().any(|t| t.axes.iter().any(|x| x.name == *a && !x.split.is_empty()));
            if let (Some(parts), [Attr::Axis(a), more @ ..], None) = (parts, &attrs[..], sum) && divided(a) {
                return self.in_parts(w, s, name, parts, reads, a.clone(), more);
            }
            let says = |all: &[Remark]| all.iter().map(|r| r.detail.as_str()).collect::<Vec<_>>().join("; ");
            let undivided = undivided(&op, &types).broken;
            if sum.is_none() && !undivided.is_empty() {
                return self.fail(w.site, at(format!("{name} is not possible, however it is divided: {}", says(&undivided))), "");
            }
            let needs = says(&done.broken);
            let attrs: Vec<&Name> = op.named_attrs().filter_map(|(k, _)| op.axes(k).ok()).flatten().collect();
            let any: Vec<Extent> = made.iter().flat_map(|s| &s.axes).filter(|x| !x.digits.is_empty()).cloned().collect();
            let whole: Vec<Extent> = any.iter().filter(|x| attrs.contains(&&self.plan.axes[x.axis].name)).cloned().collect();
            let moved = regrouped(self.plan, op.attrs(), &made);
            if !moved.is_empty() {
                let help = match op.attrs() {
                    [Attr::Unflatten { to, .. }] => {
                        let (first, n) = to.iter().find(|(_, n)| *n > 1).unwrap_or(&to[0]);
                        format!("use a number of parts that divides the {n} cells of {first}, or divide another axis")
                    }
                    [Attr::Flatten { from, .. }] => format!("divide {} instead, or use a number of parts that needs no padding", from[0]),
                    _ => String::new(),
                };
                return self.fail_divided(w.site, at(format!("the placement does not fit {name}: {needs}")), &help, &moved);
            }
            let help = if !whole.is_empty() { "divide another axis. The compiler does not gather in the middle of a program, because the placement does not ask for it" } else { "" };
            // without such an axis, the operands do not fit each other
            let axes = if whole.is_empty() { any } else { whole };
            return self.fail_divided(w.site, at(format!("the placement does not fit {name}: {needs}")), help, &axes);
        }
        let results = match done.expected.take() {
            Some(Expected::Exact(first)) => [first].into_iter().chain(done.more),
            Some(Expected::Regrouped { state, read, made: new }) => match state.regrouped(&read, &new, &|d| self.plan.count(d)) {
                Ok(first) => [first].into_iter().chain(done.more),
                Err(e) => {
                    let axes = regrouped(self.plan, &attrs, &made);
                    return self.fail_divided(w.site, at(format!("the placement does not fit {name}: {e}")), &e.help(), &axes);
                }
            },
            Some(Expected::Outside(what)) => return self.fail(w.site, at(format!("not supported yet: {what}, for which the IR has no rule")), ""),
            _ => return self.fail(w.site, at(format!("not supported yet: {name} does not say what its result is")), ""),
        };
        let said = |k: usize| &s.outputs.get(k).unwrap_or(&s.outputs[0]).elem;
        let results: Vec<_> = results.enumerate().map(|(k, x)| self.plan.shape_of(&x, said(k))).collect();
        if sum.is_none() && results.len() != s.outputs.len() {
            return self.fail(w.site, at(format!("{name} has {} results", results.len())), "");
        }
        if let Some((a, k)) = self.not_zero(&op, &made, meaning) {
            let axes: Vec<Extent> = made[k].axis(a).cloned().into_iter().collect();
            let (a, from) = (self.plan.axes[a].name.clone(), w.body.values[reads[k]].name.clone());
            let message = format!("{name} would add up the cells that padding adds to {a}, and nothing says that they are still 0 in {from}");
            return self.fail_divided(w.site, at(message), &self.without_padding(&a), &axes);
        }
        for (v, to) in reads.iter().zip(&made) {
            if let Some((x, least)) = self.too_long(&w.body.values[*v].shape, to) {
                let (a, padded) = (&self.plan.axes[x.axis].name, x.padded.map_or(0, |p| p.to));
                let message = format!("{name} needs {a} of {} with {padded} cells, as flatten made it of padded axes, but the IR pads only to {least}", w.body.values[*v].name);
                return self.fail_divided(w.site, at(message), &self.without_padding(a), &[x]);
            }
        }
        for (v, to) in reads.iter_mut().zip(&made) {
            *v = self.padded(w, *v, to);
        }
        if let Some((whole, parts)) = sum {
            let (Some(Some(mut shape)), Some(base)) = (results.into_iter().next(), w.name(&s.outputs[0].name)) else {
                return self.fail(w.site, at(format!("{name} does not give a sum that can be used")), "");
            };
            let partial = std::mem::take(&mut shape.partial);
            if let Err(why) = self.links.reduction(self.plan, &partial) {
                return self.fail(w.site, at(why.to_string()), "");
            }
            shape.axes.iter_mut().flat_map(|x| &mut x.padded).for_each(|p| p.zero = false);
            let made = w.body.values.add(Value { name: base, suffix: Name::new(parts.suffix), shape, place: Place::default() });
            w.body.steps.push(Step::Compute { op, reads, makes: vec![(made, partial)], part_of: Name::new(whole) });
            return Ok(made);
        }
        let mut makes = vec![];
        for (o, shape) in s.outputs.iter().zip(results) {
            let names = |s: &Shape| s.axes.iter().map(|x| self.plan.axes[x.axis].name.to_string()).collect::<Vec<_>>();
            let shape = shape.filter(|s| names(s).iter().eq(o.axes.iter().map(|(a, _)| a)) && s.elem == o.elem);
            let Some(mut shape) = shape else {
                return self.fail(w.site, at(format!("{name} gives another shape than {o}")), "");
            };
            for x in &mut shape.axes {
                let zero = self.zero(&op, &made, meaning, x.axis);
                x.padded.iter_mut().for_each(|p| p.zero = zero);
            }
            // a partial sum is added up where it is made
            let partial = std::mem::take(&mut shape.partial);
            if let Err(why) = self.links.reduction(self.plan, &partial) {
                return self.fail(w.site, at(why.to_string()), "");
            }
            makes.push((self.add(w, &o.name, shape)?, partial));
        }
        let first = makes[0].0;
        w.body.steps.push(Step::Compute { op, reads, makes, part_of: None });
        Ok(first)
    }

    /// An instruction that needs all of `axis`, of which each device has a piece. The instruction says itself how that is done.
    /// `more` are its attributes after the axis.
    #[allow(clippy::too_many_arguments)]
    fn in_parts(&mut self, w: &mut Work<'a>, s: &'a flat::Step, name: &str, parts: InParts, reads: Vec<ValueId>, axis: Name, more: &[Attr]) -> Res<ValueId> {
        let info = self.plan.axes.iter().find(|a| a.name == axis).expect("an axis that is divided is in the plan");
        if info.bounded {
            let message = format!("not supported yet: {}: {name} in parts over {axis}, whose size is known only when the program starts, in '{s}'", w.function.name);
            let divided: Vec<Extent> = reads.iter().flat_map(|v| &w.body.values[*v].shape.axes).filter(|x| self.plan.axes[x.axis].name == axis).cloned().collect();
            return self.fail_divided(w.site, message, &format!("divide another axis, or write a number in the dim line of {axis}"), &divided);
        }
        let size = info.size.expect("only axes of known size are divided") as u64;
        let padded: Vec<Extent> = reads.iter().flat_map(|v| &w.body.values[*v].shape.axes).filter(|x| x.padded.is_some() && self.plan.axes[x.axis].name == axis).cloned().collect();
        if !padded.is_empty() && !parts.zeros {
            let message = format!("{}: {name} cannot be done in parts with the padding that {axis} gets, in '{s}'", w.function.name);
            return self.fail_divided(w.site, message, &self.without_padding(&axis), &padded);
        }
        let sum = self.compute(w, s, parts.sum, reads.clone(), vec![Attr::Axis(axis.clone())], Meaning::Any, Some((name, &parts)))?;
        let meaning = if parts.zeros { Meaning::Moved } else { Meaning::Any };
        let all = reads.into_iter().chain([sum]).collect();
        self.compute(w, s, parts.apply, all, [&[Attr::Axis(axis), Attr::Number(size)], more].concat(), meaning, None)
    }
}

/// If one operand has a piece of an axis and another one all of it, only the same piece of the other one is read.
fn cut(mut all: Vec<Shape>) -> Vec<Shape> {
    let divided: Vec<Extent> = all.iter().flat_map(|s| &s.axes).filter(|x| !x.digits.is_empty()).cloned().collect();
    for x in all.iter_mut().flat_map(|s| &mut s.axes).filter(|x| x.digits.is_empty()) {
        if let Some(how) = divided.iter().find(|y| y.axis == x.axis) {
            x.digits = how.digits.clone();
        }
    }
    all
}
