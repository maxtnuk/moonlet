//! What an instruction makes of divided operands. Only its rules are asked.

use super::padding::{not_zero, pad, too_long, zero, Meaning};
use super::refuse::{broken, without_padding, Refusal};
use super::{Divider, Res, Work};
use crate::passes::blame::regrouped;
use crate::passes::memory::{elsewhere, HELP};
use crate::passes::divided::{Extent, Place, Shape, Step, Value};
use crate::placement::plan::Plan;
use crate::table::{DigitId, ValueId};
use moonlet::ops::{Def, InParts};
use moonlet::verify::{transfer, Expected, State, Transfer};
use moonlet::{Attr, Name, Op, Operand, Type};
use moonlet_logical::flat;

/// An instruction that a computation of the model needs.
pub(super) struct Call<'a> {
    pub(super) step: &'a flat::Step,
    pub(super) name: &'a str,
    pub(super) reads: Vec<ValueId>,
    pub(super) attrs: Vec<Attr>,
    pub(super) meaning: Meaning,
    /// It does not give the result of the step but a sum that this is computed from, because the step is this instruction, and it is done
    /// in parts.
    pub(super) part_of: Option<(&'a str, InParts)>,
}

/// What the rules of the instruction say about a call.
pub(super) struct Asked {
    pub(super) op: Op,
    /// What a device has of each operand, with the padding that it needs here.
    pub(super) made: Vec<Shape>,
    pub(super) types: Vec<Type>,
    pub(super) done: Transfer,
    /// How the instruction is done if its axis is divided.
    parts: Option<InParts>,
}

#[cfg(test)]
impl Asked {
    /// Of an instruction that cannot be done in parts.
    pub(super) fn new(op: Op, made: Vec<Shape>, types: Vec<Type>, done: Transfer) -> Asked {
        Asked { op, made, types, done, parts: None }
    }
}

impl<'a> Divider<'a> {
    /// Adds the step of a call, and those before it that pad its operands. Gives the first result.
    pub(super) fn compute(&mut self, w: &mut Work<'a>, mut call: Call<'a>) -> Res<ValueId> {
        if let Some(why) = elsewhere(&self.cx.topology, call.name) {
            return Err(self.refuse(w, &call, Refusal::new(why).help(HELP)));
        }
        let asked = self.ask(w, &call).map_err(|r| self.refuse(w, &call, r))?;
        if !asked.done.broken.is_empty() {
            if let Some((axis, parts)) = over_parts(&call, &asked) {
                return self.in_parts(w, call, axis, parts);
            }
            let why = broken(self.plan, &call, &asked);
            return Err(self.refuse(w, &call, why));
        }
        let results = results(self.plan, &call, &asked).map_err(|r| self.refuse(w, &call, r))?;
        self.padding_fits(w, &call, &asked).map_err(|r| self.refuse(w, &call, r))?;
        for (v, to) in call.reads.iter_mut().zip(&asked.made) {
            *v = w.padded(*v, to);
        }
        let makes = match call.part_of {
            Some((_, parts)) => vec![self.sum(w, &call, results, parts)?],
            None => self.outputs(w, &call, &asked, results)?,
        };
        let first = makes[0].0;
        let part_of = call.part_of.and_then(|(whole, _)| Name::new(whole));
        w.body.steps.push(Step::Compute { op: asked.op, reads: call.reads, makes, part_of });
        Ok(first)
    }

    /// Builds the instruction with all that a device has of its operands, and asks its rules.
    fn ask(&self, w: &Work<'a>, call: &Call<'a>) -> Result<Asked, Refusal> {
        let def = self.definition(call)?;
        let parts = def.for_tools().parts;
        let made = pad(call.reads.iter().map(|v| w.body.values[*v].shape.clone()).collect());
        let operands = call.reads.iter().zip(cut(made.clone())).map(|(v, s)| self.operand(w, *v, &s)).collect();
        let op = Op::of(def, operands, call.attrs.clone()).map_err(|e| Refusal::new(e.to_string()))?;
        let types: Vec<Type> = made.iter().map(|s| self.plan.shape_type(s)).collect();
        let done = transfer(&op, &types.iter().collect::<Vec<_>>());
        Ok(Asked { op, made, types, done, parts })
    }

    /// That of the compiler, which can say more than its text, or that of the model.
    fn definition(&self, call: &Call<'a>) -> Result<Def, Refusal> {
        let own = if let flat::Compute::Op { def, .. } = &call.step.compute { Some(def).filter(|d| d.name() == call.name) } else { None };
        match (self.cx.instructions.find(call.name), own) {
            (Some(known), Some(own)) if known.definition() != Some(&**own) => {
                let known = known.definition().map_or("one in code".to_string(), |d| d.to_string());
                Err(Refusal::new(format!("the model defines {own}, but the compiler has another definition of {}: {known}", call.name)).help("choose another name in the model"))
            }
            (Some(known), _) => Ok(known),
            (None, Some(own)) => Ok(own.clone().into()),
            (None, None) => Err(Refusal::new(format!("there is no instruction {}", call.name)).help("add its definition to the instructions of the compiler")),
        }
    }

    /// The linker gives the names; this one is for those who read the program at this point.
    fn operand(&self, w: &Work<'a>, v: ValueId, s: &Shape) -> Operand {
        let value = &w.body.values[v];
        let mut x = self.plan.operand(&value.name, s);
        if !w.copies.iter().any(|(_, copy)| *copy == v) {
            x.value.suffix.extend(value.suffix.clone());
        }
        x
    }

    /// Whether the IR can pad the operands like this, and the cells that padding adds do not change the result.
    fn padding_fits(&self, w: &Work<'a>, call: &Call<'a>, asked: &Asked) -> Result<(), Refusal> {
        let name = call.name;
        if let Some((a, k)) = not_zero(self.plan, &asked.op, &asked.made, call.meaning) {
            let axes: Vec<Extent> = asked.made[k].axis(a).cloned().into_iter().collect();
            let (a, from) = (&self.plan.axes[a].name, &w.body.values[call.reads[k]].name);
            let message = format!("{name} would add up the cells that padding adds to {a}, and nothing says that they are still 0 in {from}");
            return Err(Refusal::new(message).help(without_padding(self.plan, a)).divided(axes));
        }
        for (v, to) in call.reads.iter().zip(&asked.made) {
            let value = &w.body.values[*v];
            if let Some((x, least)) = too_long(self.plan, &value.shape, to) {
                let (a, padded) = (&self.plan.axes[x.axis].name, x.padded.map_or(0, |p| p.to));
                let message = format!("{name} needs {a} of {} with {padded} cells, as flatten made it of padded axes, but the IR pads only to {least}", value.name);
                return Err(Refusal::new(message).help(without_padding(self.plan, a)).divided(vec![x]));
            }
        }
        Ok(())
    }

    /// Adds the values of the step.
    fn outputs(&mut self, w: &mut Work<'a>, call: &Call<'a>, asked: &Asked, results: Vec<Option<Shape>>) -> Res<Vec<(ValueId, Vec<DigitId>)>> {
        let mut makes = vec![];
        for (o, shape) in call.step.outputs.iter().zip(results) {
            let Some(mut shape) = shape.filter(|s| self.is(s, o)) else {
                return Err(self.refuse(w, call, Refusal::new(format!("{} gives another shape than {o}", call.name))));
            };
            for x in &mut shape.axes {
                let zero = zero(self.plan, &asked.op, &asked.made, call.meaning, x.axis);
                x.padded.iter_mut().for_each(|p| p.zero = zero);
            }
            let partial = self.added_up(&mut shape).map_err(|r| self.refuse(w, call, r))?;
            makes.push((self.add(w, &o.name, shape)?, partial));
        }
        Ok(makes)
    }

    /// Whether this is what the model says of a value.
    fn is(&self, s: &Shape, said: &flat::Value) -> bool {
        s.axes.iter().map(|x| self.plan.axes[x.axis].name.as_str()).eq(said.axes.iter().map(|(a, _)| a.as_str())) && s.elem == said.elem
    }

    /// Adds the sum that the result of the step is computed from. The model has no name for it.
    fn sum(&mut self, w: &mut Work<'a>, call: &Call<'a>, results: Vec<Option<Shape>>, parts: InParts) -> Res<(ValueId, Vec<DigitId>)> {
        let (Some(Some(mut shape)), Some(name)) = (results.into_iter().next(), w.name(&call.step.outputs[0].name)) else {
            return Err(self.refuse(w, call, Refusal::new(format!("{} does not give a sum that can be used", call.name))));
        };
        let partial = self.added_up(&mut shape).map_err(|r| self.refuse(w, call, r))?;
        shape.axes.iter_mut().flat_map(|x| &mut x.padded).for_each(|p| p.zero = false);
        Ok((w.body.values.add(Value { name, suffix: Name::new(parts.suffix), shape, place: Place::default() }), partial))
    }

    /// A partial sum is added up where it is made. Gives the digits over which it was one.
    fn added_up(&self, shape: &mut Shape) -> Result<Vec<DigitId>, Refusal> {
        let partial = std::mem::take(&mut shape.partial);
        self.links.reduction(self.plan, &partial).map_err(|why| Refusal::new(why.to_string()))?;
        Ok(partial)
    }

    /// An instruction that needs all of `axis`, of which each device has a piece. The instruction says itself how that is done: a sum
    /// over the piece of each device, and what follows from the whole sum.
    fn in_parts(&mut self, w: &mut Work<'a>, call: Call<'a>, axis: Name, parts: InParts) -> Res<ValueId> {
        let (name, s) = (call.name, call.step);
        let info = self.plan.axes.iter().find(|a| a.name == axis).expect("an axis that is divided is in the plan");
        let divided: Vec<Extent> = call.reads.iter().flat_map(|v| &w.body.values[*v].shape.axes).filter(|x| self.plan.axes[x.axis].name == axis).cloned().collect();
        if info.bounded {
            let message = format!("not supported yet: {}: {name} in parts over {axis}, whose size is known only when the program starts, in '{s}'", w.function.name);
            return Err(self.mistake(w.site, message, &format!("divide another axis, or write a number in the dim line of {axis}"), &divided));
        }
        let size = info.size.expect("only axes of known size are divided") as u64;
        let padded: Vec<Extent> = divided.into_iter().filter(|x| x.padded.is_some()).collect();
        if !padded.is_empty() && !parts.zeros {
            let why = Refusal::new(format!("{name} cannot be done in parts with the padding that {axis} gets"));
            return Err(self.refuse(w, &call, why.help(without_padding(self.plan, &axis)).divided(padded)));
        }
        let sum = Call { step: s, name: parts.sum, reads: call.reads.clone(), attrs: vec![Attr::Axis(axis.clone())], meaning: Meaning::Any, part_of: Some((name, parts)) };
        let sum = self.compute(w, sum)?;
        let meaning = if parts.zeros { Meaning::Moved } else { Meaning::Any };
        let reads = call.reads.into_iter().chain([sum]).collect();
        // after the axis, the instruction can have more attributes
        let attrs = [&[Attr::Axis(axis), Attr::Number(size)], &call.attrs[1..]].concat();
        self.compute(w, Call { step: s, name: parts.apply, reads, attrs, meaning, part_of: None })
    }
}

/// The divided axis over which the instruction can be done in parts, if it says how. Its parts have no parts.
fn over_parts(call: &Call, asked: &Asked) -> Option<(Name, InParts)> {
    let (Some(parts), Some(Attr::Axis(a)), None) = (asked.parts, call.attrs.first(), call.part_of) else { return None };
    let divided = asked.types.iter().flat_map(|t| &t.axes).any(|x| x.name == *a && !x.split.is_empty());
    divided.then(|| (a.clone(), parts))
}

/// What a device has of each result. `None` for one that the plan has no numbers for.
fn results(plan: &Plan, call: &Call, asked: &Asked) -> Result<Vec<Option<Shape>>, Refusal> {
    let name = call.name;
    let first: State = match &asked.done.expected {
        Some(Expected::Exact(first)) => first.clone(),
        Some(Expected::Regrouped { state, read, made }) => state.clone().regrouped(read, made, &|d| plan.count(d)).map_err(|e| {
            Refusal::new(format!("the placement does not fit {name}: {e}")).help(e.help()).divided(regrouped(plan, &call.attrs, &asked.made))
        })?,
        Some(Expected::Outside(what)) => return Err(Refusal::new(format!("not supported yet: {what}, for which the IR has no rule"))),
        _ => return Err(Refusal::new(format!("not supported yet: {name} does not say what its result is"))),
    };
    let outputs = &call.step.outputs;
    let said = |k: usize| &outputs.get(k).unwrap_or(&outputs[0]).elem;
    let all: Vec<_> = [&first].into_iter().chain(&asked.done.more).enumerate().map(|(k, x)| plan.shape_of(x, said(k))).collect();
    if call.part_of.is_none() && all.len() != outputs.len() {
        return Err(Refusal::new(format!("{name} has {} results", all.len())));
    }
    Ok(all)
}

/// If one operand has a piece of an axis and another one all of it, only the same piece of the other one is read.
fn cut(mut all: Vec<Shape>) -> Vec<Shape> {
    let divided: Vec<Extent> = all.iter().flat_map(|s| s.divided()).cloned().collect();
    for x in all.iter_mut().flat_map(|s| &mut s.axes).filter(|x| x.digits.is_empty()) {
        if let Some(how) = divided.iter().find(|y| y.axis == x.axis) {
            x.digits = how.digits.clone();
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{context, extent, flat, plan, shape};

    #[test]
    fn only_the_same_piece_is_read() {
        let p = plan(&context(2, 4, "  chip: h\n  node: t"), "f(x : {t:8, h:8}):\n  return x\n");
        let x = shape(vec![extent(&p, "t", &[], None), extent(&p, "h", &[1], None)]);
        let y = shape(vec![extent(&p, "h", &[], None)]);
        assert_eq!(cut(vec![x.clone(), y.clone()]), [x, shape(vec![extent(&p, "h", &[1], None)])]);
        // two whole ones stay whole
        assert_eq!(cut(vec![y.clone(), y.clone()]), [y.clone(), y]);
    }

    /// Only an instruction that says how, over an axis that is divided, and that is not itself such a part.
    #[test]
    fn when_it_is_done_in_parts() {
        let p = plan(&context(1, 4, "  chip: h"), "f(x : {t:8, h:8}):\n  return x\n");
        let model = flat("f(x : {t:8, h:8}):\n  return rmsnorm(x, over=h)\n");
        let h = Name::new("h").unwrap();
        let known = moonlet::ops::Instructions::standard();
        let parts = known.find("rmsnorm").unwrap().for_tools().parts;
        let of = |digits: &[usize], parts: Option<InParts>, part_of: Option<(&'static str, InParts)>| {
            let made = vec![shape(vec![extent(&p, "t", &[], None), extent(&p, "h", digits, None)])];
            let op = Op::of(known.find("softmax").unwrap(), vec![p.operand(&h, &made[0])], vec![Attr::Axis(h.clone())]).unwrap();
            let types = made.iter().map(|s| p.shape_type(s)).collect();
            let call = Call { step: &model.functions[0].steps[0], name: "rmsnorm", reads: vec![], attrs: vec![Attr::Axis(h.clone())], meaning: Meaning::Any, part_of };
            over_parts(&call, &Asked { parts, ..Asked::new(op, made, types, Transfer::default()) }).map(|(a, _)| a)
        };
        assert_eq!(of(&[0], parts, None), Some(h.clone()));
        assert_eq!(of(&[], parts, None), None);
        assert_eq!(of(&[0], None, None), None);
        assert_eq!(of(&[0], parts, parts.map(|x| ("rmsnorm", x))), None);
    }
}
