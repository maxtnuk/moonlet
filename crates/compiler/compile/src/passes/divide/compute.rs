//! What an instruction makes of divided operands. Only its rules are asked.

use super::padding::pad;
use super::refuse::Refusal;
use super::{Divider, Work};
use crate::divided::{Place, Step, Value};
use crate::error::Res;
use crate::pass::memory::HELP;
use crate::plan::Plan;
use crate::plan::shape::{Extent, Shape};
use crate::plan::table::{AxisId, DigitId, ValueId};
use moonlet::ops::{Def, InParts};
use moonlet::verify::{Expected, State, Transfer};
use moonlet::{Attr, Name, Op, Operand, Type};
use moonlet_logical::flat;

/// An instruction that a computation of the model needs.
pub(super) struct Call<'a> {
    pub(super) step: &'a flat::Step,
    pub(super) name: &'a str,
    pub(super) reads: Vec<ValueId>,
    /// What it sees of each: all that a device has, or a piece of it.
    pub(super) had: Vec<Shape>,
    pub(super) attrs: Vec<Attr>,
    /// It gives only this result of the step.
    pub(super) part: Option<usize>,
    /// It does not give the result of the step but a sum that this is computed from, because the step is this instruction, and it is done
    /// in parts.
    pub(super) part_of: Option<(&'a str, InParts)>,
}

impl<'a> Call<'a> {
    /// What it gives, as the model says it.
    fn outputs(&self) -> &'a [flat::Value] {
        let all = &self.step.outputs;
        self.part.map_or(all, |k| &all[k..=k])
    }

    /// The divided axis over which the instruction can be done in parts, if it says how. Its parts have no parts.
    fn over_parts(&self, asked: &Asked) -> Option<(Name, InParts)> {
        let (Some(parts), Some(Attr::Axis(a)), None) = (asked.parts, self.attrs.first(), self.part_of) else { return None };
        let divided = asked.types.iter().flat_map(|t| &t.axes).any(|x| x.name == *a && !x.split.is_empty());
        divided.then(|| (a.clone(), parts))
    }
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

impl Asked {
    /// What a device has of each result. `None` for one that the plan has no numbers for. `alone`: what it has of an axis that comes from
    /// nothing.
    fn results(&self, plan: &Plan, call: &Call, alone: impl Fn(&Name) -> Option<Extent>) -> Result<Vec<Option<Shape>>, Refusal> {
        let name = call.name;
        let first: State = match &self.done.expected {
            Some(Expected::Stated { axes, elem }) => {
                let axes = axes.iter().map(alone).collect::<Option<_>>();
                return Ok(vec![axes.map(|axes| Shape { axes, partial: vec![], elem: elem.clone() })]);
            }
            Some(Expected::Exact(first)) => first.clone(),
            Some(Expected::Regrouped { state, read, made }) => state.clone().regrouped(read, made, &|d| plan.count(d)).map_err(|e| {
                Refusal::new(format!("the placement does not fit {name}: {e}")).help(e.help()).divided(plan.regrouped(&call.attrs, &self.made))
            })?,
            Some(Expected::Outside(what)) => return Err(Refusal::new(format!("not supported yet: {what}, for which the IR has no rule"))),
            _ => return Err(Refusal::new(format!("not supported yet: {name} does not say what its result is"))),
        };
        let outputs = call.outputs();
        let said = |k: usize| &outputs.get(k).unwrap_or(&outputs[0]).elem;
        let all: Vec<_> = [&first].into_iter().chain(&self.done.more).enumerate().map(|(k, x)| plan.shape_of(x, said(k))).collect();
        if call.part_of.is_none() && all.len() != outputs.len() {
            return Err(Refusal::new(format!("{name} has {} results", all.len())));
        }
        Ok(all)
    }
}

#[cfg(test)]
impl Asked {
    /// Of an instruction that cannot be done in parts.
    pub(super) fn new(op: Op, made: Vec<Shape>, types: Vec<Type>, done: Transfer) -> Asked {
        Asked { op, made, types, done, parts: None }
    }
}

impl<'a> Divider<'a> {
    /// Adds the step of a call, and those before it that gather and pad its operands. Gives the first result.
    pub(super) fn compute(&mut self, w: &mut Work<'a>, mut call: Call<'a>) -> Res<ValueId> {
        if let Some(why) = self.cx.elsewhere(call.name) {
            return Err(self.refuse(w, &call, Refusal::new(why).help(HELP)));
        }
        let asked = self.ask(w, &call, call.had.clone()).map_err(|r| self.refuse(w, &call, r))?;
        if !asked.done.broken.is_empty() {
            if let Some((axis, parts)) = call.over_parts(&asked) {
                return self.in_parts(w, call, axis, parts);
            }
            let Some(axes) = asked.taken_apart(self.plan).is_empty().then(|| self.least(w, &call)).flatten() else {
                let why = asked.broken(self.plan, &call);
                return Err(self.refuse(w, &call, why));
            };
            self.gather(w, &mut call, &axes)?;
            return self.compute(w, call);
        }
        if let Err(why) = self.padding_fits(w, &call, &call.had, &asked.made) {
            let Some(axes) = self.least(w, &call) else { return Err(self.refuse(w, &call, why)) };
            self.gather(w, &mut call, &axes)?;
            return self.compute(w, call);
        }
        let moved = w.moved(call.step);
        let alone = |a: &Name| self.plan.alone(a).map(|x| moved.and_then(|v| w.has(v).axis(x.axis)).cloned().unwrap_or(x));
        let results = asked.results(self.plan, &call, alone).map_err(|r| self.refuse(w, &call, r))?;
        for (v, to) in call.reads.iter_mut().zip(&asked.made) {
            let to = to.without_cuts(&w.body.values[*v].shape);
            *v = w.padded(*v, &to);
        }
        let makes = match call.part_of {
            Some((_, parts)) => vec![self.sum(w, &call, results, parts)?],
            None => self.outputs(w, &call, results)?,
        };
        let first = makes[0].0;
        let part_of = call.part_of.and_then(|(whole, _)| Name::new(whole));
        w.body.steps.push(Step::Compute { op: asked.op, reads: call.reads, makes, part_of });
        Ok(first)
    }

    /// The axes to gather so that the instruction is possible, and that no operand needs padding that the IR cannot add.
    fn least(&self, w: &Work<'a>, call: &Call<'a>) -> Option<Vec<Vec<AxisId>>> {
        let fits = |s: &[Shape]| self.ask(w, call, s.to_vec()).is_ok_and(|a| a.done.broken.is_empty() && self.padding_fits(w, call, s, &a.made).is_ok());
        self.plan.least(&call.had, fits)
    }

    /// Lets the call read all of these axes of each operand.
    fn gather(&mut self, w: &mut Work<'a>, call: &mut Call<'a>, axes: &[Vec<AxisId>]) -> Res<()> {
        let mut how = vec![];
        for (v, axes) in call.reads.iter().zip(axes) {
            let shape = &w.body.values[*v].shape;
            let to = shape.whole(axes);
            let links = self.plan.gathering(self.links, shape, &to).map_err(|why| self.refuse(w, call, Refusal::no_link(&why, shape, axes)))?;
            how.push((to, links));
        }
        for (k, (to, how)) in how.into_iter().enumerate() {
            // it can be that the device has all of it, and was only to read a piece
            if !how.is_empty() {
                call.reads[k] = w.gathered(call.reads[k], to, how, None);
            }
            call.had[k] = call.had[k].whole(&axes[k]);
        }
        Ok(())
    }

    /// Builds the instruction with all that a device has of its operands, and asks its rules. `had` is that without padding.
    fn ask(&self, w: &Work<'a>, call: &Call<'a>, had: Vec<Shape>) -> Result<Asked, Refusal> {
        let def = self.definition(call)?;
        let parts = def.for_tools().parts;
        let made = pad(had);
        let operands = call.reads.iter().zip(cut(made.clone())).map(|(v, s)| self.operand(w, *v, &s)).collect();
        let op = Op::of(def, operands, call.attrs.clone()).map_err(|e| Refusal::new(e.to_string()))?;
        let types: Vec<Type> = made.iter().map(|s| self.plan.shape_type(s)).collect();
        let done = op.transfer(&types.iter().collect::<Vec<_>>());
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

    /// Whether the IR can pad the operands like this. `had` is what the devices have of them without that.
    fn padding_fits(&self, w: &Work<'a>, call: &Call<'a>, had: &[Shape], made: &[Shape]) -> Result<(), Refusal> {
        let name = call.name;
        for ((v, now), to) in call.reads.iter().zip(had).zip(made) {
            let value = &w.body.values[*v];
            if let Some((x, least)) = self.plan.too_long(now, to) {
                let (a, padded) = (&self.plan.axes[x.axis].name, x.padded.unwrap_or_default());
                let message = format!("{name} needs {a} of {} with {padded} cells, as flatten made it of padded axes, but the IR pads only to {least}", value.name);
                return Err(Refusal::new(message).help(self.plan.without_padding(a)).divided(vec![x]));
            }
        }
        Ok(())
    }

    /// Adds the values of the step.
    fn outputs(&mut self, w: &mut Work<'a>, call: &Call<'a>, results: Vec<Option<Shape>>) -> Res<Vec<(ValueId, Vec<DigitId>)>> {
        let mut makes = vec![];
        for (o, shape) in call.outputs().iter().zip(results) {
            let Some(mut shape) = shape.filter(|s| self.is(s, o)) else {
                return Err(self.refuse(w, call, Refusal::new(format!("{} gives another shape than {o}", call.name))));
            };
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
        let (Some(Some(mut shape)), Some(name)) = (results.into_iter().next(), w.name(&call.outputs()[0].name)) else {
            return Err(self.refuse(w, call, Refusal::new(format!("{} does not give a sum that can be used", call.name))));
        };
        let partial = self.added_up(&mut shape).map_err(|r| self.refuse(w, call, r))?;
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
        let sum = Call { step: s, name: parts.sum, reads: call.reads.clone(), had: call.had.clone(), attrs: vec![Attr::Axis(axis)], part: None, part_of: Some((name, parts)) };
        let sum = self.compute(w, sum)?;
        let had = call.had.into_iter().chain([w.has(sum).clone()]).collect();
        let reads = call.reads.into_iter().chain([sum]).collect();
        self.compute(w, Call { step: s, name: parts.apply, reads, had, attrs: call.attrs, part: None, part_of: None })
    }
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
    use crate::passes::testing::{context, extent, flat, plan, shape};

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
            let call = Call { step: &model.functions[0].steps[0], name: "rmsnorm", reads: vec![], had: vec![], attrs: vec![Attr::Axis(h.clone())], part: None, part_of };
            call.over_parts(&Asked { parts, ..Asked::new(op, made, types, Transfer::default()) }).map(|(a, _)| a)
        };
        assert_eq!(of(&[0], parts, None), Some(h.clone()));
        assert_eq!(of(&[], parts, None), None);
        assert_eq!(of(&[0], None, None), None);
        assert_eq!(of(&[0], parts, parts.map(|x| ("rmsnorm", x))), None);
    }
}
