//! Whether the parts of a divided program fit together.

use super::{Body, Divided, Step, TOP};
use crate::error::IrError;
use crate::table::{FunctionId, ValueId};
use moonlet::verify::Expected;
use moonlet::{Op, Type};

/// The text is only made if something is wrong, because this looks at every value after every pass.
fn good(ok: bool, what: impl FnOnce() -> String) -> Result<(), IrError> {
    if ok { Ok(()) } else { Err(IrError::Unfit(what())) }
}

impl Divided {
    /// Whether every number points to an entry, and all steps follow the rules.
    pub(crate) fn check(&self) -> Result<(), IrError> {
        self.plan.check()?;
        good(self.bodies.ids().eq(self.plan.functions.ids()), || "the functions differ from those of the plan".to_string())?;
        for f in self.bodies.ids() {
            let (b, name) = (&self.bodies[f], &self.plan.functions[f].name);
            self.check_values(b, name)?;
            self.check_sends(f, b, name)?;
            let model = self.model.functions.iter().find(|m| m.name == *name).map_or(0, |m| m.steps.len());
            good(b.origins.len() == b.steps.len() && b.origins.iter().all(|k| *k < model), || format!("{name}: where its steps come from"))?;
            for s in &b.steps {
                match s {
                    Step::Pad { from, makes } => check_padding(b, name, *from, *makes)?,
                    Step::Compute { op, reads, makes, .. } => {
                        let all = reads.iter().chain(makes.iter().map(|(v, _)| v)).all(|v| b.values.has(*v));
                        good(all && makes.iter().flat_map(|(_, p)| p).all(|d| self.plan.digits.has(*d)), || format!("{name}: a value or digit of {op}"))?;
                        self.check_rules(b, name, op, reads)?;
                    }
                    Step::Repeat { .. } => self.check_repeat(b, name, s)?,
                }
            }
        }
        Ok(())
    }

    fn check_values(&self, b: &Body, name: &str) -> Result<(), IrError> {
        let groups = self.plan.layers.as_ref().map_or(0, |l| l.blocks.len());
        for v in b.values.iter() {
            let axes = v.shape.axes.iter().all(|x| self.plan.axes.has(x.axis) && x.digits.iter().all(|d| self.plan.digits.has(*d)));
            good(axes, || format!("{name}: an axis or digit of {}", v.name))?;
            good(v.shape.partial.is_empty(), || format!("{name}: {} stays a partial sum", v.name))?;
            good(v.place.group.is_none_or(|g| g < groups), || format!("{name}: the devices of {}", v.name))?;
        }
        let returned = b.values.has(b.returned) && b.gathered.iter().map(|(_, a)| a).chain(&b.trimmed).all(|a| b.values[b.returned].shape.axis(*a).is_some());
        good(returned, || format!("{name}: the returned value"))
    }

    fn check_sends(&self, f: FunctionId, b: &Body, name: &str) -> Result<(), IrError> {
        let groups = self.plan.layers.as_ref().map_or(0, |l| l.blocks.len());
        let fits = |s: &super::Send| f == TOP && b.values.has(s.value) && s.from != s.to && s.from < groups && s.to < groups;
        good(b.sends.iter().all(fits), || format!("{name}: what is sent"))
    }

    /// Asks the rules of the instruction again.
    fn check_rules(&self, b: &Body, name: &str, op: &Op, reads: &[ValueId]) -> Result<(), IrError> {
        let types: Vec<Type> = reads.iter().map(|v| self.plan.shape_type(&b.values[*v].shape)).collect();
        let done = moonlet::verify::transfer(op, &types.iter().collect::<Vec<_>>());
        if let Some(r) = done.broken.first() {
            return Err(IrError::Unfit(format!("{name}: {op}: {}", r.detail)));
        }
        if let Some(Expected::Regrouped { state, read, made }) = done.expected {
            state.regrouped(&read, &made, &|d| self.plan.count(d)).map_err(|e| IrError::Unfit(format!("{name}: {op}: {e}")))?;
        }
        Ok(())
    }

    fn check_repeat(&self, b: &Body, name: &str, s: &Step) -> Result<(), IrError> {
        let Step::Repeat { function, axis, first, others, uses, makes, layers, loops } = s else { return Ok(()) };
        good(uses.iter().all(|k| *k <= others.len()), || format!("{name}: what a layer reads"))?;
        good([*first, *makes].into_iter().chain(others.iter().map(|a| a.value())).all(|v| b.values.has(v)), || format!("{name}: a value of a repeat"))?;
        good(self.bodies.has(*function) && self.plan.axes.has(*axis), || format!("{name}: what a repeat calls"))?;
        let groups = self.groups(s);
        let next = |l: usize, r: &super::Run| (r.first == l && r.count > 0 && groups.get(l..l + r.count)?.iter().all(|g| *g == r.group)).then_some(l + r.count);
        good(loops.is_empty() || loops.iter().try_fold(0, next) == Some(*layers), || format!("{name}: the loops of a repeat"))
    }
}

fn check_padding(b: &Body, name: &str, from: ValueId, makes: ValueId) -> Result<(), IrError> {
    good(b.values.has(from) && b.values.has(makes), || format!("{name}: a value that is padded"))?;
    let (x, y) = (&b.values[from].shape, &b.values[makes].shape);
    let whole = x.axes.iter().zip(&y.axes).all(|(x, y)| x == y || x.axis == y.axis && x.digits.is_empty() && x.padded.is_none() && y.padded.is_some());
    good(x.axes.len() == y.axes.len() && whole, || format!("{name}: the padding of {}", b.values[from].name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::Id;
    use crate::passes::divided::{Place, Run, Send, Why};
    use crate::table::{AxisId, DigitId};
    use crate::testing::{context, looped};
    use crate::Context;
    use test_case::test_case;

    const TOP: FunctionId = FunctionId::FIRST;

    /// With a product, padding of a whole operand, layers in loops, and something that is sent.
    fn program() -> Divided {
        let cx = Context { loops: true, ..context(2, 4, "  node: layer\n  chip: x.h") };
        looped(&cx, "g(y, w):\n  return y * w\n\nf(x : {t:8, h:7}, m : {h, o:4}, w : {layer:3, o}):\n  a = x *[h] m\n  return repeat g over layer (a ; w)\n")
    }

    fn repeat(d: &mut Divided) -> &mut Step {
        d.bodies[TOP].steps.iter_mut().find(|s| matches!(s, Step::Repeat { .. })).unwrap()
    }

    fn loops(d: &mut Divided) -> &mut Vec<Run> {
        let Step::Repeat { loops, .. } = repeat(d) else { unreachable!() };
        loops
    }

    const FAR: ValueId = ValueId::FAR;

    #[test_case(|_| (), None; "as it is made")]
    #[test_case(|d| d.bodies[TOP].values[ValueId::FIRST].shape.axes[0].axis = AxisId::FAR, Some("an axis or digit of x"); "axis of a value")]
    #[test_case(|d| d.bodies[TOP].values[ValueId::FIRST].shape.partial.push(DigitId::FIRST), Some("x stays a partial sum"); "partial sum")]
    #[test_case(|d| d.bodies[TOP].values[ValueId::FIRST].place = Place { group: Some(2), why: Why::Readers }, Some("the devices of x"); "place")]
    #[test_case(|d| d.bodies[TOP].returned = FAR, Some("the returned value"); "result")]
    #[test_case(|d| d.bodies[TOP].sends[0].to = 2, Some("what is sent"); "send to nobody")]
    #[test_case(|d| { let s: &mut Send = &mut d.bodies[TOP].sends[0]; s.to = s.from }, Some("what is sent"); "send to itself")]
    #[test_case(|d| d.bodies[TOP].origins[0] = 99, Some("where its steps come from"); "origin")]
    #[test_case(|d| d.bodies[TOP].origins.truncate(1), Some("where its steps come from"); "no origin")]
    #[test_case(|d| loops(d)[0].count += 1, Some("the loops of a repeat"); "loops that overlap")]
    #[test_case(|d| loops(d)[1].first = 0, Some("the loops of a repeat"); "a loop that begins too early")]
    #[test_case(|d| loops(d).truncate(1), Some("the loops of a repeat"); "layers without a loop")]
    #[test_case(|d| loops(d)[1].group = Some(0), Some("the loops of a repeat"); "a loop on other devices")]
    #[test_case(|d| loops(d).clear(), None; "layers one by one")]
    #[test_case(|d| if let Step::Repeat { uses, .. } = repeat(d) { uses.push(2) }, Some("what a layer reads"); "use")]
    #[test_case(|d| if let Step::Repeat { first, .. } = repeat(d) { *first = FAR }, Some("a value of a repeat"); "first value")]
    #[test_case(|d| if let Step::Repeat { function, .. } = repeat(d) { *function = FunctionId::FAR }, Some("what a repeat calls"); "function")]
    #[test_case(|d| if let Step::Pad { from, makes } = &mut d.bodies[TOP].steps[0] { std::mem::swap(from, makes) }, Some("the padding of"); "padding is removed")]
    #[test_case(|d| if let Step::Compute { reads, .. } = &mut d.bodies[TOP].steps[1] { reads[1] = ValueId::new(1) }, Some("matmul"); "an operand without its padding")]
    fn broken_programs(change: fn(&mut Divided), want: Option<&str>) {
        let mut d = program();
        change(&mut d);
        match (d.check(), want) {
            (Ok(()), None) => {}
            (Err(e), Some(want)) => assert!(e.to_string().contains(want), "{e}"),
            (found, _) => panic!("{found:?}"),
        }
    }
}
