//! Whether the parts of a divided program fit together.

use super::{Body, Divided, Gathering, Repeat, Returned, Step, TOP};
use crate::error::IrError;
use crate::plan::shape::{Extent, Shape};
use crate::plan::table::{AxisId, FunctionId, ValueId};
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
                    Step::Pad { from, makes } => b.check_padding(name, *from, *makes)?,
                    Step::Gather { from, makes, how, asked } => {
                        b.check_gathering(name, *from, *makes, how)?;
                        good(asked.is_none_or(|k| k < self.plan.changes.len()), || format!("{name}: the line that a value is gathered for"))?;
                    }
                    Step::Compute { op, reads, makes, .. } => {
                        let all = reads.iter().chain(makes.iter().map(|(v, _)| v)).all(|v| b.values.has(*v));
                        good(all && makes.iter().flat_map(|(_, p)| p).all(|d| self.plan.digits.has(*d)), || format!("{name}: a value or digit of {op}"))?;
                        self.check_rules(b, name, op, reads)?;
                    }
                    Step::Repeat(r) => self.check_repeat(b, name, r)?,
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
        // a layer can give the same value to the next one and to the outside
        let f_is_repeated = *name != self.plan.functions[TOP].name;
        let fits = b.returned.iter().all(|r| b.values.has(r.value) && r.how.fits(&b.values[r.value].shape));
        let known = |k: usize| f_is_repeated || !b.returned[..k].iter().any(|r| r.value == b.returned[k].value);
        good(fits && !b.returned.is_empty() && (0..b.returned.len()).all(known), || format!("{name}: the returned values"))?;
        if *name != self.plan.functions[TOP].name {
            return Ok(());
        }
        // what stays divided is what a line of the placement says
        let gathered = |r: &Returned, x: &Extent| x.digits.iter().all(|d| r.how.levels.contains(&(self.plan.digits[*d].level, x.axis)));
        let asked = |x: &Extent| self.plan.kept.iter().any(|k| k.axis == x.axis);
        good(b.returned.iter().all(|r| b.values[r.value].shape.axes.iter().all(|x| asked(x) || gathered(r, x))), || format!("{name}: a result that is not whole"))
    }

    fn check_sends(&self, f: FunctionId, b: &Body, name: &str) -> Result<(), IrError> {
        let groups = self.plan.layers.as_ref().map_or(0, |l| l.blocks.len());
        let fits = |s: &super::Send| f == TOP && b.values.has(s.value) && s.from != s.to && s.from < groups && s.to < groups;
        good(b.sends.iter().all(fits), || format!("{name}: what is sent"))
    }

    /// Asks the rules of the instruction again.
    fn check_rules(&self, b: &Body, name: &str, op: &Op, reads: &[ValueId]) -> Result<(), IrError> {
        let types: Vec<Type> = reads.iter().map(|v| self.plan.shape_type(&b.values[*v].shape)).collect();
        let done = op.transfer(&types.iter().collect::<Vec<_>>());
        if let Some(r) = done.broken.first() {
            return Err(IrError::Unfit(format!("{name}: {op}: {}", r.detail)));
        }
        if let Some(Expected::Regrouped { state, read, made }) = done.expected {
            state.regrouped(&read, &made, &|d| self.plan.count(d)).map_err(|e| IrError::Unfit(format!("{name}: {op}: {e}")))?;
        }
        Ok(())
    }

    fn check_repeat(&self, b: &Body, name: &str, r: &Repeat) -> Result<(), IrError> {
        let Repeat { function, axis, first, others, uses, layers, loops, .. } = r;
        good(uses.iter().all(|k| *k < first.len() + others.len()), || format!("{name}: what a layer reads"))?;
        good(first.iter().copied().chain(r.results()).chain(others.iter().map(|a| a.value())).all(|v| b.values.has(v)), || format!("{name}: a value of a repeat"))?;
        good(self.bodies.has(*function) && self.plan.axes.has(*axis), || format!("{name}: what a repeat calls"))?;
        let returned = self.bodies[*function].returned.len();
        good(!first.is_empty() && first.len() == r.makes.len() && first.len() <= returned && r.joined.iter().all(|(k, _)| (first.len()..returned).contains(k)), || format!("{name}: the results of a repeat"))?;
        good(!r.always || loops.len() <= 1, || format!("{name}: a repeat that is one loop"))?;
        let groups = self.groups(r);
        let next = |l: usize, r: &super::Run| (r.first == l && r.count > 0 && groups.get(l..l + r.count)?.iter().all(|g| *g == r.group)).then_some(l + r.count);
        good(loops.is_empty() || loops.iter().try_fold(0, next) == Some(*layers), || format!("{name}: the loops of a repeat"))
    }
}

impl Gathering {
    /// Whether the value has the axes.
    fn fits(&self, shape: &Shape) -> bool {
        self.levels.iter().map(|(_, a)| a).chain(&self.trimmed).all(|a| shape.axis(*a).is_some())
    }
}

impl Body {
    /// The axes that are gathered are whole after it and without padding, or divided by the first of their digits with the same padding.
    /// The others stay as they are.
    fn check_gathering(&self, name: &str, from: ValueId, makes: ValueId, how: &Gathering) -> Result<(), IrError> {
        good(self.values.has(from) && self.values.has(makes), || format!("{name}: a value that is gathered"))?;
        let (x, y) = (&self.values[from].shape, &self.values[makes].shape);
        let over = |a: AxisId| how.levels.iter().filter(|(_, b)| *b == a).count();
        let one = |(x, y): (&Extent, &Extent)| {
            let more = x.digits.len() > y.digits.len() && x.digits.starts_with(&y.digits);
            let padded = y.padded == x.padded.filter(|_| !y.digits.is_empty());
            let trimmed = (x.padded != y.padded) == how.trimmed.contains(&x.axis);
            x.axis == y.axis && if x == y { over(x.axis) == 0 } else { more && padded && trimmed && over(x.axis) > 0 }
        };
        good(how.fits(x) && x.axes.len() == y.axes.len() && x.axes.iter().zip(&y.axes).all(one), || format!("{name}: how {} is gathered", self.values[from].name))
    }

    fn check_padding(&self, name: &str, from: ValueId, makes: ValueId) -> Result<(), IrError> {
        good(self.values.has(from) && self.values.has(makes), || format!("{name}: a value that is padded"))?;
        let (x, y) = (&self.values[from].shape, &self.values[makes].shape);
        let whole = x.axes.iter().zip(&y.axes).all(|(x, y)| x == y || x.axis == y.axis && x.digits.is_empty() && x.padded.is_none() && y.padded.is_some());
        good(x.axes.len() == y.axes.len() && whole, || format!("{name}: the padding of {}", self.values[from].name))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::divided::{Place, Run, Send, Why};
    use crate::passes::testing::{context, looped};
    use crate::plan::table::{AxisId, DigitId, Id};
    use crate::Context;
    use test_case::test_case;

    const TOP: FunctionId = FunctionId::FIRST;

    /// With a product, padding of a whole operand, layers in loops, and something that is sent.
    fn program() -> Divided {
        let cx = Context { loops: true, ..context(2, 4, "  node: layer\n  chip: x.h") };
        looped(&cx, "g(y, w):\n  return y * w\n\nf(x : {t:8, h:7}, m : {h, o:4}, w : {layer:3, o}):\n  a = x *[h] m\n  return repeat g over layer (a ; w)\n")
    }

    fn repeat(d: &mut Divided) -> &mut Step {
        d.bodies[TOP].steps.iter_mut().find(|s| matches!(s, Step::Repeat(_))).unwrap()
    }

    fn loops(d: &mut Divided) -> &mut Vec<Run> {
        let Step::Repeat(Repeat { loops, .. }) = repeat(d) else { unreachable!() };
        loops
    }

    /// Two axes over two levels, of which one is gathered and loses its padding.
    fn gathering() -> Divided {
        crate::passes::testing::divided(&context(2, 4, "  node: t\n  chip: h"), "f(x : {t:8, h:7}):\n  y = softmax(x, over=h)\n  return y\n")
    }

    fn gather(d: &mut Divided) -> (&mut ValueId, &mut ValueId, &mut Gathering) {
        let Step::Gather { from, makes, how, .. } = &mut d.bodies[TOP].steps[0] else { unreachable!() };
        (from, makes, how)
    }

    #[test_case(|_| (), None; "as it is made")]
    #[test_case(|d| *gather(d).0 = FAR, Some("a value that is gathered"); "no value")]
    #[test_case(|d| *gather(d).1 = *gather(d).0, Some("how x is gathered"); "nothing changes")]
    #[test_case(|d| gather(d).2.trimmed.clear(), Some("how x is gathered"); "padding is forgotten")]
    #[test_case(|d| gather(d).2.levels.clear(), Some("how x is gathered"); "over no level")]
    #[test_case(|d| gather(d).2.levels[0].1 = AxisId::FIRST, Some("how x is gathered"); "another axis")]
    #[test_case(|d| if let Step::Gather { asked, .. } = &mut d.bodies[TOP].steps[0] { *asked = Some(0) }, Some("the line that a value is gathered for"); "a line that is not there")]
    #[test_case(|d| gather(d).2.levels[0].1 = AxisId::FAR, Some("how x is gathered"); "no axis")]
    fn broken_gathering(change: fn(&mut Divided), want: Option<&str>) {
        let mut d = gathering();
        change(&mut d);
        assert_eq!(d.check().err().map(|e| e.to_string()), want.map(|w| format!("f: {w}")));
    }

    /// Only what a line of the placement keeps can stay divided at the end.
    #[test_case(|_| (), None; "as it is made")]
    #[test_case(|d| d.plan.kept.clear(), Some("a result that is not whole"); "no line says so")]
    #[test_case(|d| d.plan.kept[0].axis = AxisId::FAR, Some("what stays divided"); "no axis")]
    fn kept(change: fn(&mut Divided), want: Option<&str>) {
        let mut d = crate::passes::testing::divided(&context(2, 4, "  chip: h\n  chip: y.h"), "f(x : {t:8, h:8}):\n  y = silu(x)\n  return y\n");
        change(&mut d);
        let said = d.check().err().map(|e| e.to_string());
        assert!(said.is_some() == want.is_some() && want.is_none_or(|w| said.as_ref().unwrap().contains(w)), "{said:?}");
    }

    /// Only the inner level is gathered: the pieces are larger, and begin at the same places.
    #[test_case(|_| (), true; "as it is made")]
    #[test_case(|x| x.digits.reverse(), false; "in another order")]
    #[test_case(|x| x.padded = Some(8), false; "padding that is lost")]
    fn larger_pieces(change: fn(&mut Extent), good: bool) {
        let mut d = crate::passes::testing::divided(&context(2, 4, "  node,chip: t\n  y → chip: h"), "f(x : {t:8, h:4}):\n  y = silu(x)\n  return silu(y)\n");
        let b = &mut d.bodies[TOP];
        let Step::Gather { from, makes, how, .. } = b.steps[1].clone() else { unreachable!() };
        change(&mut b.values[from].shape.axes[0]);
        assert_eq!(b.check_gathering("f", from, makes, &how).is_ok(), good);
    }

    const FAR: ValueId = ValueId::FAR;

    #[test_case(|_| (), None; "as it is made")]
    #[test_case(|d| d.bodies[TOP].values[ValueId::FIRST].shape.axes[0].axis = AxisId::FAR, Some("an axis or digit of x"); "axis of a value")]
    #[test_case(|d| d.bodies[TOP].values[ValueId::FIRST].shape.partial.push(DigitId::FIRST), Some("x stays a partial sum"); "partial sum")]
    #[test_case(|d| d.bodies[TOP].values[ValueId::FIRST].place = Place { group: Some(2), why: Why::Readers }, Some("the devices of x"); "place")]
    #[test_case(|d| d.bodies[TOP].returned[0].value = FAR, Some("the returned values"); "result")]
    #[test_case(|d| d.bodies[TOP].returned.clear(), Some("the returned values"); "no result")]
    #[test_case(|d| d.bodies[TOP].returned.extend_from_within(..), Some("the returned values"); "a result twice")]
    #[test_case(|d| d.bodies[TOP].sends[0].to = 2, Some("what is sent"); "send to nobody")]
    #[test_case(|d| { let s: &mut Send = &mut d.bodies[TOP].sends[0]; s.to = s.from }, Some("what is sent"); "send to itself")]
    #[test_case(|d| d.bodies[TOP].origins[0] = 99, Some("where its steps come from"); "origin")]
    #[test_case(|d| d.bodies[TOP].origins.truncate(1), Some("where its steps come from"); "no origin")]
    #[test_case(|d| loops(d)[0].count += 1, Some("the loops of a repeat"); "loops that overlap")]
    #[test_case(|d| loops(d)[1].first = 0, Some("the loops of a repeat"); "a loop that begins too early")]
    #[test_case(|d| loops(d).truncate(1), Some("the loops of a repeat"); "layers without a loop")]
    #[test_case(|d| loops(d)[1].group = Some(0), Some("the loops of a repeat"); "a loop on other devices")]
    #[test_case(|d| loops(d).clear(), None; "layers one by one")]
    #[test_case(|d| if let Step::Repeat(Repeat { uses, .. }) = repeat(d) { uses.push(2) }, Some("what a layer reads"); "use")]
    #[test_case(|d| if let Step::Repeat(Repeat { first, .. }) = repeat(d) { first[0] = FAR }, Some("a value of a repeat"); "first value")]
    #[test_case(|d| if let Step::Repeat(Repeat { function, .. }) = repeat(d) { *function = FunctionId::FAR }, Some("what a repeat calls"); "function")]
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
