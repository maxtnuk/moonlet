//! The instruction that a computation of the model is.

use super::compute::Call;
use super::{Divider, Work};
use crate::error::Res;
use crate::plan::shape::Extent;
use crate::plan::table::ValueId;
use moonlet::{Attr, Name};
use moonlet_logical::flat::{self, Compute};
use thiserror::Error;

/// A computation that no instruction does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
enum NoInstruction {
    #[error("a rename with a condition, which the pass conditions writes as instructions")]
    Condition,
    #[error("windows, which the pass conditions writes as instructions")]
    Window,
    #[error("the name of an axis")]
    Name,
    #[error("an axis whose size is not a number is taken apart")]
    Size,
    #[error("layers inside of layers")]
    Layers,
}

impl<'a> Divider<'a> {
    /// Adds what a computation makes to the body. `repeated`: the function is that of a layer.
    pub(super) fn step(&mut self, w: &mut Work<'a>, s: &'a flat::Step, repeated: bool) -> Res<()> {
        if repeated && self.plan.layer(s).is_some() {
            return self.unsupported(w, s, "divided layers inside of other layers");
        }
        match &s.compute {
            Compute::Repeat { function, axis, first, args } if !repeated => return self.repeat(w, s, (function, axis), std::slice::from_ref(first), args),
            Compute::Loop { function, axis, first, args } if !repeated => return self.repeat(w, s, (function, axis), first, args),
            Compute::Entry { input, axis, index } if w.stacks.contains_key(input.as_str()) || w.known.get(input.as_str()) == Some(&None) => return self.entry(w, s, input, axis, *index),
            Compute::Cut { input, from, to } => return self.cut(w, s, input, from, to),
            _ => {}
        }
        let (name, reads, attrs) = match instruction(&s.compute) {
            Ok(i) => i,
            Err(why) => return self.unsupported(w, s, &why.to_string()),
        };
        // all that cannot be read is told, and not only the first
        let reads: Vec<Res<ValueId>> = reads.into_iter().map(|n| self.read(w, n)).collect();
        let reads: Vec<ValueId> = reads.into_iter().collect::<Res<_>>()?;
        self.shared_scale(w, s, &reads)?;
        let all = w.moves(s);
        let had = reads.iter().map(|v| if all { &w.body.values[*v].shape } else { w.has(*v) }).cloned().collect();
        self.compute(w, Call { step: s, name, reads, had, attrs, part: None, part_of: None }).map(|_| ())
    }

    /// The IR has an instruction for each part of an axis, and none for a part that nothing reads.
    fn cut(&mut self, w: &mut Work<'a>, s: &'a flat::Step, input: &str, from: &str, to: &[(String, Option<usize>)]) -> Res<()> {
        let v = self.read(w, input)?;
        let from = Name::new(from).expect("axes of the plan have good names");
        let mut first = 0;
        for (k, (a, n)) in to.iter().enumerate() {
            let (Some(a), Some(n)) = (Name::new(a), *n) else { return self.unsupported(w, s, &NoInstruction::Size.to_string()) };
            let name = &s.outputs[k].name;
            if w.reads(name) {
                let attrs = vec![Attr::Cut { from: from.clone(), to: a, size: n }, Attr::Number(first as u64)];
                self.compute(w, Call { step: s, name: "cut", reads: vec![v], had: vec![w.has(v).clone()], attrs, part: Some(k), part_of: None })?;
            }
            first += n;
        }
        Ok(())
    }

    fn unsupported(&mut self, w: &Work<'a>, s: &flat::Step, what: &str) -> Res<()> {
        self.fail(w.site, format!("not supported yet: {}: {what}, in '{s}'", w.function.name), "")
    }

    /// A type with one scale for all cells needs all of them to choose it.
    fn shared_scale(&mut self, w: &Work<'a>, s: &flat::Step, reads: &[ValueId]) -> Res<()> {
        let Compute::Convert { to, .. } = &s.compute else { return Ok(()) };
        let axes: Vec<Extent> = w.has(reads[0]).divided().cloned().collect();
        if !to.dtype.whole_scale() || axes.is_empty() {
            return Ok(());
        }
        let message = format!("{}: all cells of {to} share a scale, but every device has only a piece of the value and would choose its own, in '{s}'", w.function.name);
        Err(self.mistake(w.site, message, "divide another axis, or convert to another element type", &axes))
    }
}

/// The one table of what the symbols and functions of the logical file are in the IR: the name of an instruction, the values that it reads,
/// and its attributes.
fn instruction(c: &Compute) -> Result<(&str, Vec<&str>, Vec<Attr>), NoInstruction> {
    let axis_of = |a: &str| Attr::Axis(Name::new(a).expect("axes of the plan have good names"));
    let name = |a: &str| Name::new(a).ok_or(NoInstruction::Name);
    Ok(match c {
        Compute::Contract { left, right, over } => ("matmul", vec![left, right], vec![Attr::Axes(over.iter().filter_map(|a| Name::new(a)).collect())]),
        Compute::Mul(a, b) | Compute::Outer(a, b) => ("mul", vec![a, b], vec![]),
        Compute::Position { axis } => ("position", vec![], vec![Attr::Axis(name(axis)?)]),
        Compute::Add(a, b) => ("add", vec![a, b], vec![]),
        Compute::Lookup { table, axis, ids } => ("lookup", vec![table, ids], vec![axis_of(axis)]),
        Compute::Update { table, axis, ids, value } => ("update", vec![table, ids, value], vec![axis_of(axis)]),
        Compute::Rename { until: Some(_), .. } | Compute::Rename { same: Some(_), .. } => return Err(NoInstruction::Condition),
        Compute::Window { .. } => return Err(NoInstruction::Window),
        Compute::Convert { input, .. } => ("convert", vec![input], vec![]),
        Compute::Rename { input, from, to, .. } => ("rename", vec![input], vec![Attr::Renaming { from: name(from)?, to: name(to)?, range: None }]),
        Compute::Unflatten { input, from, to } => {
            let sizes: Option<Vec<_>> = to.iter().map(|(a, n)| Some((Name::new(a)?, (*n)?))).collect();
            let (Some(from), Some(to)) = (Name::new(from), sizes) else { return Err(NoInstruction::Size) };
            ("unflatten", vec![input], vec![Attr::Unflatten { from, to }])
        }
        Compute::Flatten { input, from, to } => {
            let from = from.iter().map(|a| name(a)).collect::<Result<_, _>>()?;
            ("flatten", vec![input], vec![Attr::Flatten { from, to: name(to)? }])
        }
        Compute::Join { inputs, from, to } => {
            let from = from.iter().map(|a| name(a)).collect::<Result<_, _>>()?;
            ("join", inputs.iter().map(|x| x.as_str()).collect(), vec![Attr::Join { from, to: name(to)? }])
        }
        Compute::Op { def, inputs, attrs } => (def.name(), inputs.iter().map(|x| x.as_str()).collect(), attrs.clone()),
        Compute::Entry { input, axis, index } => ("select", vec![input], vec![axis_of(axis), Attr::Number(*index as u64)]),
        Compute::Cut { .. } => unreachable!("each part is an instruction of its own"),
        Compute::Repeat { .. } | Compute::Loop { .. } => return Err(NoInstruction::Layers),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::flat;
    use moonlet_logical::flat::Until;
    use test_case::test_case;

    fn one(a: &str) -> String {
        a.to_string()
    }

    #[test_case("x *[h] w", "matmul", &["x", "w"]; "product")]
    #[test_case("x * w", "mul", &["x", "w"]; "product of cells")]
    #[test_case("outer(w, u)", "mul", &["w", "u"]; "product of all cells")]
    #[test_case("outer(x, v)", "mul", &["x", "v"]; "product of all cells that match along an axis")]
    #[test_case("position(t)", "position", &[]; "the numbers of an axis")]
    #[test_case("x + w", "add", &["x", "w"]; "sum")]
    #[test_case("rename(x, h -> k)", "rename", &["x"]; "rename")]
    #[test_case("softmax(x, over=h)", "softmax", &["x"]; "a function")]
    #[test_case("x[t=i <- v]", "update", &["x", "i", "v"]; "entries that are written")]
    fn instructions(text: &str, name: &str, reads: &[&str]) {
        let f = flat(&format!("f(x : {{t:8, h:8}}, w : {{h}}, u : {{t}}, i : {{n:2}} i32, v : {{n, h}}):\n  return {text}\n"));
        let c = &f.functions[0].steps[0].compute;
        let (n, r, _) = instruction(c).unwrap();
        assert_eq!((n, &r[..]), (name, reads));
    }

    #[test]
    fn what_has_no_instruction() {
        let rename = |until: Option<Until>, same: Option<String>, to: &str| Compute::Rename { input: one("x"), from: one("h"), to: one(to), until, same };
        let all = [
            (rename(Some(Until::Axis(one("t"))), None, "k"), NoInstruction::Condition),
            (rename(None, Some(one("t")), "k"), NoInstruction::Condition),
            (rename(None, None, "not a name"), NoInstruction::Name),
            (Compute::Unflatten { input: one("x"), from: one("h"), to: vec![(one("a"), Some(2)), (one("b"), None)] }, NoInstruction::Size),
            (Compute::Flatten { input: one("x"), from: vec![one("t"), one("not a name")], to: one("k") }, NoInstruction::Name),
            (Compute::Window { input: one("x"), from: one("h"), to: one("k"), by: (one("a"), 2), reach: Default::default() }, NoInstruction::Window),
            (Compute::Repeat { function: one("g"), axis: one("l"), first: one("x"), args: vec![] }, NoInstruction::Layers),
        ];
        for (c, want) in all {
            assert_eq!(instruction(&c).unwrap_err(), want, "{c:?}");
        }
    }
}
