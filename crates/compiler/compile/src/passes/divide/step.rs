//! The instruction that a computation of the model is.

use super::compute::Call;
use super::padding::Meaning;
use super::{Divider, Res, Work};
use crate::passes::divided::Extent;
use crate::table::ValueId;
use moonlet::{Attr, Decimal, Name};
use moonlet_logical::flat::{self, Compute};
use thiserror::Error;

/// The name of an instruction, the values that it reads, and its attributes.
type Instruction<'a> = (&'a str, Vec<&'a str>, Vec<Attr>);

/// A computation that no instruction does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
enum NoInstruction {
    #[error("a rename with a condition. The IR has no rule for what a device needs of it")]
    Condition,
    #[error("the name of an axis")]
    Name,
    #[error("an axis whose size is not a number is taken apart")]
    Size,
    #[error("writing entries of a table. The IR has no instruction for it")]
    Update,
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
            Compute::Repeat { function, axis, first, args } if !repeated => return self.repeat(w, s, function, axis, first, args),
            Compute::Entry { input, axis, index } if w.stacks.contains_key(input.as_str()) || w.known.get(input.as_str()) == Some(&None) => return self.entry(w, s, input, axis, *index),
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
        self.compute(w, Call { step: s, name, reads, attrs, meaning: meaning(&s.compute), part_of: None }).map(|_| ())
    }

    fn unsupported(&mut self, w: &Work<'a>, s: &flat::Step, what: &str) -> Res<()> {
        self.fail(w.site, format!("not supported yet: {}: {what}, in '{s}'", w.function.name), "")
    }

    /// A type with one scale for all cells needs all of them to choose it.
    fn shared_scale(&mut self, w: &Work<'a>, s: &flat::Step, reads: &[ValueId]) -> Res<()> {
        let Compute::Convert { to, .. } = &s.compute else { return Ok(()) };
        let axes: Vec<Extent> = w.body.values[reads[0]].shape.divided().cloned().collect();
        if !to.dtype.whole_scale() || axes.is_empty() {
            return Ok(());
        }
        let message = format!("{}: all cells of {to} share a scale, but every device has only a piece of the value and would choose its own, in '{s}'", w.function.name);
        Err(self.mistake(w.site, message, "divide another axis, or convert to another element type", &axes))
    }
}

fn meaning(c: &Compute) -> Meaning {
    match c {
        Compute::Contract { .. } | Compute::Mul(..) => Meaning::Product,
        Compute::Add(..) => Meaning::Sum,
        Compute::Convert { .. } | Compute::Rename { .. } | Compute::Unflatten { .. } | Compute::Flatten { .. } | Compute::Lookup { .. } => Meaning::Moved,
        _ => Meaning::Any,
    }
}

/// The one table of what the symbols and functions of the logical file are in the IR.
fn instruction(c: &Compute) -> Result<Instruction<'_>, NoInstruction> {
    let axis_of = |a: &str| Attr::Axis(Name::new(a).expect("axes of the plan have good names"));
    let name = |a: &str| Name::new(a).ok_or(NoInstruction::Name);
    Ok(match c {
        Compute::Contract { left, right, over } => ("matmul", vec![left, right], vec![Attr::Axes(over.iter().filter_map(|a| Name::new(a)).collect())]),
        Compute::Mul(a, b) => ("mul", vec![a, b], vec![]),
        Compute::Add(a, b) => ("add", vec![a, b], vec![]),
        Compute::Lookup { table, axis, ids } => ("lookup", vec![table, ids], vec![axis_of(axis)]),
        Compute::Rename { until: Some(_), .. } | Compute::Rename { same: Some(_), .. } => return Err(NoInstruction::Condition),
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
        Compute::Op { name, input, axis, new_axis, decimal } => {
            let new = new_axis.iter().filter_map(|(n, size)| Some(Attr::NewAxis { name: Name::new(n)?, size: *size }));
            let decimal = decimal.iter().map(|(_, n)| Attr::Decimal(Decimal::new(n.get()).expect("both crates take the same numbers")));
            (name, vec![input], axis.iter().map(|a| axis_of(a)).chain(new).chain(decimal).collect())
        }
        Compute::Update { .. } => return Err(NoInstruction::Update),
        Compute::Entry { input, axis, index } => ("select", vec![input], vec![axis_of(axis), Attr::Number(*index as u64)]),
        Compute::Repeat { .. } => return Err(NoInstruction::Layers),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::flat;
    use moonlet_logical::flat::Until;
    use test_case::test_case;

    fn one(a: &str) -> String {
        a.to_string()
    }

    #[test_case("x *[h] w", "matmul", &["x", "w"], Meaning::Product; "product")]
    #[test_case("x * w", "mul", &["x", "w"], Meaning::Product; "product of cells")]
    #[test_case("x + w", "add", &["x", "w"], Meaning::Sum; "sum")]
    #[test_case("rename(x, h -> k)", "rename", &["x"], Meaning::Moved; "rename")]
    #[test_case("softmax(x, over=h)", "softmax", &["x"], Meaning::Any; "a function")]
    fn instructions(text: &str, name: &str, reads: &[&str], means: Meaning) {
        let f = flat(&format!("f(x : {{t:8, h:8}}, w : {{h}}):\n  return {text}\n"));
        let c = &f.functions[0].steps[0].compute;
        let (n, r, _) = instruction(c).unwrap();
        assert_eq!((n, &r[..], meaning(c)), (name, reads, means));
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
            (Compute::Update { table: one("x"), axis: one("h"), ids: one("i"), value: one("v") }, NoInstruction::Update),
            (Compute::Repeat { function: one("g"), axis: one("l"), first: one("x"), args: vec![] }, NoInstruction::Layers),
        ];
        for (c, want) in all {
            assert_eq!(instruction(&c).unwrap_err(), want, "{c:?}");
        }
    }
}
