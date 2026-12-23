//! The instruction that a computation of the model is.

use super::padding::Meaning;
use super::{Divider, Res, Work};
use crate::passes::divided::Extent;
use crate::table::ValueId;
use moonlet::{Attr, Decimal, Name};
use moonlet_logical::flat::{self, Compute};

impl<'a> Divider<'a> {
    pub(super) fn step(&mut self, w: &mut Work<'a>, s: &'a flat::Step, repeated: bool) -> Res<()> {
        let no = |what: &str| format!("not supported yet: {}: {what}, in '{s}'", w.function.name);
        if repeated && self.plan.layer(s).is_some() {
            return self.fail(w.site, no("divided layers inside of other layers"), "");
        }
        let axis_of = |a: &str| Attr::Axis(Name::new(a).expect("axes of the plan have good names"));
        let meaning = match &s.compute {
            Compute::Contract { .. } | Compute::Mul(..) => Meaning::Product,
            Compute::Add(..) => Meaning::Sum,
            Compute::Convert { .. } | Compute::Rename { .. } | Compute::Unflatten { .. } | Compute::Flatten { .. } | Compute::Lookup { .. } => Meaning::Moved,
            _ => Meaning::Any,
        };
        let (name, reads, attrs): (&str, Vec<&str>, Vec<Attr>) = match &s.compute {
            Compute::Contract { left, right, over } => ("matmul", vec![left, right], vec![Attr::Axes(over.iter().filter_map(|a| Name::new(a)).collect())]),
            Compute::Mul(a, b) => ("mul", vec![a, b], vec![]),
            Compute::Add(a, b) => ("add", vec![a, b], vec![]),
            Compute::Lookup { table, axis: a, ids } => ("lookup", vec![table, ids], vec![axis_of(a)]),
            Compute::Rename { until: Some(_), .. } | Compute::Rename { same: Some(_), .. } => {
                return self.fail(w.site, no("a rename with a condition. The IR has no rule for what a device needs of it"), "");
            }
            Compute::Convert { input, .. } => ("convert", vec![input], vec![]),
            Compute::Rename { input, from, to, .. } => {
                let (Some(from), Some(to)) = (Name::new(from), Name::new(to)) else { return self.fail(w.site, no("the name of an axis"), "") };
                ("rename", vec![input], vec![Attr::Renaming { from, to, range: None }])
            }
            Compute::Unflatten { input, from, to } => {
                let sizes: Option<Vec<_>> = to.iter().map(|(a, n)| Some((Name::new(a)?, (*n)?))).collect();
                let (Some(from), Some(to)) = (Name::new(from), sizes) else { return self.fail(w.site, no("an axis whose size is not a number is taken apart"), "") };
                ("unflatten", vec![input], vec![Attr::Unflatten { from, to }])
            }
            Compute::Flatten { input, from, to } => {
                let all: Option<Vec<_>> = from.iter().map(|a| Name::new(a)).collect();
                let (Some(from), Some(to)) = (all, Name::new(to)) else { return self.fail(w.site, no("the name of an axis"), "") };
                ("flatten", vec![input], vec![Attr::Flatten { from, to }])
            }
            Compute::Op { name, input, axis: a, new_axis, decimal } => {
                let new = new_axis.iter().filter_map(|(n, size)| Some(Attr::NewAxis { name: Name::new(n)?, size: *size }));
                let decimal = decimal.iter().map(|(_, n)| Attr::Decimal(Decimal::new(n.get()).expect("both crates take the same numbers")));
                (name, vec![input], a.iter().map(|a| axis_of(a)).chain(new).chain(decimal).collect())
            }
            Compute::Update { .. } => return self.fail(w.site, no("writing entries of a table. The IR has no instruction for it"), ""),
            Compute::Entry { input, axis, index } => {
                if w.stacks.contains_key(input.as_str()) || w.known.get(input.as_str()) == Some(&None) {
                    return self.entry(w, s, input, axis, *index);
                }
                ("select", vec![input], vec![axis_of(axis), Attr::Number(*index as u64)])
            }
            Compute::Repeat { .. } if repeated => return self.fail(w.site, no("layers inside of layers"), ""),
            Compute::Repeat { function, axis, first, args } => return self.repeat(w, s, function, axis, first, args),
        };
        let reads: Vec<Res<ValueId>> = reads.into_iter().map(|n| self.read(w, n)).collect();
        let reads: Vec<ValueId> = reads.into_iter().collect::<Res<_>>()?;
        if let Compute::Convert { to, .. } = &s.compute && to.dtype.whole_scale() {
            let axes: Vec<Extent> = w.body.values[reads[0]].shape.axes.iter().filter(|x| !x.digits.is_empty()).cloned().collect();
            if !axes.is_empty() {
                let message = format!("{}: all cells of {to} share a scale, but every device has only a piece of the value and would choose its own, in '{s}'", w.function.name);
                return self.fail_divided(w.site, message, "divide another axis, or convert to another element type", &axes);
            }
        }
        self.compute(w, s, name, reads, attrs, meaning, None).map(|_| ())
    }
}
