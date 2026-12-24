//! Numbers that say where cells go, and compute nothing.
//!
//! If the head of the model says another order for the axes of a result, its cells are looked up in an axis with one entry. The numbers for
//! that are divided as these cells are, and not as the placement divides other values. Here `chip: h` divides `x`, but `y` is whole:
//!
//! ```text
//! y_position : {h:4} i32 ^
//!     position axis=h
//! ```
//!
//! With a piece of the numbers a device would look up a piece of `y`, and the others would have to be gathered once more. For the same reason
//! all that a device has of a value is moved, also if a line of the placement says that others read only a piece ([`Work::pieces`]). What is
//! returned as it is does not lose cells either.

use super::Work;
use crate::plan::table::ValueId;
use moonlet_logical::flat::{Compute, FlatFunction, Step};

impl Work<'_> {
    /// The cells that are moved, if this step makes numbers for that and nothing else.
    pub(super) fn moved(&self, s: &Step) -> Option<ValueId> {
        self.known.get(table(self.function, s)?).copied().flatten()
    }
    /// Is what this step makes only there to be moved?
    pub(super) fn moves(&self, s: &Step) -> bool {
        let made = &s.outputs[0].name;
        matches!(s.compute, Compute::Outer(..)) && only_reader(self.function, made).and_then(|r| of_one(self.function, r)) == Some(made)
    }
}

/// The table with one entry in which the numbers of this step are looked up.
fn table<'a>(f: &'a FlatFunction, s: &'a Step) -> Option<&'a str> {
    if !matches!(s.compute, Compute::Position { .. }) {
        return None;
    }
    let mut numbers = &s.outputs[0].name;
    loop {
        let only = only_reader(f, numbers)?;
        match &only.compute {
            Compute::Lookup { ids, .. } if ids == numbers => return of_one(f, only),
            Compute::Outer(..) => numbers = &only.outputs[0].name,
            Compute::Op { def, .. } if def.name() == "scale" => numbers = &only.outputs[0].name,
            _ => return None,
        }
    }
}

fn only_reader<'a>(f: &'a FlatFunction, value: &str) -> Option<&'a Step> {
    let mut readers = f.steps.iter().filter(|s| s.compute.reads().contains(&value));
    readers.next().filter(|_| readers.next().is_none())
}

/// The table of a lookup in an axis with one entry.
fn of_one<'a>(f: &'a FlatFunction, s: &'a Step) -> Option<&'a str> {
    let Compute::Lookup { table, axis, .. } = &s.compute else { return None };
    let mut values = f.inputs.iter().map(|i| &i.value).chain(f.steps.iter().flat_map(|s| &s.outputs));
    values.find(|v| v.name == *table)?.axes.iter().any(|(a, n)| a == axis && *n == Some(1)).then_some(table)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, divided, flat, value};
    use crate::plan::table::FunctionId;
    use test_case::test_case;

    #[test_case("x[one=position(k) * 0]" => Some("x".into()); "one axis")]
    #[test_case("x[one=outer(position(k) * 0, position(t))]" => Some("x".into()); "one of two axes")]
    #[test_case("x[t=position(k) * 0]" => None; "an axis with several entries")]
    #[test_case("x[one=position(k) * 0 + 0]" => None; "another computation")]
    #[test_case("position(k)" => None; "nothing is looked up")]
    #[test_case("both(x, position(k))" => None; "two readers")]
    fn what_is_moved(text: &str) -> Option<String> {
        let both = if text.contains("both") { "both(x, k):\n  return outer(x[one=k], convert(k, to=f32))\n" } else { "" };
        let f = &flat(&format!("dim k:3\n{both}f(x : {{one:1, t:4}}):\n  return {text}\n")).functions[0];
        let first = f.steps.iter().find(|s| matches!(&s.compute, Compute::Position { axis } if axis == "k")).unwrap();
        table(f, first).map(String::from)
    }

    /// Over how many levels the numbers of `h` are divided, and `y`: the numbers follow the cells, whatever the placement says about `h`.
    #[test_case("chip: h", "silu(x)" => (1, 1); "as the placement says")]
    #[test_case("chip: h", "softmax(x, over=h)" => (0, 0); "gathered before")]
    #[test_case("chip: x.h", "silu(x)" => (1, 1); "only in an input")]
    fn numbers_follow_the_cells(line: &str, y: &str) -> (usize, usize) {
        let d = divided(&context(1, 2, &format!("  {line}")), &format!("f(x : {{t:4, h:4, j:2}}) -> {{h, t, j}}:\n  y = {y}\n  z = exp(y)\n  return z\n"));
        let digits = |name: &str| d.bodies[FunctionId::FIRST].values[value(&d, name)].shape.axes.iter().find(|x| d.plan.axes[x.axis].name.as_str() == "h").unwrap().digits.len();
        (digits("z_position_2"), digits("z_table"))
    }

    /// `y` is whole after the softmax. Whoever reads it is to have a piece of `t`, but the result is not gathered from such pieces.
    #[test]
    fn all_that_a_device_has_is_moved() {
        let d = divided(&context(1, 2, "  chip: h\n  y → chip: t"), "f(x : {t:4, h:4}) -> {h, t}, {t, h}:\n  y = softmax(x, over=h)\n  z = exp(y)\n  return y, z\n");
        let whole = |name: &str| d.bodies[FunctionId::FIRST].values[value(&d, name)].shape.divided().next().is_none();
        assert!(whole("y") && whole("y_table"));
        assert!(d.to_string().contains("exp y_2[t/chip, h]"), "{d}");
    }
}
