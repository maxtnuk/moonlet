//! Padding as instructions: one for each axis.

use super::names::PADDED;
use crate::passes::divided::Shape;
use crate::placement::plan::Plan;
use crate::table::AxisId;
use moonlet::{Attr, Size, Type};

/// One axis that gets padding.
pub(super) struct Padding {
    pub(super) attrs: Vec<Attr>,
    /// Of the name of the result.
    pub(super) suffix: String,
    pub(super) ty: Type,
}

/// What leads from a value to its padded copy, which has the name `<value>.<suffix>`: one instruction for each axis.
pub(super) fn paddings(plan: &Plan, from: &Shape, to: &Shape, suffix: &str) -> Vec<Padding> {
    let steps = from.paddings(to);
    let last = steps.len();
    let one = |(k, (a, shape)): (usize, (AxisId, Shape))| {
        let ty = plan.shape_type(&shape);
        let sizes = ty.axes.iter().find(|x| x.name == plan.axes[a].name).map(|x| x.size);
        let (resize, value) = match sizes {
            Some(Size::Padded { actual, to, value }) => (Attr::Resize { from: actual, to }, value),
            Some(Size::PaddedUpTo { max, parts, value }) => (Attr::ResizeUpTo { max, parts }, value),
            _ => unreachable!("the axis is padded now"),
        };
        let attrs = vec![Attr::Axis(plan.axes[a].name.clone()), resize, Attr::Number(value)];
        let between = if suffix == PADDED { format!("{suffix}{}", k + 1) } else { format!("{suffix}_{}", k + 1) };
        Padding { attrs, suffix: if k + 1 == last { suffix.to_string() } else { between }, ty }
    };
    steps.into_iter().enumerate().map(one).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{context, extent, plan, shape};
    use test_case::test_case;

    /// Only the last step has the name of the padded value.
    #[test_case(PADDED, &["pd1", "pd"]; "an input")]
    #[test_case("pad1", &["pad1_1", "pad1"]; "a copy")]
    fn names_of_the_steps(suffix: &str, want: &[&str]) {
        let p = plan(&context(2, 4, "  chip: h\n  node: t"), "dim t: ..9\nf(x : {t, h:7}):\n  return x\n");
        let whole = shape(vec![extent(&p, "t", &[], None), extent(&p, "h", &[], None)]);
        let to = shape(vec![extent(&p, "t", &[0], Some((2, true))), extent(&p, "h", &[1], Some((8, true)))]);
        let all = paddings(&p, &whole, &to, suffix);
        assert_eq!(all.iter().map(|x| x.suffix.as_str()).collect::<Vec<_>>(), want);
        // up to a multiple if the size is known only when the program starts
        assert_eq!((&all[0].attrs[1], &all[1].attrs[1]), (&Attr::ResizeUpTo { max: 9, parts: 2 }, &Attr::Resize { from: 7, to: 8 }));
        assert_eq!(all[1].ty, p.shape_type(&to));
        assert!(paddings(&p, &whole, &whole, suffix).is_empty());
    }
}
