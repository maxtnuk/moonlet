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
