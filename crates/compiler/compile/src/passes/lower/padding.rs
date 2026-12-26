use crate::plan::Plan;
use crate::plan::shape::Shape;
use crate::plan::table::AxisId;
use moonlet::{Attr, Size, Type};

pub(super) struct Padding {
    pub(super) attrs: Vec<Attr>,
    /// What the name of the result ends with, such as `pad1`.
    pub(super) suffix: String,
    pub(super) ty: Type,
}

impl Plan {
    /// The `pad` instructions from one shape to the other, one for each axis. The last one makes `<value>.<suffix>`.
    pub(super) fn paddings(&self, from: &Shape, to: &Shape, suffix: &str) -> Vec<Padding> {
        let steps = from.paddings(to);
        let last = steps.len();
        let one = |(k, (a, shape)): (usize, (AxisId, Shape))| {
            let ty = self.shape_type(&shape);
            let sizes = ty.axes.iter().find(|x| x.name == self.axes[a].name).map(|x| x.size);
            let resize = match sizes {
                Some(Size::Padded { actual, to }) => Attr::Resize { from: actual, to },
                Some(Size::PaddedUpTo { max, parts }) => Attr::ResizeUpTo { max, parts },
                _ => unreachable!("the axis is padded now"),
            };
            let attrs = vec![Attr::Axis(self.axes[a].name.clone()), resize];
            Padding { attrs, suffix: if k + 1 == last { suffix.to_string() } else { format!("{suffix}_{}", k + 1) }, ty }
        };
        steps.into_iter().enumerate().map(one).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, extent, plan, shape};

    /// Only the last step has the name of the padded value.
    #[test]
    fn names_of_the_steps() {
        let p = plan(&context(2, 4, "  chip: h\n  node: t"), "dim t: ..9\nf(x : {t, h:7}):\n  return x\n");
        let whole = shape(vec![extent(&p, "t", &[], None), extent(&p, "h", &[], None)]);
        let to = shape(vec![extent(&p, "t", &[0], Some(2)), extent(&p, "h", &[1], Some(8))]);
        let all = p.paddings(&whole, &to, "pad1");
        assert_eq!(all.iter().map(|x| x.suffix.as_str()).collect::<Vec<_>>(), ["pad1_1", "pad1"]);
        // up to a multiple if the size is known only when the program starts
        assert_eq!((&all[0].attrs[1], &all[1].attrs[1]), (&Attr::ResizeUpTo { max: 9, parts: 2 }, &Attr::Resize { from: 7, to: 8 }));
        assert_eq!(all[1].ty, p.shape_type(&to));
        assert!(p.paddings(&whole, &whole, "pad1").is_empty());
    }
}
