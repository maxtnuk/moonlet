//! What a device has of a value, and the same as a type of the IR.

use crate::plan::{Division, Plan};
use crate::plan::table::{AxisId, DigitId, LevelId};
use moonlet::verify::{State, Stored};
use moonlet::{dtype::Elem, Axis, Mark, MarkKind, Name, Operand, OperandAxis, Placement as Tail, Size, Type, ValueName};

/// What a device has of a value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Shape {
    pub(crate) axes: Vec<Extent>,
    /// Digits over which it is a partial sum.
    pub(crate) partial: Vec<DigitId>,
    pub(crate) elem: Elem,
}

/// An axis of a value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Extent {
    pub(crate) axis: AxisId,
    /// The digits that divide it, the one that counts most first.
    pub(crate) digits: Vec<DigitId>,
    /// As in [`Division::padded`](crate::plan::Division::padded).
    pub(crate) padded: Option<usize>,
}

impl Shape {
    pub(crate) fn axis(&self, a: AxisId) -> Option<&Extent> {
        self.axes.iter().find(|x| x.axis == a)
    }

    /// The values of all entries of an axis as one, with this axis in front.
    pub(crate) fn along(mut self, axis: AxisId) -> Shape {
        self.axes.insert(0, Extent { axis, digits: vec![], padded: None });
        self
    }

    /// The axes that a device has only a piece of.
    pub(crate) fn divided(&self) -> impl Iterator<Item = &Extent> {
        self.axes.iter().filter(|x| !x.digits.is_empty())
    }

    /// The same without padding. Axes that had some are whole.
    pub(crate) fn unpadded(&self) -> Shape {
        let axis = |x: &Extent| if x.padded.is_some() { Extent { axis: x.axis, digits: vec![], padded: None } } else { x.clone() };
        Shape { axes: self.axes.iter().map(axis).collect(), partial: self.partial.clone(), elem: self.elem.clone() }
    }

    /// The axes to pad, one after the other, to get from this to `to`; and what a device has after each. Only the last
    /// step takes the pieces.
    pub(crate) fn paddings(&self, to: &Shape) -> Vec<(AxisId, Shape)> {
        let mut now = self.clone();
        let mut all = vec![];
        for (k, x) in to.axes.iter().enumerate().filter(|(k, x)| x.padded.is_some() && self.axes[*k].padded.is_none()) {
            now.axes[k] = Extent { digits: vec![], ..x.clone() };
            all.push((x.axis, now.clone()));
        }
        all.last_mut().into_iter().for_each(|(_, s)| *s = to.clone());
        all
    }

}

impl Plan {
    /// The type of the system IR.
    pub(crate) fn shape_type(&self, s: &Shape) -> Type {
        let axis = |x: &Extent| {
            let a = &self.axes[x.axis];
            Axis { name: a.name.clone(), size: a.size_with(x.padded), split: self.names(&x.digits) }
        };
        let split: Vec<DigitId> = s.axes.iter().flat_map(|x| x.digits.iter().copied()).collect();
        let placement = if split.is_empty() && s.partial.is_empty() {
            Tail::Full
        } else {
            let kind = |d: &DigitId| if s.partial.contains(d) { MarkKind::Partial } else { MarkKind::Replicated };
            let marks = self.digits.ids().filter(|d| !split.contains(d));
            Tail::Marks(marks.map(|d| Mark { kind: kind(&d), digit: self.names(&[d]).remove(0) }).collect())
        };
        Type { axes: s.axes.iter().map(axis).collect(), elem: s.elem.clone(), placement, owner: vec![], memory: None }
    }

    /// The other way round. `None` if it has an axis, a digit or a size that the plan does not know. `said` is the element type in the model, for instructions that take it from there.
    pub(crate) fn shape_of(&self, s: &State, said: &Elem) -> Option<Shape> {
        let digit = |d: &moonlet::Digit| self.digits.ids().find(|i| self.names(&[*i])[0] == *d);
        let digits = |all: &[moonlet::Digit]| all.iter().map(digit).collect::<Option<Vec<_>>>();
        let axis = |a: &Axis| {
            let id = self.axes.ids().find(|i| self.axes[*i].name == a.name)?;
            let (size, padded) = match a.size {
                Size::Padded { actual, to, .. } => (Some(actual), Some(to)),
                Size::Exact(n) => (Some(n), None),
                Size::UpTo(max) => (Some(max), None),
                Size::PaddedUpTo { max, parts, .. } => (Some(max), Some(parts)),
                Size::Unknown => (None, None),
            };
            (size == self.axes[id].size && a.size.bound().is_some() == self.axes[id].bounded).then_some(Extent { axis: id, digits: digits(&a.split)?, padded })
        };
        let elem = if let Stored::As(elem) = &s.elem { elem.clone() } else { said.clone() };
        let mut partial = digits(&s.partial)?;
        partial.sort();
        s.owner.is_empty().then_some(Shape { axes: s.axes.iter().map(axis).collect::<Option<_>>()?, partial, elem })
    }

    /// An operand that is read as `s` says.
    pub(crate) fn operand(&self, name: &Name, s: &Shape) -> Operand {
        let axes = s.axes.iter().map(|x| OperandAxis { name: self.axes[x.axis].name.clone(), split: self.names(&x.digits) });
        Operand { value: local(name), axes: axes.collect() }
    }
}

impl Extent {
    /// An axis that is divided like this, or not at all.
    pub(crate) fn of(axis: AxisId, how: Option<&Division>) -> Extent {
        how.map_or(Extent { axis, digits: vec![], padded: None }, |d| Extent { axis, digits: d.digits.clone(), padded: d.padded })
    }
}

/// The name of a value that belongs to no layer.
pub(crate) fn local(name: &Name) -> ValueName {
    ValueName { base: name.clone(), layer: None, suffix: vec![] }
}

impl Plan {
    /// What a line of the placement makes of this: nothing stays divided over `levels`, or over any level, but for the new pieces. If only
    /// the parts that count least go away, the padding is as before, so that nobody else has to be asked.
    pub(crate) fn changed(&self, had: &Shape, levels: Option<&[LevelId]>, to: Option<&(AxisId, Vec<DigitId>)>) -> Shape {
        let stays = |d: &DigitId| levels.is_some_and(|l| !l.contains(&self.digits[*d].level));
        let axis = |x: &Extent| {
            let mut digits: Vec<_> = x.digits.iter().copied().filter(|d| stays(d)).collect();
            if let Some((_, more)) = to.filter(|(a, _)| *a == x.axis) {
                digits.extend(more);
                // the outer level counts most, unless the axis has this division already
                digits.sort();
                if x.digits.len() == digits.len() && digits.iter().all(|d| x.digits.contains(d)) {
                    return x.clone();
                }
            }
            let padded = if !digits.is_empty() && x.digits.starts_with(&digits) { x.padded } else { self.padding(x, &digits) };
            Extent { axis: x.axis, padded, digits }
        };
        Shape { axes: had.axes.iter().map(axis).collect(), ..had.clone() }
    }

    /// As in [`Extent::padded`], for these pieces.
    fn padding(&self, x: &Extent, digits: &[DigitId]) -> Option<usize> {
        let (a, pieces) = (&self.axes[x.axis], self.pieces(digits));
        if a.bounded {
            return (pieces > 1).then_some(pieces);
        }
        a.size.filter(|n| !n.is_multiple_of(pieces)).map(|n| n.next_multiple_of(pieces))
    }

    /// What a device has after gathering and before it takes its new pieces. If only the parts that count least go away, the others can
    /// stay; an axis that changes in another way is gathered as a whole.
    pub(crate) fn joined(&self, had: &Shape, to: &Shape) -> Shape {
        let axis = |(x, y): (&Extent, &Extent)| match () {
            _ if x == y => x.clone(),
            _ if x.digits.starts_with(&y.digits) => y.clone(),
            _ => Extent { axis: x.axis, digits: vec![], padded: None },
        };
        Shape { axes: had.axes.iter().zip(&to.axes).map(axis).collect(), ..had.clone() }
    }
}

impl Shape {
    /// This, but an axis that needs no padding is as in `had`: a device that has all of it reads its piece.
    pub(crate) fn without_cuts(&self, had: &Shape) -> Shape {
        let axis = |(y, x): (&Extent, &Extent)| if y.padded.is_none() { x.clone() } else { y.clone() };
        Shape { axes: self.axes.iter().zip(&had.axes).map(axis).collect(), ..self.clone() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, extent, plan, shape};
    use crate::plan::table::Id;
    use test_case::test_case;

    fn over_chips() -> Plan {
        plan(&context(2, 4, "  chip: h\n  node: t"), "f(x : {t:8, h:7, k:3}):\n  return x\n")
    }

    /// One axis after the other, and only the last step takes the pieces.
    #[test]
    fn padding_of_two_axes() {
        let p = over_chips();
        let whole = shape(vec![extent(&p, "h", &[], None), extent(&p, "t", &[], None), extent(&p, "k", &[], None)]);
        let to = shape(vec![extent(&p, "h", &[1], Some(8)), extent(&p, "t", &[], None), extent(&p, "k", &[0], Some(4))]);
        let steps = whole.paddings(&to);
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].1, shape(vec![extent(&p, "h", &[], Some(8)), extent(&p, "t", &[], None), extent(&p, "k", &[], None)]));
        assert_eq!(steps[1].1, to);
        assert_eq!(to.unpadded(), whole);
        assert!(to.paddings(&to).is_empty());
    }

    #[test]
    fn types_and_back() {
        let p = over_chips();
        let s = Shape { partial: vec![DigitId::new(0)], ..shape(vec![extent(&p, "t", &[], None), extent(&p, "h", &[1], Some(8))]) };
        let ty = p.shape_type(&s);
        assert_eq!(ty.to_string(), "{t:8, h:7▹8/chip} f32 +node");
        assert_eq!(p.shape_of(&State::of(&ty), &s.elem), Some(s.clone()));
        // an axis that the plan does not know, and a size that is not that of the plan
        let mut other = State::of(&ty);
        other.axes[0].size = Size::Exact(9);
        assert_eq!(p.shape_of(&other, &s.elem), None);
        other.axes[0].name = Name::new("new").unwrap();
        assert_eq!(p.shape_of(&other, &s.elem), None);
    }

    type Axes<'a> = &'a [(&'a str, &'a [usize], Option<usize>)];

    /// What a device has of `x` after the line, and what it gathers for that. `node` is digit 0 and `chip` is digit 1.
    #[test_case("x → whole", &[("t", &[0, 1], None), ("h", &[], None)], &[("t", &[], None), ("h", &[], None)], &[("t", &[], None), ("h", &[], None)]; "all levels")]
    #[test_case("x → chip: h", &[("t", &[0, 1], None), ("h", &[], None)], &[("t", &[0], None), ("h", &[1], None)], &[("t", &[0], None), ("h", &[], None)]; "the outer level stays")]
    #[test_case("x → node: h", &[("t", &[0, 1], None), ("h", &[], None)], &[("t", &[1], None), ("h", &[0], None)], &[("t", &[], None), ("h", &[], None)]; "the inner level stays, but its pieces are other ones")]
    #[test_case("x → chip: h", &[("t", &[1], None), ("h", &[0], None)], &[("t", &[], None), ("h", &[0, 1], None)], &[("t", &[], None), ("h", &[], None)]; "smaller pieces")]
    #[test_case("x → node: h", &[("t", &[0], None), ("h", &[1], None)], &[("t", &[], None), ("h", &[0, 1], None)], &[("t", &[], None), ("h", &[], None)]; "the outer level counts most")]
    #[test_case("x → chip: t", &[("t", &[1, 0], None), ("h", &[], None)], &[("t", &[1, 0], None), ("h", &[], None)], &[("t", &[1, 0], None), ("h", &[], None)]; "an order that stays")]
    #[test_case("x → chip: p", &[("t", &[1], None), ("p", &[], None)], &[("t", &[], None), ("p", &[1], Some(8))], &[("t", &[], None), ("p", &[], None)]; "new padding")]
    #[test_case("x → chip: h", &[("p", &[0, 1], Some(8)), ("h", &[], None)], &[("p", &[0], Some(8)), ("h", &[1], None)], &[("p", &[0], Some(8)), ("h", &[], None)]; "the padding stays")]
    #[test_case("x → node: h", &[("p", &[0, 1], Some(8)), ("h", &[], None)], &[("p", &[1], Some(8)), ("h", &[0], None)], &[("p", &[], None), ("h", &[], None)]; "the padding of other pieces")]
    #[test_case("x → chip: whole", &[("u", &[0, 1], Some(8)), ("h", &[], None)], &[("u", &[0], Some(8)), ("h", &[], None)], &[("u", &[0], Some(8)), ("h", &[], None)]; "whole over the inner level, with an upper bound")]
    #[test_case("x → chip: whole", &[("t", &[1], None), ("h", &[0], None)], &[("t", &[], None), ("h", &[0], None)], &[("t", &[], None), ("h", &[0], None)]; "whole over a level, and another axis stays")]
    #[test_case("x → node: whole", &[("t", &[0, 1], None), ("h", &[], None)], &[("t", &[1], None), ("h", &[], None)], &[("t", &[], None), ("h", &[], None)]; "whole over the outer level")]
    #[test_case("x → node,chip: whole", &[("t", &[0], None), ("h", &[1], None)], &[("t", &[], None), ("h", &[], None)], &[("t", &[], None), ("h", &[], None)]; "whole over all levels by name")]
    #[test_case("x → chip: h", &[("u", &[1], Some(4)), ("h", &[], None)], &[("u", &[], None), ("h", &[1], None)], &[("u", &[], None), ("h", &[], None)]; "an upper bound")]
    #[test_case("x → chip: u", &[("t", &[], None), ("u", &[], None)], &[("t", &[], None), ("u", &[1], Some(4))], &[("t", &[], None), ("u", &[], None)]; "an upper bound is always padded")]
    fn what_a_line_makes(line: &str, had: Axes, to: Axes, joined: Axes) {
        let cx = context(2, 4, &format!("  {line}"));
        let p = plan(&cx, "dim u: ..7\nf(x : {t:8, h:8, p:5, u}):\n  return silu(x)\n");
        let of = |axes: Axes| shape(axes.iter().map(|(a, d, n)| extent(&p, a, d, *n)).collect());
        assert_eq!(p.changed(&of(had), p.changes[0].levels.as_deref(), p.changes[0].to.as_ref()), of(to));
        assert_eq!(p.joined(&of(had), &of(to)), of(joined));
    }
}
