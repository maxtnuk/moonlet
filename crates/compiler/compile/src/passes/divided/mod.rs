//! The IR between the model and the system: the steps of the model, what every device has of each value, and why.

mod check;
mod show;

use crate::passes::links::Links;
use crate::placement::plan::Plan;
use crate::table::{AxisId, DigitId, FunctionId, Id, LevelId, Table, ValueId};
use moonlet::verify::{State, Stored};
use moonlet::{dtype::Elem, Axis, Mark, MarkKind, Name, Op, Operand, OperandAxis, Placement as Tail, Size, Type, ValueName};
use moonlet_logical::flat::{self, Flat, FlatFunction};

/// The function that is placed. Only it has layers, and values of its own devices.
pub(crate) const TOP: FunctionId = FunctionId::FIRST;

/// A model that is divided over the devices. The pass `divide` makes it, and `locate` and `loops` add to it.
///
/// [`Display`](std::fmt::Display) writes for every value what a device has of it, and which rule says so. Other crates can read it with
/// [`Divided::values`]; to change a program, work on [`crate::Flat`] or [`moonlet::System`].
#[derive(Debug, Clone, PartialEq)]
pub struct Divided {
    /// The program that it was made from.
    pub(crate) model: Flat,
    pub(crate) plan: Plan,
    pub(crate) links: Links,
    /// The same functions as in the plan. The inputs are the first values of each.
    pub(crate) bodies: Table<FunctionId, Body>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Body {
    pub(crate) values: Table<ValueId, Value>,
    pub(crate) steps: Vec<Step>,
    /// The step of the model that each step comes from, by its number in the function. See [`Divided::origin`].
    pub(crate) origins: Vec<usize>,
    pub(crate) returned: ValueId,
    /// The levels over which axes of the returned value are gathered at the end, in this order.
    pub(crate) gathered: Vec<(LevelId, AxisId)>,
    /// Axes of the returned value whose padding is removed after that.
    pub(crate) trimmed: Vec<AxisId>,
    /// What one group of devices gives to another one. Only in the function that is placed.
    pub(crate) sends: Vec<Send>,
}

/// A value, and two groups of devices that have different layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Send {
    pub(crate) value: ValueId,
    /// The value is a repeat, and this is the result of one of its layers. `None` for the last one.
    pub(crate) layer: Option<usize>,
    pub(crate) from: usize,
    pub(crate) to: usize,
}

/// The devices that have a value, if layers are divided. In a repeated function it says nothing: there they are those of the layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Place {
    /// Those with these layers. `None`: all devices.
    pub(crate) group: Option<usize>,
    pub(crate) why: Why,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Why {
    /// No layers are divided, or `locate` did not run yet.
    #[default]
    Open,
    /// It is part of this layer.
    Layer(usize),
    /// It is computed from this value, which only they have.
    Reads(ValueId),
    /// Only they read it.
    Readers,
    /// Several groups read it, or all devices do.
    Several,
    Unread,
    /// It is returned, and does not depend on any layer.
    Returned,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Value {
    pub(crate) name: Name,
    /// `pad1` if it is a copy of the value `name`, with padding; `ss` if it is a sum that `name` is computed from.
    pub(crate) suffix: Option<Name>,
    /// After partial sums are added up. If the placement pads an input, this is what a device has after that.
    pub(crate) shape: Shape,
    pub(crate) place: Place,
}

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
    pub(crate) padded: Option<Padded>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Padded {
    /// As in [`Division::padded`](crate::placement::plan::Division::padded).
    pub(crate) to: usize,
    /// Whether the added cells are known to be 0. The type of the IR says `{0}` also after instructions that may write
    /// something else there.
    pub(crate) zero: bool,
}

impl Body {
    /// Which of the first `inputs` values are read, by their number, in the order in which that happens.
    pub(crate) fn uses(&self, inputs: usize) -> Vec<usize> {
        let mut all: Vec<usize> = vec![];
        let read = self.steps.iter().flat_map(|s| match s {
            Step::Pad { from, .. } => vec![*from],
            Step::Compute { reads, .. } => reads.clone(),
            Step::Repeat { .. } => vec![],
        });
        for v in read.chain([self.returned]).map(|v| v.index()) {
            if v < inputs && !all.contains(&v) {
                all.push(v);
            }
        }
        all
    }
}

impl Shape {
    pub(crate) fn axis(&self, a: AxisId) -> Option<&Extent> {
        self.axes.iter().find(|x| x.axis == a)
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

    /// What is true of both. `None` if they differ in more than what is known about padding.
    pub(crate) fn common(&self, o: &Shape) -> Option<Shape> {
        let mut s = self.clone();
        for (x, y) in s.axes.iter_mut().zip(&o.axes) {
            if let (Some(p), Some(q)) = (&mut x.padded, y.padded) {
                p.zero &= q.zero;
            }
        }
        let size = |x: &Extent| x.padded.map(|p| p.to);
        let equal = |x: &Extent, y: &Extent| x.axis == y.axis && x.digits == y.digits && size(x) == size(y);
        let same = o.axes.len() == s.axes.len() && o.partial == s.partial && o.elem == s.elem && o.axes.iter().zip(&s.axes).all(|(x, y)| equal(x, y));
        same.then_some(s)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Step {
    /// Makes a copy with padding, of which a device takes its piece. It needs no communication.
    Pad { from: ValueId, makes: ValueId },
    Compute {
        /// The line of the system IR, with the names that the values have in this function.
        op: Op,
        /// The operands.
        reads: Vec<ValueId>,
        /// The results, and the digits over which each is a partial sum before it is reduced.
        makes: Vec<(ValueId, Vec<DigitId>)>,
        /// It is the first part of this instruction, which needs an axis whole that is divided.
        part_of: Option<Name>,
    },
    /// Every layer of `axis` calls the function with the result of the one before.
    Repeat { function: FunctionId, axis: AxisId, layers: usize, first: ValueId, others: Vec<Argument>,
        /// The inputs that a layer reads, by their number, in this order.
        uses: Vec<usize>, makes: ValueId,
        /// The loops that all layers are written as. Empty: one by one.
        loops: Vec<Run> },
}

/// Layers that follow each other on the same devices: one loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Run {
    pub(crate) first: usize,
    pub(crate) count: usize,
    pub(crate) group: Option<usize>,
    /// Among the loops of the program, from 1.
    pub(crate) number: usize,
}

/// What the layers read beyond the value that they pass on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Argument {
    /// All of them the same.
    Shared(ValueId),
    /// Each its own entry of an input.
    Entry(ValueId),
}

impl Argument {
    pub(crate) fn value(self) -> ValueId {
        match self {
            Argument::Shared(v) | Argument::Entry(v) => v,
        }
    }
}

impl Step {
    /// The results, which are made together and by the same devices.
    pub(crate) fn makes(&self) -> Vec<ValueId> {
        match self {
            Step::Pad { makes, .. } | Step::Repeat { makes, .. } => vec![*makes],
            Step::Compute { makes, .. } => makes.iter().map(|(v, _)| *v).collect(),
        }
    }
}

impl Divided {
    /// The placement that it follows.
    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// The values of a function, inputs first, and what a device has of each. Names in it are those of the logical IR. If layers
    /// are divided, the types of the function that is placed say which devices have a value. An input with an entry for each layer is
    /// where they are, and the values of a repeated function are where the layer is; the types do not say that.
    pub fn values(&self, function: &str) -> Option<Vec<(&str, Type)>> {
        let f = self.plan.functions.ids().find(|f| self.plan.functions[*f].name == function)?;
        Some(self.bodies[f].values.iter().map(|v| (v.name.as_str(), self.type_of(v))).collect())
    }

    fn type_of(&self, v: &Value) -> Type {
        Type { owner: self.plan.owner(v.place.group), ..self.plan.shape_type(&v.shape) }
    }

    /// The function of the model that a body was made from.
    pub(crate) fn function(&self, f: FunctionId) -> &FlatFunction {
        let name = &self.plan.functions[f].name;
        self.model.functions.iter().find(|m| m.name == *name).expect("the plan has functions of this program")
    }

    /// The computation of the model that a step comes from. Padding comes from the one that needs it.
    pub(crate) fn origin(&self, f: FunctionId, step: usize) -> &flat::Step {
        &self.function(f).steps[self.bodies[f].origins[step]]
    }

    /// The layer that a step belongs to, see [`Plan::layer`]. Padding belongs to none: steps of other
    /// layers can read it too.
    pub(crate) fn layer(&self, f: FunctionId, step: usize) -> Option<usize> {
        if let Step::Pad { .. } = self.bodies[f].steps[step] {
            return None;
        }
        self.plan.layer(self.origin(f, step))
    }

    /// The group of devices for each layer of a repeat in the function that is placed.
    pub(crate) fn groups(&self, repeat: &Step) -> Vec<Option<usize>> {
        let Step::Repeat { axis, layers, makes, .. } = repeat else { return vec![] };
        let all = self.bodies[TOP].values[*makes].place.group;
        (0..*layers).map(|l| if self.plan.divides_layers(*axis) { self.plan.group(l) } else { all }).collect()
    }

    /// The group that loads an input, or its entry for a layer, which is where the layer is.
    pub(crate) fn loaded_by(&self, v: ValueId, layer: Option<usize>) -> Option<usize> {
        let divided = self.stack(v).is_some_and(|axis| self.plan.divides_layers(axis));
        layer.filter(|_| divided).map_or(self.bodies[TOP].values[v].place.group, |l| self.plan.group(l))
    }

    /// The axis of the layers, if each reads an entry of its own of this input.
    pub(crate) fn stack(&self, v: ValueId) -> Option<AxisId> {
        self.bodies[TOP].steps.iter().find_map(|s| match s {
            Step::Repeat { axis, others, .. } if others.contains(&Argument::Entry(v)) => Some(*axis),
            _ => None,
        })
    }

    /// The axis of layers, if they are divided and `v` has an entry for each.
    fn divided_entry(&self, s: &Step, v: ValueId) -> Option<&Name> {
        let Step::Repeat { axis, others, .. } = s else { return None };
        (self.plan.divides_layers(*axis) && others.contains(&Argument::Entry(v))).then(|| &self.plan.axes[*axis].name)
    }
}

impl Plan {
    /// The type of the system IR.
    pub(crate) fn shape_type(&self, s: &Shape) -> Type {
        let axis = |x: &Extent| {
            let a = &self.axes[x.axis];
            Axis { name: a.name.clone(), size: a.size_with(x.padded.map(|p| p.to)), split: self.names(&x.digits) }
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

    /// The other way round. `None` if it has an axis, a digit or a size that the plan does not know. A type does not say what is in
    /// padded cells, so they are not known to be 0. `said` is the element type in the model, for instructions that take it from there.
    pub(crate) fn shape_of(&self, s: &State, said: &Elem) -> Option<Shape> {
        let digit = |d: &moonlet::Digit| self.digits.ids().find(|i| self.names(&[*i])[0] == *d);
        let digits = |all: &[moonlet::Digit]| all.iter().map(digit).collect::<Option<Vec<_>>>();
        let axis = |a: &Axis| {
            let id = self.axes.ids().find(|i| self.axes[*i].name == a.name)?;
            let (size, padded) = match a.size {
                Size::Padded { actual, to, .. } => (Some(actual), Some(Padded { to, zero: false })),
                Size::Exact(n) => (Some(n), None),
                Size::UpTo(max) => (Some(max), None),
                Size::PaddedUpTo { max, parts, .. } => (Some(max), Some(Padded { to: parts, zero: false })),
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

/// The name of a value that belongs to no layer.
pub(crate) fn local(name: &Name) -> ValueName {
    ValueName { base: name.clone(), layer: None, suffix: vec![] }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{context, extent, looped, plan, shape, value};

    fn over_chips() -> Plan {
        plan(&context(2, 4, "  chip: h\n  node: t"), "f(x : {t:8, h:7, k:3}):\n  return x\n")
    }

    /// One axis after the other, and only the last step takes the pieces.
    #[test]
    fn padding_of_two_axes() {
        let p = over_chips();
        let whole = shape(vec![extent(&p, "h", &[], None), extent(&p, "t", &[], None), extent(&p, "k", &[], None)]);
        let to = shape(vec![extent(&p, "h", &[1], Some((8, true))), extent(&p, "t", &[], None), extent(&p, "k", &[0], Some((4, true)))]);
        let steps = whole.paddings(&to);
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].1, shape(vec![extent(&p, "h", &[], Some((8, true))), extent(&p, "t", &[], None), extent(&p, "k", &[], None)]));
        assert_eq!(steps[1].1, to);
        assert_eq!(to.unpadded(), whole);
        assert!(to.paddings(&to).is_empty());
    }

    #[test]
    fn what_is_true_of_both() {
        let p = over_chips();
        let of = |to: usize, zero: bool| shape(vec![extent(&p, "h", &[1], Some((to, zero)))]);
        assert_eq!(of(8, true).common(&of(8, false)), Some(of(8, false)));
        assert_eq!(of(8, false).common(&of(8, true)), Some(of(8, false)));
        assert_eq!(of(8, true).common(&of(8, true)), Some(of(8, true)));
        // another size, another division, and more axes are not the same
        assert_eq!(of(8, true).common(&of(12, true)), None);
        assert_eq!(of(8, true).common(&shape(vec![extent(&p, "h", &[0], Some((8, true)))])), None);
        assert_eq!(of(8, true).common(&shape(vec![extent(&p, "h", &[1], Some((8, true))), extent(&p, "t", &[], None)])), None);
        assert_eq!(of(8, true).common(&Shape { partial: vec![DigitId::new(0)], ..of(8, true) }), None);
    }

    #[test]
    fn types_and_back() {
        let p = over_chips();
        let s = Shape { partial: vec![DigitId::new(0)], ..shape(vec![extent(&p, "t", &[], None), extent(&p, "h", &[1], Some((8, true)))]) };
        let ty = p.shape_type(&s);
        assert_eq!(ty.to_string(), "{t:8, h:7▹8{0}/chip} f32 +node");
        // the type does not say what is in the padded cells
        let back = Shape { axes: vec![s.axes[0].clone(), extent(&p, "h", &[1], Some((8, false)))], ..s.clone() };
        assert_eq!(p.shape_of(&State::of(&ty), &s.elem), Some(back));
        // an axis that the plan does not know, and a size that is not that of the plan
        let mut other = State::of(&ty);
        other.axes[0].size = Size::Exact(9);
        assert_eq!(p.shape_of(&other, &s.elem), None);
        other.axes[0].name = Name::new("new").unwrap();
        assert_eq!(p.shape_of(&other, &s.elem), None);
    }

    #[test]
    fn inputs_that_are_read() {
        let d = looped(&context(1, 2, ""), "f(a : {t:8}, b : {t}, c : {t}):\n  y = c * a\n  return y * c\n");
        // in the order in which that happens, and once each
        assert_eq!(d.bodies[FunctionId::FIRST].uses(3), [2, 0]);
        let d = looped(&context(1, 2, ""), "f(a : {t:8}, b : {t}):\n  y = a * a\n  return b\n");
        assert_eq!(d.bodies[FunctionId::FIRST].uses(2), [0, 1]);
    }

    #[test]
    fn where_an_input_is_loaded() {
        let d = looped(&context(2, 2, "  node: layer"), "g(x, w, c):\n  return x * w * c\n\nf(x : {t:8}, c : {t}, w : {layer:3, t}):\n  return repeat g over layer (x ; w, c)\n");
        let of = |n: &str, l: Option<usize>| d.loaded_by(value(&d, n), l);
        assert_eq!((of("w", Some(0)), of("w", Some(1)), of("w", Some(2))), (d.plan.group(0), d.plan.group(1), d.plan.group(2)));
        assert_ne!(of("w", Some(0)), of("w", Some(2)));
        // these have no entries for the layers
        assert_eq!((of("x", Some(2)), of("c", Some(2))), (Some(0), None));
        assert_eq!((d.stack(value(&d, "x")), d.stack(value(&d, "w")).map(|a| d.plan.axes[a].name.to_string())), (None, Some("layer".to_string())));
    }
}
