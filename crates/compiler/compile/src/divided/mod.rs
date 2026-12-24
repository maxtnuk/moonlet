//! The IR between the model and the system: the steps of the model, what every device has of each value, and why.
//!
//! The types are here. `check` says whether they fit together, `show` writes them for people, and `gathers` what is gathered without a line
//! of the placement.

mod check;
mod gathers;
mod show;

pub use gathers::Gathered;

use crate::plan::Plan;
use crate::plan::links::Links;
use crate::plan::shape::{Extent, Shape};
use crate::plan::table::{AxisId, DigitId, FunctionId, Id, LevelId, Table, ValueId};
use moonlet::{Name, Op, Type, ValueName};
use moonlet_logical::flat::{self, Flat, FlatFunction};
use std::collections::HashMap;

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
    /// In the order of the model. Those that a repeated function gives to the next layer are the first.
    pub(crate) returned: Vec<Returned>,
    /// What one group of devices gives to another one. Only in the function that is placed.
    pub(crate) sends: Vec<Send>,
}

/// A returned value, and how it becomes whole at the end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Returned {
    pub(crate) value: ValueId,
    pub(crate) how: Gathering,
    /// What its last form is called.
    pub(crate) name: ValueName,
}

/// How every device gets all of an axis that it has a piece of.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Gathering {
    /// The levels over which axes are gathered, in this order.
    pub(crate) levels: Vec<(LevelId, AxisId)>,
    /// Axes whose padding is removed after that.
    pub(crate) trimmed: Vec<AxisId>,
}

impl Gathering {
    /// What a device has of a value after that.
    pub(crate) fn after(&self, had: &Shape) -> Shape {
        let gone = |a: &AxisId| self.levels.iter().any(|(_, x)| x == a) || self.trimmed.contains(a);
        let axis = |x: &Extent| if gone(&x.axis) { Extent { axis: x.axis, digits: vec![], padded: None } } else { x.clone() };
        Shape { axes: had.axes.iter().map(axis).collect(), ..had.clone() }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.levels.is_empty() && self.trimmed.is_empty()
    }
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
    /// `pad1` if it is a copy of the value `name`, with padding; `whole1` if it was gathered; `ss` if it is a sum that `name` is computed from.
    pub(crate) suffix: Option<Name>,
    /// After partial sums are added up. If the placement pads an input, this is what a device has after that.
    pub(crate) shape: Shape,
    pub(crate) place: Place,
}

impl Body {
    /// How a value becomes whole at the end, if it is returned and is not whole before that.
    pub(crate) fn made_whole(&self, v: ValueId) -> Option<&Gathering> {
        self.returned.iter().find(|r| r.value == v).map(|r| &r.how).filter(|how| !how.is_empty())
    }

    /// Which of the first `inputs` values are read, by their number, in the order in which that happens.
    pub(crate) fn uses(&self, inputs: usize) -> Vec<usize> {
        let mut all: Vec<usize> = vec![];
        let read = self.steps.iter().flat_map(|s| match s {
            Step::Pad { from, .. } | Step::Gather { from, .. } => vec![*from],
            Step::Compute { reads, .. } => reads.clone(),
            Step::Repeat(_) => vec![],
        });
        for v in read.chain(self.returned.iter().map(|r| r.value)).map(|v| v.index()) {
            if v < inputs && !all.contains(&v) {
                all.push(v);
            }
        }
        all
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Step {
    /// Makes a copy with padding, of which a device takes its piece. It needs no communication.
    Pad { from: ValueId, makes: ValueId },
    /// Makes a copy with all of some axes that are divided, or a larger piece: because a line of the placement asks for it, which is
    /// this one of [`Plan::changes`], or because an instruction cannot read the pieces.
    Gather { from: ValueId, makes: ValueId, how: Gathering, asked: Option<usize> },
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
    Repeat(Repeat),
}

/// Every layer of `axis` calls the function with the results of the one before.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Repeat {
    pub(crate) function: FunctionId,
    pub(crate) axis: AxisId,
    pub(crate) layers: usize,
    /// What the first layer gets.
    pub(crate) first: Vec<ValueId>,
    pub(crate) others: Vec<Argument>,
    /// The inputs that a layer reads, by their number, in this order.
    pub(crate) uses: Vec<usize>,
    /// What the last layer gives, as many as `first`.
    pub(crate) makes: Vec<ValueId>,
    /// The other results of the function that something reads, by their number among all that it returns: a tensor with those of all layers.
    pub(crate) joined: Vec<(usize, ValueId)>,
    /// The model asks for a loop: [`Compute::Loop`](moonlet_logical::flat::Compute::Loop). It cannot be written one by one.
    pub(crate) always: bool,
    /// The loops that all layers are written as. Empty: one by one.
    pub(crate) loops: Vec<Run>,
}

impl Repeat {
    /// All results.
    pub(crate) fn results(&self) -> impl Iterator<Item = ValueId> {
        self.makes.iter().copied().chain(self.joined.iter().map(|(_, v)| *v))
    }

    /// What the function gets as its input number `k`: a value that goes from layer to layer, by its number, or another one.
    pub(crate) fn given(&self, k: usize) -> Result<usize, Argument> {
        k.checked_sub(self.first.len()).map_or(Ok(k), |k| Err(self.others[k]))
    }

    /// Whether a layer has to know its number: to read its entry of a value, or to say which part of a result it makes.
    pub(crate) fn counts(&self) -> bool {
        !self.joined.is_empty() || self.others.iter().any(|a| matches!(a, Argument::Lookup(_)))
    }

    /// The inputs of which every layer reads an entry of its own.
    pub(crate) fn entries(&self) -> impl Iterator<Item = ValueId> {
        self.others.iter().filter_map(|a| if let Argument::Entry(v) = a { Some(*v) } else { None })
    }

    /// Whether every layer reads an entry of its own of this input.
    pub(crate) fn has_entry(&self, v: ValueId) -> bool {
        self.others.contains(&Argument::Entry(v))
    }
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
    /// Each its own entry of an input, which is loaded alone.
    Entry(ValueId),
    /// Each its own entry of a value that is computed, which is looked up.
    Lookup(ValueId),
}

impl Argument {
    pub(crate) fn value(self) -> ValueId {
        match self {
            Argument::Shared(v) | Argument::Entry(v) | Argument::Lookup(v) => v,
        }
    }
}

impl Step {
    /// What `v` is a copy of, if this makes it with padding or gathers it.
    pub(crate) fn copied(&self, v: ValueId) -> Option<ValueId> {
        match self {
            Step::Pad { from, makes } | Step::Gather { from, makes, .. } if *makes == v => Some(*from),
            _ => None,
        }
    }

    /// The results, which are made together and by the same devices.
    pub(crate) fn makes(&self) -> Vec<ValueId> {
        match self {
            Step::Pad { makes, .. } | Step::Gather { makes, .. } => vec![*makes],
            Step::Repeat(r) => r.results().collect(),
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

    /// The computation of the model that a step comes from. Padding and gathering come from the one that needs it.
    pub(crate) fn origin(&self, f: FunctionId, step: usize) -> &flat::Step {
        &self.function(f).steps[self.bodies[f].origins[step]]
    }

    /// The layer that a step belongs to, see [`Plan::layer`]. Copies with padding, or with all of an axis, belong to
    /// none: steps of other layers can read them too.
    pub(crate) fn layer(&self, f: FunctionId, step: usize) -> Option<usize> {
        if let Step::Pad { .. } | Step::Gather { .. } = self.bodies[f].steps[step] {
            return None;
        }
        self.plan.layer(self.origin(f, step))
    }

    /// The group of devices for each layer of a repeat in the function that is placed.
    pub(crate) fn groups(&self, r: &Repeat) -> Vec<Option<usize>> {
        (0..r.layers).map(|l| self.group(r, l)).collect()
    }

    /// The group of devices that computes a layer of a repeat in the function that is placed.
    pub(crate) fn group(&self, r: &Repeat, layer: usize) -> Option<usize> {
        if self.plan.divides_layers(r.axis) { self.plan.group(layer) } else { self.bodies[TOP].values[r.makes[0]].place.group }
    }

    /// The repeats in the function that is placed. No other one has any.
    pub(crate) fn repeats(&self) -> impl Iterator<Item = &Repeat> {
        self.bodies[TOP].steps.iter().filter_map(|s| if let Step::Repeat(r) = s { Some(r) } else { None })
    }

    /// The group that loads an input, or its entry for a layer, which is where the layer is.
    pub(crate) fn loaded_by(&self, v: ValueId, layer: Option<usize>) -> Option<usize> {
        let divided = self.stack(v).is_some_and(|axis| self.plan.divides_layers(axis));
        layer.filter(|_| divided).map_or(self.bodies[TOP].values[v].place.group, |l| self.plan.group(l))
    }

    /// The inputs that are an entry of another one, of which each layer of a repeat reads its own: the other one, and the layer. Both have the same file.
    pub(crate) fn in_stacks(&self) -> HashMap<ValueId, (ValueId, usize)> {
        let values = &self.plan.functions[TOP].values;
        let stacks: HashMap<&str, ValueId> = self.repeats().flat_map(|r| r.entries()).map(|v| (values[v].name.as_str(), v)).collect();
        values.ids().filter_map(|v| values[v].own_file.as_ref().and_then(|(name, layer)| Some((v, (*stacks.get(name.as_str())?, *layer))))).collect()
    }

    /// The axis of the layers, if each reads an entry of its own of this input.
    pub(crate) fn stack(&self, v: ValueId) -> Option<AxisId> {
        self.repeats().find(|r| r.has_entry(v)).map(|r| r.axis)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, looped, value};

    #[test]
    fn inputs_that_are_read() {
        let d = looped(&context(1, 2, ""), "f(a : {t:8}, b : {t}, c : {t}):\n  y = c * a\n  return y * c\n");
        // in the order in which that happens, and once each
        assert_eq!(d.bodies[FunctionId::FIRST].uses(3), [2, 0]);
        let d = looped(&context(1, 2, ""), "f(a : {t:8}, b : {t}):\n  y = a * a\n  return b\n");
        assert_eq!(d.bodies[FunctionId::FIRST].uses(2), [0, 1]);
        // only to be gathered
        let d = looped(&context(1, 2, "  chip: t"), "f(a : {t:8}, b : {t}):\n  y = softmax(b, over=t)\n  return y\n");
        assert_eq!(d.bodies[FunctionId::FIRST].uses(2), [1]);
    }

    /// The axis of the layers divides the first repeat, and nothing says where the second one is but its inputs.
    #[test]
    fn layers_and_their_groups() {
        let functions = "g(x, w):\n  return x * w\n\nf(x : {t:8}, w : {layer:3, t}, v : {other:2, t}):\n  y = repeat g over layer (x ; w)\n";
        let d = looped(&context(2, 2, "  node: layer"), &format!("{functions}  return repeat g over other (y ; v)\n"));
        let all: Vec<&Repeat> = d.repeats().collect();
        assert_eq!(all.len(), 2);
        assert_eq!((d.groups(all[0]), d.groups(all[1])), (vec![Some(0), Some(0), Some(1)], vec![Some(1); 2]));
        assert_eq!((d.group(all[0], 0), d.group(all[1], 0)), (Some(0), Some(1)));
        assert_eq!(all[0].entries().collect::<Vec<_>>(), [value(&d, "w")]);
        assert_eq!((all[1].has_entry(value(&d, "v")), all[1].has_entry(value(&d, "w"))), (true, false));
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
