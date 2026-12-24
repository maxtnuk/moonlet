//! The flat form of a program: one computation per step, every value with a name of its own and a known shape. This is
//! what a compiler reads to place the computations on devices.

mod conditions;
mod print;
mod windows;

use crate::ops::{causal, signs, standard};
use crate::syntax::{Pos, Reach};
use moonlet::dtype::Elem;
use moonlet::{Attr, OpDef};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Flat {
    /// Axes whose size is not a number, and the text that describes it.
    pub symbolic: Vec<(String, String)>,
    /// Axes whose size is known only when the program starts, and the most that it can be. Sorted by name, like `sizes`.
    pub bounds: Vec<(String, usize)>,
    /// All sizes that are known, sorted by name. Also of axes that no value has, such as that of layers that were written out.
    pub sizes: Vec<(String, usize)>,
    /// A function that is repeated stands before the one that repeats it.
    pub functions: Vec<FlatFunction>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlatFunction {
    pub name: String,
    pub inputs: Vec<FlatInput>,
    pub steps: Vec<Step>,
    pub returns: Vec<String>,
    /// Of its `return`.
    pub site: Site,
}

/// Where something is written in the logical file, for messages. A program that does not come from a file has the default,
/// which is nowhere.
///
/// It is not a part of what the program means: two sites are always equal, and [`Display`](std::fmt::Display) does not write them.
#[derive(Debug, Clone, Default)]
pub struct Site {
    pub pos: Pos,
    /// The calls that led there, innermost first, as in [`crate::Problem`]. All steps of a call share them.
    pub calls: Arc<[(String, Pos)]>,
}

impl PartialEq for Site {
    fn eq(&self, _: &Site) -> bool {
        true
    }
}

impl Eq for Site {}

/// What lines of the model call a value. It has several names if one function returns what another one gave a name, and none if it is
/// only a part of a line. The one of the outermost function comes last.
///
/// Like a [`Site`], it is not a part of what the program means.
#[derive(Debug, Clone, Default)]
pub struct Written(pub Vec<LineName>);

/// A name to the left of a `=`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineName {
    /// The function that the line is in.
    pub function: String,
    pub name: String,
    /// Of the name. A function can use one name in several lines, for different values.
    pub pos: Pos,
}

impl LineName {
    /// In how many lines a function uses a name. Each counts once, however often the function is called.
    pub fn lines(functions: &[&FlatFunction], function: &str, name: &str) -> usize {
        let all = functions.iter().flat_map(|f| &f.steps).flat_map(|s| &s.written).flat_map(|w| &w.0);
        all.filter(|n| n.function == function && n.name == name).map(|n| n.pos.byte()).collect::<HashSet<_>>().len()
    }
}

impl PartialEq for Written {
    fn eq(&self, _: &Written) -> bool {
        true
    }
}

impl Eq for Written {}

/// A tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Value {
    pub name: String,
    /// The axes and their sizes. `None` if the size is not known, or has only a bound.
    pub axes: Vec<(String, Option<usize>)>,
    pub elem: Elem,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlatInput {
    pub value: Value,
    /// Where it comes from in the logical file: `p.layers.attn.q`.
    pub path: String,
    /// If it is only one entry of the weights at that path: which one, along each axis that it no longer has. In a group, the outer layers come first.
    pub entries: Vec<(String, usize)>,
    /// The whole input that it is one entry of. One that the function gets by itself has one file, `w`, and a weight in a group one for each entry, see [`FlatInput::own_file`].
    pub whole: Option<Value>,
    /// Of the input of the function that it is, or is a part of.
    pub site: Site,
}

impl FlatInput {
    /// Whether the function gets it by itself, and not in a group of weights such as `p.w`.
    pub fn is_direct(&self) -> bool {
        is_direct(&self.path)
    }

    /// `p_w` and 1 for `p_w@1`: an entry of a weight in a group has a file of its own. With layers in layers the outer one is the number, and the others
    /// are in the name: `p_w_l0` and 1 for entry 0 of layer 1.
    pub fn own_file(&self) -> Option<(String, usize)> {
        let whole = self.whole.as_ref().filter(|_| !self.is_direct())?;
        let ((_, outer), inner) = self.entries.split_first()?;
        Some((inner.iter().fold(whole.name.clone(), |name, (_, n)| format!("{name}_l{n}")), *outer))
    }
}

/// Whether this is the path of an input that a function gets by itself: `w`, and not `p.w`.
pub(crate) fn is_direct(path: &str) -> bool {
    !path.contains('.')
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    /// One, except for operations with several results.
    pub outputs: Vec<Value>,
    pub compute: Compute,
    /// The layer this step was written out for, if layers were written out one by one: `("layer", 3)`.
    pub layers: Vec<(String, usize)>,
    /// Of the operator or the name of the operation.
    pub site: Site,
    /// Of each output.
    pub written: Vec<Written>,
}

/// What a step computes from the values it names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Compute {
    Contract { left: String, right: String, over: Vec<String> },
    Mul(String, String),
    Add(String, String),
    /// The product of each cell of one with each of the other that matches it along the axes that both have.
    Outer(String, String),
    /// The number of each entry of an axis, from 0.
    Position { axis: String },
    /// A call of an instruction that has a definition ([`crate::ops`]). `attrs` are all of its attributes, in the order of
    /// [`OpDef::attributes`], also those that the call did not say.
    Op { def: Arc<OpDef>, inputs: Vec<String>, attrs: Vec<Attr> },
    Convert { input: String, to: Elem },
    Rename { input: String, from: String, to: String, until: Option<Until>, same: Option<String> },
    /// The first of the new axes counts most. A size is `None` if it is not known.
    Unflatten { input: String, from: String, to: Vec<(String, Option<usize>)> },
    /// The first of the axes counts most.
    Flatten { input: String, from: Vec<String>, to: String },
    /// Neighbouring parts of an axis, from its beginning, each a result of its own. A size is `None` if it is not known.
    Cut { input: String, from: String, to: Vec<(String, Option<usize>)> },
    /// For each entry of `to`, neighbouring entries of `from`, along `by`. Its results have the axes `to` and `by` first. The entries before the
    /// first one and after the last one of `from` do not exist, like the cells that the condition of a `Rename` leaves out.
    Window { input: String, from: String, to: String, by: (String, usize), reach: Reach },
    /// One after the other along an axis, of which each input has its own name.
    Join { inputs: Vec<String>, from: Vec<String>, to: String },
    /// One entry of an axis.
    Entry { input: String, axis: String, index: usize },
    Lookup { table: String, axis: String, ids: String },
    Update { table: String, axis: String, ids: String, value: String },
    /// Calls `function` once per entry of `axis`. The first argument is `first` in entry 0 and then the result of the
    /// entry before. Of an input with this axis, each call gets its own entry. The output has all results.
    Repeat { function: String, axis: String, first: String, args: Vec<String> },
    /// Calls `function` once per entry of `axis`, as [`Compute::Repeat`] does, for a function that passes on one value or more: those of
    /// `first` in entry 0. The outputs are what the last call passes on, and then every other result, with those of all calls along `axis`,
    /// which is in front.
    Loop { function: String, axis: String, first: Vec<String>, args: Vec<String> },
}

/// `new axis <= axis` or `new axis <= value[axis]`
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Until {
    Axis(String),
    Entry { value: String, axis: String },
}

impl Compute {
    /// The names of the values that it reads, in the order of its text.
    pub fn reads(&self) -> Vec<&str> {
        match self {
            Compute::Contract { left, right, .. } => vec![left, right],
            Compute::Mul(a, b) | Compute::Outer(a, b) | Compute::Add(a, b) => vec![a, b],
            Compute::Position { .. } => vec![],
            Compute::Op { inputs, .. } | Compute::Join { inputs, .. } => inputs.iter().map(|s| s.as_str()).collect(),
            Compute::Convert { input, .. } | Compute::Unflatten { input, .. } | Compute::Flatten { input, .. } | Compute::Cut { input, .. } | Compute::Window { input, .. } | Compute::Entry { input, .. } => vec![input],
            Compute::Rename { input, until, same, .. } => {
                let limit = until.iter().filter_map(|u| if let Until::Entry { value, .. } = u { Some(value.as_str()) } else { None });
                [input.as_str()].into_iter().chain(same.as_deref()).chain(limit).collect()
            }
            Compute::Lookup { table, ids, .. } => vec![table, ids],
            Compute::Update { table, ids, value, .. } => vec![table, ids, value],
            Compute::Repeat { first, args, .. } => [first].into_iter().chain(args).map(|s| s.as_str()).collect(),
            Compute::Loop { first, args, .. } => first.iter().chain(args).map(|s| s.as_str()).collect(),
        }
    }

    /// The function that it calls for every layer, and the axis of these.
    pub fn repeats(&self) -> Option<(&String, &String)> {
        match self {
            Compute::Repeat { function, axis, .. } | Compute::Loop { function, axis, .. } => Some((function, axis)),
            _ => None,
        }
    }
}

impl Flat {
    /// The definitions that the text needs, because not every file can call them. Sorted by name.
    pub fn definitions(&self) -> Vec<&Arc<OpDef>> {
        let all = self.functions.iter().flat_map(|g| &g.steps).filter_map(|s| if let Compute::Op { def, .. } = &s.compute { Some((def.name(), def)) } else { None });
        let all: BTreeMap<_, _> = all.filter(|(name, _)| !standard().contains_key(name) && !signs().contains_key(name) && !causal().contains_key(name)).collect();
        all.into_values().collect()
    }

    /// The axes, and their sizes, that a step names before any value has them: in a condition of a `rename`, in `position`, or as the axis
    /// of the layers. The text gives them a dim line, because nothing else in it says their size.
    fn named_only(&self) -> BTreeMap<&str, usize> {
        let sizes: HashMap<&str, usize> = self.sizes.iter().map(|(a, n)| (a.as_str(), *n)).collect();
        // the sizes in the types of all inputs are read before the steps
        let mut seen: HashSet<&str> = self.functions.iter().flat_map(|g| &g.inputs).flat_map(|i| &i.value.axes).map(|(a, _)| a.as_str()).collect();
        let mut found = BTreeMap::new();
        for s in self.functions.iter().flat_map(|g| &g.steps) {
            let named = match &s.compute {
                Compute::Rename { until: Some(Until::Axis(a)), same, .. } => [Some(a), same.as_ref()],
                Compute::Rename { same, .. } => [None, same.as_ref()],
                Compute::Repeat { axis, .. } | Compute::Loop { axis, .. } | Compute::Position { axis } => [Some(axis), None],
                _ => [None, None],
            };
            found.extend(named.into_iter().flatten().map(|a| a.as_str()).filter(|a| !seen.contains(a)).filter_map(|a| Some((a, *sizes.get(a)?))));
            seen.extend(s.outputs.iter().flat_map(|o| &o.axes).map(|(a, _)| a.as_str()));
        }
        found
    }
}
