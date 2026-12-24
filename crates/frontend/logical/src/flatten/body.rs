//! A flat function in the making, and where in the file we are meanwhile.

use super::value::{Tensor, Val};
use super::Res;
use crate::flat::{is_direct, Compute, LineName, Site};
use crate::syntax::{Expr, Function, Ident, Layers, Named, Pos};
use moonlet::dtype::Elem as Stored;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;
use std::sync::Arc;
use std::vec::IntoIter;

/// Which names get their wish if several values want the same one. The others get `_2`, `_3`, ….
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Claim {
    Input,
    /// Written in the function itself.
    Own,
    /// Written in a function called.
    Called,
    Made,
}

#[derive(Debug, Clone)]
pub(super) struct Wish {
    pub(super) name: String,
    pub(super) claim: Claim,
}

pub(super) struct Slot {
    pub(super) wish: Wish,
    pub(super) pos: Pos,
    pub(super) axes: Vec<String>,
    pub(super) elem: Stored,
    pub(super) used: bool,
    /// Someone gave it a name, so it is worth a warning if nothing reads it.
    pub(super) named: bool,
    /// See [`Written`].
    pub(super) written: Vec<LineName>,
}

/// Gives the computation from the names of the outputs and of the values read.
pub(super) type Make = Box<dyn Fn(&[String], &[String]) -> Compute>;

/// A computation that refers to values by index.
pub(super) struct Draft {
    pub(super) outputs: Vec<usize>,
    /// The inputs, in the order of the fields of [`Compute`].
    pub(super) reads: Vec<usize>,
    pub(super) make: Make,
    pub(super) layers: Vec<(String, usize)>,
    pub(super) site: Site,
}

pub(super) struct Weight {
    pub(super) id: usize,
    pub(super) path: String,
    /// The entries that are used by themselves.
    pub(super) entries: BTreeMap<Part, Entry>,
    /// The axes of `entries` in a group, where all have them in this order.
    pub(super) order: Vec<String>,
    /// Also used as a whole.
    pub(super) whole: bool,
}

/// One entry of an input, which can be one of several axes.
pub(super) struct Entry {
    /// Its value index.
    pub(super) id: usize,
    /// Whether something reads it as it is.
    pub(super) read: bool,
    /// Whether something reads only an entry of it, which is then an input of its own.
    pub(super) divided: bool,
}

impl Weight {
    /// Whether the function gets it by itself, and not in a group of weights such as `p.w`.
    pub(super) fn is_direct(&self) -> bool {
        is_direct(&self.path)
    }

    /// The inputs of the flat function that this becomes, with their value indices: all of it, or single entries.
    pub(super) fn parts(&self) -> impl Iterator<Item = (&[(String, usize)], usize)> {
        let all = self.whole || self.entries.is_empty();
        let entries = self.entries.iter().filter(|(_, e)| e.read || !e.divided);
        all.then_some((&[][..], self.id)).into_iter().chain(entries.map(|(p, e)| (p.as_slice(), e.id)))
    }
}

impl Body {
    /// Whether this is an input of which each entry has a file of its own.
    pub(super) fn has_own_files(&self, id: usize) -> bool {
        let i = self.input_of.get(&id).or_else(|| self.entry_of.get(&id).map(|(i, _)| i));
        i.is_some_and(|i| !self.inputs[*i].is_direct())
    }

    /// Notes that a value is read as it is.
    pub(super) fn read(&mut self, id: usize) {
        self.values[id].used = true;
        if let Some(i) = self.input_of.get(&id) {
            self.inputs[*i].whole = true;
        }
        if let Some((i, part)) = self.entry_of.get(&id) {
            self.inputs[*i].entries.get_mut(part).expect("each is there").read = true;
        }
    }
}

/// All of an input, or the entry of it that has these numbers along these axes.
pub(super) type Part = Vec<(String, usize)>;

/// A flat function in the making.
#[derive(Default)]
pub(super) struct Body {
    pub(super) values: Vec<Slot>,
    pub(super) inputs: Vec<Weight>,
    /// Value index to index in `inputs`.
    pub(super) input_of: HashMap<usize, usize>,
    /// Value index of an entry of an input to the index in `inputs`, and which entry it is.
    pub(super) entry_of: HashMap<usize, (usize, Part)>,
    pub(super) steps: Vec<Draft>,
    pub(super) prefixes: HashMap<String, usize>,
    /// The tensors that were made of the values of all layers, by the numbers of these values.
    pub(super) stacks: HashMap<Vec<usize>, Tensor>,
    /// Is this a function that is repeated?
    pub(super) repeated: bool,
}

/// Where in the file we are, while functions are written out.
#[derive(Clone)]
pub(super) struct Scope {
    pub(super) vars: HashMap<String, Val>,
    /// The calls that led here, as the beginning of a name: `attn_rope_`.
    pub(super) prefix: String,
    /// The name to the left of `=`, if any.
    pub(super) line: String,
    /// Axis of the function to axis here.
    pub(super) axes: Rc<HashMap<String, String>>,
    /// The functions we are in, and where each was called. Outermost first.
    pub(super) calls: Vec<(String, Pos)>,
    /// The same as a [`Site`] has them.
    pub(super) led: Arc<[(String, Pos)]>,
    /// In a function that was called, not in the one being flattened.
    pub(super) called: bool,
    pub(super) layers: Vec<(String, usize)>,
}

/// Innermost first, and without the outermost function, which is not called from anywhere.
pub(super) fn led(calls: &[(String, Pos)]) -> impl Iterator<Item = (String, Pos)> {
    calls.iter().skip(1).rev().cloned()
}

impl Scope {
    pub(super) fn site(&self, pos: Pos) -> Site {
        Site { pos, calls: self.led.clone() }
    }
    pub(super) fn axis(&self, a: &Ident) -> String {
        self.axes.get(a.as_str()).cloned().unwrap_or_else(|| a.to_string())
    }
}

/// An expression that is being written out.
pub(super) struct Work<'w> {
    /// The values of the expressions in it that have not been used yet, in the order of the text.
    pub(super) parts: IntoIter<Res<Vec<Val>>>,
    /// The function that its computations go to.
    pub(super) body: &'w mut Body,
    pub(super) scope: &'w Scope,
    /// The name for its value. The next value that is made takes it.
    pub(super) wish: Option<Wish>,
}

/// A function that is called.
pub(super) struct Callee<'a> {
    pub(super) function: &'a Function,
    /// Where it is called.
    pub(super) pos: Pos,
    /// Axis of the function to axis here.
    pub(super) axes: Rc<HashMap<String, String>>,
}

/// A `repeat` as it is written.
pub(super) struct Repeat<'r> {
    pub(super) pos: Pos,
    pub(super) function: &'r Ident,
    pub(super) layers: &'r Layers,
    pub(super) carried: &'r [Expr],
    pub(super) rest: &'r [Expr],
    pub(super) named: &'r [Named],
    /// The result has all layers, as `shift` in older files says.
    pub(super) stacked: bool,
}
