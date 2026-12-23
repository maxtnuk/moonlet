//! Values: tensors, and groups of them.

use super::Res;
use moonlet::dtype::Elem as Stored;
use std::rc::Rc;

#[derive(Debug, Clone)]
pub(super) struct Tensor {
    /// Index in [`Body::values`].
    pub(super) id: usize,
    pub(super) axes: Vec<String>,
    /// `None` in what a type says, if it says none. A value has one.
    pub(super) elem: Option<Stored>,
    /// If it is a weight: the last part of its name.
    pub(super) weight: Option<String>,
    /// Axes of which only some entries exist: `Block over layer[2..5]`.
    pub(super) parts: Vec<(String, (usize, usize))>,
}

impl Tensor {
    pub(super) fn stored(&self) -> &Stored {
        self.elem.as_ref().expect("a value has an element type")
    }
}

/// The axes and the element type of a value.
pub(super) type Made = (Vec<String>, Stored);

#[derive(Debug, Clone)]
pub(super) enum Val {
    Tensor(Tensor),
    Group(Rc<Vec<(String, Val)>>),
    /// What the layers of a `repeat` returned beyond the values they pass on, with the number of the first layer.
    Stacked(usize, Rc<Vec<Val>>),
    /// Came from a mistake that has been reported.
    Unknown,
}

pub(super) fn same_axes(a: &[String], b: &[String]) -> bool {
    a.len() == b.len() && a.iter().all(|x| b.contains(x))
}

/// All tensors of a value, with their path.
pub(super) fn leaves(v: &Val, path: &str, f: &mut dyn FnMut(&str, &Tensor)) {
    match v {
        Val::Tensor(t) => f(path, t),
        Val::Group(g) => g.iter().for_each(|(n, v)| leaves(v, &format!("{path}.{n}"), f)),
        Val::Stacked(_, all) => all.iter().for_each(|v| leaves(v, path, f)),
        Val::Unknown => {}
    }
}

/// The same value with other tensors.
pub(super) fn map(v: &Val, path: &str, f: &mut dyn FnMut(&str, &Tensor) -> Res<Tensor>) -> Res<Val> {
    Ok(match v {
        Val::Tensor(t) => Val::Tensor(f(path, t)?),
        Val::Group(g) => Val::Group(Rc::new(g.iter().map(|(n, v)| Ok((n.clone(), map(v, &format!("{path}.{n}"), f)?))).collect::<Res<_>>()?)),
        other => other.clone(),
    })
}
