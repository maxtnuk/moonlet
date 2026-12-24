//! Values: tensors, and groups of them.

use super::stack::Stack;
use super::Res;
use crate::error::{shape, Problem};
use crate::syntax::Pos;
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

    /// What to say if neither of two values has all axes of the other. It would be all pairs of cells, which is mostly a forgotten axis.
    pub(super) fn apart(&self, y: &Tensor, what: &str, pos: Pos) -> Option<Problem> {
        let within = |p: &Tensor, q: &Tensor| p.axes.iter().all(|a| q.axes.contains(a));
        let message = || format!("{what} needs one side to have all axes of the other. Left is {}, right is {}", shape(&self.axes), shape(&y.axes));
        (!within(self, y) && !within(y, self)).then(|| Problem::error(pos, message()))
    }

    /// The axes of a product before anything is summed: its own, then the others of `y`.
    pub(super) fn all_axes(&self, y: &Tensor) -> Vec<String> {
        self.axes.iter().chain(y.axes.iter().filter(|a| !self.axes.contains(a))).cloned().collect()
    }
}

/// The axes and the element type of a value.
pub(super) type Made = (Vec<String>, Stored);

#[derive(Debug, Clone)]
pub(super) enum Val {
    Tensor(Tensor),
    Group(Rc<Vec<(String, Val)>>),
    /// What the layers of a `repeat` returned beyond the values they pass on.
    Stacked(Stack),
    /// Came from a mistake that has been reported.
    Unknown,
}

pub(super) fn same_axes(a: &[String], b: &[String]) -> bool {
    a.len() == b.len() && a.iter().all(|x| b.contains(x))
}

impl Val {
    /// All tensors of a value, with their path.
    pub(super) fn leaves(&self, path: &str, f: &mut dyn FnMut(&str, &Tensor)) {
        match self {
            Val::Tensor(t) => f(path, t),
            Val::Group(g) => g.iter().for_each(|(n, v)| v.leaves(&format!("{path}.{n}"), f)),
            Val::Stacked(s) => s.all.iter().for_each(|v| v.leaves(path, f)),
            Val::Unknown => {}
        }
    }

    /// The same value with other tensors.
    pub(super) fn map(&self, path: &str, f: &mut dyn FnMut(&str, &Tensor) -> Res<Tensor>) -> Res<Val> {
        Ok(match self {
            Val::Tensor(t) => Val::Tensor(f(path, t)?),
            Val::Group(g) => Val::Group(Rc::new(g.iter().map(|(n, v)| Ok((n.clone(), v.map(&format!("{path}.{n}"), f)?))).collect::<Res<_>>()?)),
            other => other.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flatten::tests::{ok, strings};
    use test_case::test_case;

    fn tensor(axes: &[&str]) -> Tensor {
        Tensor { id: 0, axes: strings(axes), elem: None, weight: None, parts: vec![] }
    }

    #[test_case(&["t", "h"], &["h"] => (true, "t h".to_string()); "one side has all")]
    #[test_case(&["h"], &["t", "h"] => (true, "h t".to_string()); "the other side has all")]
    #[test_case(&["t", "h"], &["h", "g"] => (false, "t h g".to_string()); "each has one of its own")]
    fn two_sides(x: &[&str], y: &[&str]) -> (bool, String) {
        let (x, y) = (tensor(x), tensor(y));
        (x.apart(&y, "+", Pos::NONE).is_none(), x.all_axes(&y).join(" "))
    }

    /// The layers of a value share one path, because they are one value.
    #[test]
    fn paths_of_tensors() {
        let one = |a: &str| Val::Tensor(tensor(&[a]));
        let v = Val::Group(Rc::new(vec![("w".into(), one("a")), ("s".into(), Val::Stacked(Stack { axis: "l".into(), first: 0, all: Rc::new(vec![one("b"), one("c")]), named: None }))]));
        let mut seen = vec![];
        v.leaves("p", &mut |path, t| seen.push(format!("{path} {}", t.axes[0])));
        assert_eq!(seen, ["p.w a", "p.s b", "p.s c"]);
        let other = ok(v.map("p", &mut |path, _| Ok(tensor(&[path]))));
        let mut all = vec![];
        other.leaves("", &mut |_, t| all.push(t.axes[0].clone()));
        assert_eq!(all[0], "p.w");
    }
}
