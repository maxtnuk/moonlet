use super::stack::Stack;
use super::Res;
use crate::error::Problem;
use crate::syntax::Pos;
use moonlet::dtype::Elem as Stored;
use moonlet::shapes::{self, Row};
use std::rc::Rc;

#[derive(Debug, Clone)]
pub(super) struct Tensor {
    /// Index in [`Body::values`].
    pub(super) id: usize,
    pub(super) axes: Vec<String>,
    /// `None` only in what a type describes, if it says none. A value has one.
    pub(super) elem: Option<Stored>,
    /// For a weight: the last part of its name.
    pub(super) weight: Option<String>,
    /// For an input or weight whose element type nobody wrote: its name and function, "`p.up` of `net`".
    pub(super) unsaid: Option<Rc<str>>,
    /// Axes of which only some entries exist: `Block over layer[2..5]`.
    pub(super) parts: Vec<(String, (usize, usize))>,
}

impl Tensor {
    pub(super) fn stored(&self) -> &Stored {
        self.elem.as_ref().expect("a value has an element type")
    }

    /// A mistake if each side has an axis that the other does not have: the result would be all pairs of cells, which is mostly a forgotten axis.
    pub(super) fn apart(&self, y: &Tensor, what: &str, pos: Pos) -> Option<Problem> {
        let within = |p: &Tensor, q: &Tensor| p.axes.iter().all(|a| q.axes.contains(a));
        let problem = || Problem::shapes(pos, shapes::apart(what, &self.axes, &y.axes)).help("one side has to have all axes of the other");
        (!within(self, y) && !within(y, self)).then(problem)
    }

    /// The axes of a result before anything is summed: those of `self`, then the others of `y`.
    pub(super) fn all_axes(&self, y: &Tensor) -> Vec<String> {
        self.axes.iter().chain(y.axes.iter().filter(|a| !self.axes.contains(a))).cloned().collect()
    }
}

/// A mistake: a new axis `a` of `t` gets a name that another one has.
pub(super) fn has_already(pos: Pos, a: &str, t: &Tensor) -> Problem {
    Problem::shapes(pos, (format!("the value has an axis `{a}` already"), vec![Row::new("value", &t.axes).wrong(|x| x == a)]))
}

pub(super) type Made = (Vec<String>, Stored);

#[derive(Debug, Clone)]
pub(super) enum Val {
    Tensor(Tensor),
    Group(Rc<Vec<(String, Val)>>),
    /// What the layers give beside the values that they pass on.
    Stacked(Stack),
    /// The mistake has been reported.
    Unknown,
}

pub(super) fn same_axes(a: &[String], b: &[String]) -> bool {
    a.len() == b.len() && a.iter().all(|x| b.contains(x))
}

impl Val {
    /// Calls `f` with each tensor and its path: `p.attn.q`.
    pub(super) fn leaves(&self, path: &str, f: &mut dyn FnMut(&str, &Tensor)) {
        match self {
            Val::Tensor(t) => f(path, t),
            Val::Group(g) => g.iter().for_each(|(n, v)| v.leaves(&format!("{path}.{n}"), f)),
            Val::Stacked(s) => s.all.iter().for_each(|v| v.leaves(path, f)),
            Val::Unknown => {}
        }
    }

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
        Tensor { id: 0, axes: strings(axes), elem: None, weight: None, unsaid: None, parts: vec![] }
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
