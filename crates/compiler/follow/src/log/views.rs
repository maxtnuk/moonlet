//! Which tensors of a rank have the same cells, and where: a write to one of them changes all others.
//!
//! ```text
//! v = torch.zeros(4)       the first tensor of its memory
//! a = v[2]                 v, select(dim=0, index=2)
//! a += x                   v is now v with a in the cell 2
//! b = v.view(2, 2)[1]      v, view(2, 2), select(dim=0, index=1): its cell 0 is a
//! ```
//!
//! A write through a tensor whose way from the first one is not known is not followed, and then nothing is known of the others.

use std::collections::HashMap;
use std::rc::Rc;
use crate::log::{Call, Tensor};

/// An operation that gives the cells of its operand another shape, or some of them.
#[derive(Debug, Clone)]
pub(crate) struct View {
    pub(crate) call: Rc<Call>,
    pub(crate) outs: Rc<Vec<Rc<Tensor>>>,
    pub(crate) which: usize,
}

impl View {
    /// The tensor that it takes the cells from.
    pub(crate) fn of(&self) -> Option<&Rc<Tensor>> {
        self.call.args.first()?.1.tensor()
    }
}

/// How a tensor comes from the first one of its memory.
#[derive(Debug, Clone)]
pub(crate) struct Path {
    pub(crate) first: Rc<Tensor>,
    pub(crate) views: Vec<View>,
}

/// The paths of the tensors of one rank, by their numbers.
#[derive(Debug, Default)]
pub(crate) struct Views(HashMap<usize, Path>);

/// Whether an operation that writes to a tensor changes which cells that has, and not what is in them.
fn changes_the_view(op: &str) -> bool {
    let plain = op.trim_end_matches('_');
    only_views(plain) || ["resize", "set", "as_strided", "swap"].iter().any(|w| plain.trim_start_matches('_').starts_with(w))
}

impl Views {
    /// `None` too if the tensor has other memory by now.
    pub(crate) fn path(&self, t: &Tensor) -> Option<&Path> {
        self.0.get(&t.id).filter(|p| p.first.memory == t.memory)
    }

    /// A tensor that is not made by an operation. `alone`: no other tensor has its memory.
    pub(crate) fn begin(&mut self, t: &Rc<Tensor>, alone: bool) {
        if self.path(t).is_none() {
            self.0.remove(&t.id);
            if alone {
                self.0.insert(t.id, Path { first: t.clone(), views: vec![] });
            }
        }
    }

    /// After an operation. `alone` says of a tensor whether no other one has its memory.
    pub(crate) fn made(&mut self, call: &Call, outs: &[Rc<Tensor>], alone: impl Fn(&Tensor) -> bool) {
        let op = call.op.split_once("::").map_or(call.op.as_str(), |x| x.1);
        let written = call.written();
        if changes_the_view(op) {
            for t in &written {
                if let Some(first) = self.0.remove(&t.id).map(|p| p.first.id) {
                    self.0.retain(|_, p| p.first.id != first);
                }
            }
        }
        let from = call.args.first().and_then(|a| a.1.tensor());
        let view = only_views(op).then(|| from.and_then(|x| Some((x, self.path(x)?.clone())))).flatten();
        let all = Rc::new(outs.to_vec());
        // an operation can give back its operand
        let same = |t: &Tensor| call.args.iter().flat_map(|a| a.1.tensors()).any(|(x, _)| x.id == t.id);
        for (which, t) in outs.iter().enumerate() {
            if written.iter().any(|w| w.id == t.id) || same(t) && self.path(t).is_some() {
                continue;
            }
            self.0.remove(&t.id);
            match &view {
                Some((x, path)) if x.memory == t.memory => {
                    let mut path = path.clone();
                    path.views.push(View { call: Rc::new(call.clone()), outs: all.clone(), which });
                    self.0.insert(t.id, path);
                }
                _ => self.begin(t, alone(t)),
            }
        }
    }
}

/// Operations that give the same cells with another shape.
pub(crate) const VIEWS: [&str; 19] = [
    "view", "_unsafe_view", "reshape", "t", "transpose", "permute", "unsqueeze", "unsqueeze_", "squeeze", "squeeze_", "clone", "contiguous", "detach", "alias", "flatten", "lift_fresh", "_reshape_alias", "wait_tensor",
    "_wrap_tensor_autograd",
];

/// Whether an operation only makes another tensor for cells, so that it does not matter when they are written.
pub(crate) fn only_views(op: &str) -> bool {
    matches!(op, "view" | "_unsafe_view" | "t" | "transpose" | "permute" | "unsqueeze" | "squeeze" | "detach" | "alias" | "_reshape_alias" | "slice" | "select" | "split" | "split_with_sizes" | "unbind" | "expand")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::log::Event;
    use test_case::test_case;

    /// For each tensor the first one, and the operations since.
    fn paths(lines: &str) -> Vec<String> {
        let log = crate::log::parse::parse("r", &format!("moonlet log 1\nrank 0 of 1\n{lines}")).unwrap();
        let (mut views, mut seen): (Views, Vec<Rc<Tensor>>) = Default::default();
        for e in log.events {
            let Event::Op { call, out } = e else { panic!("{e:?}") };
            let outs: Vec<Rc<Tensor>> = out.tensors().into_iter().map(|t| t.0.clone()).collect();
            views.made(&call, &outs, |t| seen.iter().all(|s| s.memory != t.memory || s.id == t.id));
            for t in outs {
                seen.retain(|s| s.id != t.id);
                seen.push(t);
            }
        }
        seen.sort_by_key(|t| t.id);
        seen.iter().map(|t| views.path(t).map_or("?".into(), |p| [vec![format!("%{}", p.first.id)], p.views.iter().map(|v| format!("{}.{}", v.call.op, v.which)).collect()].concat().join(" "))).collect()
    }

    const ZEROS: &str = "aten::zeros(size=[4], dtype=none) -> %1:float32[4]&1 @ f.py:1\n";

    #[test_case("aten::view(self=%1, size=[2, 2]) -> %2:float32[2,2]&1 @ f.py:2\naten::unbind(self=%2, dim=0) -> [%3:float32[2]&1, %4:float32[2]&1] @ f.py:3\n"
        => vec!["%1", "%1 aten::view.0", "%1 aten::view.0 aten::unbind.0", "%1 aten::view.0 aten::unbind.1"]; "views of a view")]
    #[test_case("aten::add_(self=!%1, other=1, alpha=1) -> %1 @ f.py:2\n" => vec!["%1"]; "a write")]
    #[test_case("aten::clone(self=%1, memory_format=none) -> %2:float32[4]&2 @ f.py:2\n" => vec!["%1", "%2"]; "a copy")]
    #[test_case("aten::lift_fresh(self=%1) -> %1 @ f.py:2\n" => vec!["%1"]; "the same tensor once more")]
    #[test_case("aten::diagonal(self=%1) -> %2:float32[2]&1 @ f.py:2\n" => vec!["%1", "?"]; "another way to the same memory")]
    #[test_case("aten::view(self=%1, size=[2, 2]) -> %2:float32[2,2]&1 @ f.py:2\naten::t_(self=!%2) -> %2 @ f.py:3\n" => vec!["?", "?"]; "one that is turned in place")]
    #[test_case("aten::view(self=%1, size=[2, 2]) -> %2:float32[2,2]&1 @ f.py:2\naten::unsqueeze_(self=!%1, dim=0) -> %1:float32[1,4]&1 @ f.py:3\n" => vec!["?", "?"]; "one that gets another shape")]
    #[test_case("aten::view(self=%1, size=[2, 2]) -> %2:float32[2,2]&1 @ f.py:2\naten::set_(self=!%1, source=%2) -> %1:float32[4]&7 @ f.py:3\n" => vec!["?", "?"]; "one that gets other memory")]
    fn where_the_cells_are(lines: &str) -> Vec<String> {
        paths(&format!("{ZEROS}{lines}"))
    }
}
