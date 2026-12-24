//! Expressions over the inputs of a program, equal ones once. `model` writes a model as such expressions, and `lines` the lines of a system, for
//! the comparison and for `whole`, which others use.

mod lines;
mod model;
mod moved;
mod number;
mod stack;
mod whole;

pub(crate) use lines::{attrs, Lines, MOVES};
pub(crate) use model::{Made, Model, Origin};
pub(crate) use stack::Stack;
pub use whole::Whole;

use std::collections::{BTreeSet, HashMap, HashSet};

/// The number of an expression.
pub type Id = usize;

/// One computation. Two are equal if they do the same with the same.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Expr {
    /// The name of the instruction, or `input`.
    pub op: String,
    /// In a form that does not depend on how either side writes them: `over=h`, but only the axes of a `matmul`, a `rename`, an
    /// `unflatten` (`f`, `a:2`, `b:4`) and a `flatten`.
    pub attrs: Vec<String>,
    pub reads: Vec<Id>,
    /// Which one, of an instruction with several results.
    pub result: usize,
    pub elem: String,
}

impl Expr {
    /// The instruction of an expression that is an input.
    const INPUT: &str = "input";

    pub(crate) fn input(name: &str, elem: String) -> Expr {
        Expr { op: Expr::INPUT.into(), attrs: vec![name.into()], reads: vec![], result: 0, elem }
    }

    /// One entry of an axis. The entry of a layer is this too, whoever takes it.
    pub(crate) fn select(of: Id, axis: &str, index: usize, elem: String) -> Expr {
        Expr { op: "select".into(), attrs: vec![format!("axis={axis}"), format!("index={index}")], reads: vec![of], result: 0, elem }
    }

    /// Which entry of which axis, if it is one.
    pub(crate) fn selected(&self) -> Option<(&str, i64)> {
        let ("select", [axis, index]) = (self.op.as_str(), &self.attrs[..]) else { return None };
        Some((axis.strip_prefix("axis=")?, index.strip_prefix("index=")?.parse().ok()?))
    }

    /// The name of the input that it is, if it is one.
    pub(crate) fn input_name(&self) -> Option<&str> {
        (self.op == Expr::INPUT).then(|| self.attrs[0].as_str())
    }

    /// Axes have names, so the order of the factors of a product, of two values of which one is the larger, and of the axes that are summed, does not matter.
    pub(crate) fn any_order(&self) -> bool {
        matches!(self.op.as_str(), "matmul" | "mul" | "add" | "maximum" | "minimum")
    }

    fn ordered(mut self) -> Expr {
        if self.any_order() {
            self.reads.sort_unstable();
            self.attrs.sort_unstable();
        }
        self
    }
}

#[derive(Debug, Default)]
pub(crate) struct Exprs {
    all: Vec<Expr>,
    /// Of each: the number that all of its cells are, if that is known.
    numbers: Vec<Option<i64>>,
    ids: HashMap<Expr, Id>,
}

impl Exprs {
    pub(crate) fn add(&mut self, e: Expr) -> Id {
        let e = match self.swapped(&e) {
            Some((first, then)) => Expr { reads: vec![self.add(first)], ..then },
            None => e.ordered(),
        };
        if let Some(id) = self.ids.get(&e) {
            return *id;
        }
        self.numbers.push(self.count(&e));
        self.all.push(e.clone());
        self.ids.insert(e, self.all.len() - 1);
        self.all.len() - 1
    }

    /// The number that all cells of an expression are, if that is known.
    pub(crate) fn number(&self, id: Id) -> Option<i64> {
        self.numbers[id]
    }

    /// The number of an expression that is there.
    pub(crate) fn find(&self, e: Expr) -> Option<Id> {
        if let Some((first, then)) = self.swapped(&e) {
            return self.find(Expr { reads: vec![self.find(first)?], ..then });
        }
        self.ids.get(&e.ordered()).copied()
    }

    /// An entry of an entry, along the axes in the order of their names: entry 1 of `n` of entry 0 of `m` is entry 0 of `m` of entry 1 of `n`. `None` if
    /// `e` is that already, or something else.
    fn swapped(&self, e: &Expr) -> Option<(Expr, Expr)> {
        let of = self.all.get(*e.reads.first()?).filter(|of| of.op == "select" && e.op == "select" && e.attrs[0] < of.attrs[0])?;
        Some((Expr { reads: of.reads.clone(), ..e.clone() }, of.clone()))
    }

    pub(crate) fn get(&self, id: Id) -> &Expr {
        &self.all[id]
    }

    pub(crate) fn all(&self) -> &[Expr] {
        &self.all
    }

    /// What is computed for `made`, without what is only needed for `given`. In the order of the computation.
    pub(crate) fn between(&self, given: &HashSet<Id>, made: &[Id]) -> BTreeSet<Id> {
        let (mut all, mut next) = (BTreeSet::new(), made.to_vec());
        while let Some(id) = next.pop() {
            if all.insert(id) && !given.contains(&id) {
                next.extend(&self.get(id).reads);
            }
        }
        all
    }

    /// If `made` does not follow from what is given: the value nearest to that which is missing, or `made` itself if nothing is there.
    pub(crate) fn missing(&self, given: &HashSet<Id>, made: Id, between: &BTreeSet<Id>) -> Option<Id> {
        let mut follows = given.clone();
        for id in between {
            let e = self.get(*id);
            // an input follows from nothing, but `position` reads nothing either
            if e.op != Expr::INPUT && e.reads.iter().all(|r| follows.contains(r)) {
                follows.insert(*id);
            }
        }
        if follows.contains(&made) {
            return None;
        }
        // down as long as the other inputs of the computation are there
        let (mut at, mut missing) = (made, made);
        loop {
            let (there, not): (Vec<Id>, Vec<Id>) = self.get(at).reads.iter().partition(|r| follows.contains(r));
            match not[..] {
                [only] if there.is_empty() => at = only,
                [first, ..] if !there.is_empty() => (at, missing) = (first, first),
                _ => return Some(missing),
            }
        }
    }
}

pub(crate) fn text(all: &[impl ToString]) -> Vec<String> {
    all.iter().map(|x| x.to_string()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    fn e(op: &str, attrs: &[&str], reads: &[Id]) -> Expr {
        Expr { op: op.into(), attrs: text(attrs), reads: reads.to_vec(), result: 0, elem: "f32".into() }
    }

    #[test]
    fn when_the_order_matters() {
        let mut all = Exprs::default();
        let (x, y) = (all.add(e("input", &["x"], &[])), all.add(e("input", &["y"], &[])));
        assert_eq!(all.add(e("add", &[], &[x, y])), all.add(e("add", &[], &[y, x])));
        assert_eq!(all.add(e("maximum", &[], &[x, y])), all.add(e("maximum", &[], &[y, x])));
        assert_eq!(all.add(e("minimum", &[], &[x, y])), all.add(e("minimum", &[], &[y, x])));
        assert_ne!(all.add(e("sub", &[], &[x, y])), all.add(e("sub", &[], &[y, x])));
        assert_eq!(all.add(e("matmul", &["a", "b"], &[x, y])), all.add(e("matmul", &["b", "a"], &[y, x])));
        assert_eq!(all.find(e("add", &[], &[y, x])), Some(all.add(e("add", &[], &[x, y]))));
        assert_eq!(all.find(e("add", &[], &[x, x])), None);
        // these are not symmetric: the table and the row numbers, and the axis that counts most
        assert_ne!(all.add(e("lookup", &["a"], &[x, y])), all.add(e("lookup", &["a"], &[y, x])));
        assert_ne!(all.add(e("flatten", &["a", "b", "c"], &[x])), all.add(e("flatten", &["b", "a", "c"], &[x])));
    }

    /// Entries along several axes, whichever is taken first.
    #[test]
    fn an_entry_of_an_entry() {
        let mut all = Exprs::default();
        let x = all.add(e("input", &["x"], &[]));
        let taken = |all: &mut Exprs, axes: &[(&str, usize)]| axes.iter().fold(x, |of, (axis, k)| all.add(Expr::select(of, axis, *k, "f32".into())));
        let want = taken(&mut all, &[("a", 0), ("b", 1), ("c", 2)]);
        for axes in [[("c", 2), ("b", 1), ("a", 0)], [("b", 1), ("c", 2), ("a", 0)], [("c", 2), ("a", 0), ("b", 1)]] {
            assert_eq!(taken(&mut all, &axes), want, "{axes:?}");
        }
        assert_ne!(taken(&mut all, &[("c", 2), ("b", 0), ("a", 1)]), want);
        let b = all.add(Expr::select(x, "b", 1, "f32".into()));
        let ab = all.add(Expr::select(b, "a", 0, "f32".into()));
        assert_eq!(all.find(Expr::select(b, "a", 0, "f32".into())), Some(ab));
        assert_eq!(all.find(Expr::select(b, "a", 3, "f32".into())), None);
    }

    /// `y = silu(x)`, `z = y * w`, `v = z + position`: what is missing is as near to the result as what is there allows.
    #[test_case(&["x", "w"], "v" => (vec!["x", "w", "y", "z", "p", "v"], None); "all inputs")]
    #[test_case(&["y", "w"], "z" => (vec!["w", "y", "z"], None); "nothing before what is given")]
    #[test_case(&["y"], "z" => (vec!["w", "y", "z"], Some("w")); "an input")]
    #[test_case(&["w"], "z" => (vec!["x", "w", "y", "z"], Some("y")); "a value, not the input behind it")]
    #[test_case(&["w"], "y" => (vec!["x", "y"], Some("y")); "nothing that it is computed from")]
    #[test_case(&[], "p" => (vec!["p"], None); "the numbers of an axis need nothing")]
    fn what_a_value_needs(given: &[&str], made: &str) -> (Vec<&'static str>, Option<&'static str>) {
        const NAMES: [&str; 6] = ["x", "w", "y", "z", "p", "v"];
        let mut all = Exprs::default();
        for (op, reads) in [("x", vec![]), ("w", vec![]), ("silu", vec![0]), ("mul", vec![2, 1]), ("position", vec![]), ("add", vec![3, 4])] {
            all.add(if op.len() == 1 { Expr::input(op, "f32".into()) } else { e(op, &[], &reads) });
        }
        let id = |n: &str| NAMES.iter().position(|m| *m == n).unwrap();
        let (given, made) = (given.iter().map(|n| id(n)).collect(), id(made));
        let between = all.between(&given, &[made]);
        (between.iter().map(|k| NAMES[*k]).collect(), all.missing(&given, made, &between).map(|k| NAMES[k]))
    }
}
