//! Expressions over the inputs of a program, equal ones once. `model` writes a model as such expressions, and `lines` the lines of a system, for
//! the comparison and for `whole`, which others use.

mod lines;
pub(crate) mod model;
mod whole;

pub(crate) use lines::{Lines, MOVES};
pub use whole::Whole;

use std::collections::HashMap;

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

#[derive(Debug, Default)]
pub(crate) struct Exprs {
    all: Vec<Expr>,
    ids: HashMap<Expr, Id>,
}

impl Exprs {
    pub(crate) fn add(&mut self, e: Expr) -> Id {
        *self.ids.entry(ordered(e)).or_insert_with_key(|e| {
            self.all.push(e.clone());
            self.all.len() - 1
        })
    }

    /// The number of an expression that is there.
    pub(crate) fn find(&self, e: Expr) -> Option<Id> {
        self.ids.get(&ordered(e)).copied()
    }

    pub(crate) fn get(&self, id: Id) -> &Expr {
        &self.all[id]
    }

    pub(crate) fn all(&self) -> &[Expr] {
        &self.all
    }
}

/// Axes have names, so the order of the factors of a product, of two values of which one is the larger, and of the axes that are summed, does not matter.
fn ordered(mut e: Expr) -> Expr {
    if matches!(e.op.as_str(), "matmul" | "mul" | "add" | "maximum" | "minimum") {
        e.reads.sort_unstable();
        e.attrs.sort_unstable();
    }
    e
}

pub(crate) fn text(all: &[impl ToString]) -> Vec<String> {
    all.iter().map(|x| x.to_string()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
