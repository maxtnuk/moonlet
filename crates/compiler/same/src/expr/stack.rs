//! One value for each entry of an axis, put together: the results of all rounds of a loop.
//!
//! The IR has no instruction that makes a new axis, so the model multiplies each value by a 1 that has an axis with one entry, and
//! joins these:
//!
//! ```text
//! part = outer(one, y_l0)          one : {tok_1:1}
//! part_2 = outer(one, y_l1)
//! all = join part, part_2 {tok_1, tok_1 → tok}
//! ```
//!
//! `all` is the stack of `y_l0` and `y_l1` along `tok`. One entry of it is the value that it was made of: `all[tok=1]` is `y_l1`, however the model
//! or the system gets it.

use super::model::Origin;
use super::{Exprs, Id};
use moonlet_logical::flat::Flat;
use std::collections::HashMap;

/// An axis, and the value of each of its entries.
pub(crate) type Stack = (String, Vec<Id>);

/// What says that a value of the model is a stack.
pub(super) struct Stacks<'b, 'a> {
    pub(super) exprs: &'b Exprs,
    pub(super) flat: &'a Flat,
    pub(super) origins: &'b HashMap<Id, Origin<'a>>,
}

impl Stacks<'_, '_> {
    /// All stacks of the model. `exprs` has nothing but the model yet.
    pub(super) fn all(&self) -> HashMap<Stack, Id> {
        (0..self.exprs.all().len()).filter_map(|id| Some((self.of(id)?, id))).collect()
    }

    /// If `id` is a stack.
    pub(super) fn of(&self, id: Id) -> Option<Stack> {
        let e = self.exprs.get(id);
        let (to, from) = e.attrs.split_last().filter(|_| e.op == "join")?;
        let all = e.reads.iter().zip(from).map(|(part, axis)| self.entry_of(*part, axis)).collect::<Option<_>>()?;
        Some((to.clone(), all))
    }

    /// The value that `part` is with a new axis `axis` of one entry.
    fn entry_of(&self, part: Id, axis: &str) -> Option<Id> {
        let (exprs, e) = (self.exprs, self.exprs.get(part));
        let [a, b] = e.reads[..] else { return None };
        let axes = |id: Id| self.origins.get(&id).map(|o| &o.value.axes);
        let size = |n: Option<usize>| n.or_else(|| self.flat.sizes.iter().find(|(a, _)| a == axis).map(|x| x.1));
        let is_one = |id: Id| exprs.number(id) == Some(1) && matches!(&axes(id).map(|x| &x[..]), Some([(a, n)]) if a == axis && size(*n) == Some(1));
        let other = if is_one(a) { b } else if is_one(b) { a } else { return None };
        let fits = e.op == "mul" && exprs.get(other).elem == e.elem && axes(other)?.iter().all(|(a, _)| a != axis);
        fits.then_some(other)
    }
}

#[cfg(test)]
mod tests {
    use crate::expr::{Exprs, Model};
    use moonlet_logical::{flatten, Flat};
    use test_case::test_case;

    fn flat(text: &str) -> Flat {
        flatten(&text.parse().unwrap(), Default::default()).unwrap().0
    }

    const LAYERS: &str = "g(x, w):\n  y = x * w\n  return y, silu(y)\n\nf(x : {h:4}, w : {t:3, h}):\n  last, all = repeat g over t (x ; w)\n  return all\n";
    /// The same with an axis `a` whose size and number can be another one.
    fn by_hand(size: usize, one: &str) -> String {
        format!("f(x : {{h:4}}, y : {{h}}, o : {{a:{size}}}):\n  one = convert(position(a) {one}, to=f32)\n  return join(outer(one, x), outer(one, y), a, a -> t)\n")
    }

    /// The axis, and the names of the values in it.
    #[test_case(LAYERS => vec!["t: g_l0_2 g_l1_2 g_l2_2"]; "all layers of a repeat")]
    #[test_case(&by_hand(1, "+ 1") => vec!["t: x y"]; "written by hand")]
    #[test_case(&by_hand(1, "+ 2") => Vec::<String>::new(); "times 2")]
    #[test_case(&by_hand(2, "* 0 + 1") => Vec::<String>::new(); "every value twice")]
    #[test_case(&by_hand(1, "+ 1").replace("x : {h:4}", "x : {a, h:4}").replace("outer(one, x)", "one * x") => Vec::<String>::new(); "times a value that has the axis")]
    #[test_case("f(x : {n:3, h:4}, y : {n, h}, o : {a:1}):\n  one = position(a) + 1\n  return join(x[n=one], y[n=one], a, a -> t)\n" => Vec::<String>::new(); "entry 1 of a table")]
    #[test_case("f(x : {a:1, h:4}, y : {a, h}):\n  return join(x, y, a, a -> t)\n" => Vec::<String>::new(); "values that have the axis")]
    fn stacks(model: &str) -> Vec<String> {
        let (mut exprs, flat) = (Exprs::default(), flat(model));
        let m = Model::read(&mut exprs, &flat, "f").unwrap();
        let name = |id: &usize| m.origins[id].name.clone();
        m.stacks.keys().map(|(a, all)| format!("{a}: {}", all.iter().map(name).collect::<Vec<_>>().join(" "))).collect()
    }
}
