//! `cut` and `join`: some neighbouring cells of an axis as a value of their own, and values one after the other along an axis.
//!
//! | Line | Result |
//! |---|---|
//! | `cut m[tok/chip, mix] mix→post:4 from=2` | the cells 2 to 5 of `mix`, as `{tok:8/chip, post:4}` |
//! | `join near[win, hd/chip], far[pick, hd/chip] win,pick→at` | the cells of `win`, then those of `pick`, as `{at:7, hd:2/chip}` |

use super::{Attr, Op};
use crate::dtype::Elem;
use crate::rule::Rule;
use crate::types::{Axis, Name, Size, Type};
use crate::verify::{Expected, InferredResult, State, Stored};
use crate::text::counted::counted;

impl Op {
    /// The axis, the new one with its size, and the first cell.
    fn cut_of(&self) -> Option<(&Name, &Name, usize, u64)> {
        let Attr::Cut { from, to, size } = self.attr("").ok()? else { return None };
        Some((from, to, *size, self.number("from").ok()?))
    }

    /// An axis for every operand, and the new one.
    fn join_of(&self) -> Option<(&[Name], &Name)> {
        let Attr::Join { from, to } = self.attr("").ok()? else { return None };
        Some((from, to))
    }

    pub(super) fn cut(&self, made: &[&Type], t: &mut InferredResult) -> Option<Expected> {
        let (from, to, size, first) = self.cut_of()?;
        let mut s = t.whole(&self.operands[0], made[0])?;
        let Some(at) = s.axes.iter().position(|a| a.name == *from).filter(|_| s.axis(to).is_none()) else {
            t.bad(Rule::CT1, format!("`{from}` must be in the input and `{to}` must not: `{s}`"));
            return None;
        };
        let old = &s.axes[at];
        if !old.is_whole() {
            t.bad(Rule::CT1, format!("the axis that is cut, `{from}`, must be neither split nor padded: `{s}`"));
        }
        if size == 0 {
            t.bad(Rule::CT1, format!("`{to}` must have at least one cell"));
        }
        match old.size {
            Size::Exact(n) if first.checked_add(size as u64).is_none_or(|end| end > n as u64) => {
                t.bad(Rule::CT1, format!("`{from}` has {}, so there are no {size} from cell {first} on, counted from 0", counted(n, "cell")));
            }
            size if size.bound().is_some() => t.bad(Rule::CT1, format!("the size of `{from}` is known only when the program starts, so it may not have the cells from {first} on")),
            _ => {}
        }
        s.axes[at] = Axis { name: to.clone(), size: Size::Exact(size), split: vec![] };
        Some(Expected::Exact(s))
    }

    pub(super) fn join(&self, made: &[&Type], t: &mut InferredResult) -> Option<Expected> {
        let (from, to) = self.join_of()?;
        if from.len() != self.operands.len() {
            t.bad(Rule::JN1, format!("every operand needs the name of its axis before the arrow: {}, {}", counted(self.operands.len(), "operand"), counted(from.len(), "name")));
            return None;
        }
        // all operands are looked at, also if the first one is wrong
        let inputs: Vec<Option<State>> = self.operands.iter().zip(made).map(|(x, m)| t.whole(x, m)).collect();
        let mut inputs: Vec<State> = inputs.into_iter().collect::<Option<_>>()?;
        let mut place = 0;
        let mut sizes = vec![];
        for (k, (s, axis)) in inputs.iter_mut().zip(from).enumerate() {
            let Some(at) = s.axes.iter().position(|a| a.name == *axis).filter(|_| s.axis(to).is_none()) else {
                t.bad(Rule::JN1, format!("`{axis}` must be in `{}` and `{to}` must not: `{s}`", self.operands[k].value));
                return None;
            };
            if !s.axes[at].is_whole() {
                t.bad(Rule::JN1, format!("an axis that is joined, `{axis}`, must be neither split nor padded: `{s}`"));
            }
            if s.axes[at].size.bound().is_some() {
                t.bad(Rule::JN1, format!("not supported yet: the size of `{axis}` is known only when the program starts, so that of `{to}` is not known either: `{s}`"));
                return None;
            }
            if k == 0 {
                place = at;
            }
            sizes.push(s.axes.remove(at).size.cells());
        }
        let (first, others) = inputs.split_first()?;
        let mut s = first.clone();
        for (k, o) in others.iter().enumerate() {
            if first.axes.len() != o.axes.len() || o.axes.iter().any(|a| first.axis(&a.name).is_none()) {
                let names = |s: &State| format!("[{}]", crate::verify::join(s.axes.iter().map(|a| &a.name)));
                t.bad(Rule::JN1, format!("the operands must have the same axes besides those that are joined, but `{}` has `{}` and `{}` has `{}`", self.operands[0].value, names(first), self.operands[k + 1].value, names(o)));
                return None;
            }
            t.match_axes(first, o, Rule::JN1);
            s.owner = t.owners(&s, o);
        }
        // a size that is not known stays so
        let size = match sizes.into_iter().collect::<Option<Vec<usize>>>() {
            None => Size::Unknown,
            Some(all) => match all.into_iter().try_fold(0usize, usize::checked_add) {
                Some(n) => Size::Exact(n),
                None => {
                    t.bad(Rule::JN1, format!("the size of `{to}` is too large"));
                    return None;
                }
            },
        };
        s.axes.insert(place, Axis { name: to.clone(), size, split: vec![] });
        Some(Expected::Exact(s))
    }

    /// Cells that share a scale stay together, so a `cut` along them begins with a whole group. DT3 says that it also ends with one.
    pub(super) fn elem_of_cut(&self, made: &Type, t: &mut InferredResult) -> Stored {
        let old = &made.elem;
        let Some((from, to, _, first)) = self.cut_of().filter(|(from, ..)| old.along.as_ref() == Some(*from)) else { return Stored::As(old.clone()) };
        let block = old.dtype.block_size();
        if !first.is_multiple_of(block as u64) {
            t.bad_with(Rule::DT3, format!("{block} cells of `{}` along `{from}` share a scale, and they must stay together, but cell {first} is inside of a group", old.dtype.name()), "convert the value to another element type before it is cut".to_string());
            return Stored::Any;
        }
        Stored::As(Elem { along: Some(to.clone()), ..old.clone() })
    }

    /// All operands have one element type. Where groups of cells are along the axes that are joined, they are along the new one after it.
    pub(super) fn elem_of_join(&self, made: &[&Type], t: &mut InferredResult) -> Stored {
        let Some((from, to)) = self.join_of().filter(|(from, _)| from.len() == made.len()) else { return Stored::Any };
        let after = |k: usize| {
            let e = &made[k].elem;
            if e.along.as_ref() == Some(&from[k]) { Elem { along: Some(to.clone()), ..e.clone() } } else { e.clone() }
        };
        let first = after(0);
        if let Some(k) = (1..made.len()).find(|k| after(*k) != first) {
            t.bad_with(Rule::DT5, format!("the operands must have one element type, but `{}` is `{}` and `{}` is `{}`", self.operands[0].value, made[0].elem, self.operands[k].value, made[k].elem), "convert one of them, and read what that makes".to_string());
            return Stored::Any;
        }
        if first.dtype.has_single_scale() {
            t.bad_with(Rule::DT5, format!("all cells of a value of the type `{first}` share a scale, and the operands can have different ones"), "convert each of them to another element type, and read what that makes".to_string());
            return Stored::Any;
        }
        Stored::As(first)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// What is wrong.
    fn says(op: &str, types: &[&str]) -> String {
        let types: Vec<Type> = types.iter().map(|t| t.parse().unwrap()).collect();
        let t = op.parse::<Op>().unwrap().infer_result(&types.iter().collect::<Vec<_>>());
        t.broken.iter().map(|r| format!("{} {}{}", r.rule, r.detail, r.help.as_ref().map_or(String::new(), |h| format!(" / {h}")))).collect::<Vec<_>>().join(", ")
    }

    #[test_case("a→b:4 from=0" => ""; "the beginning")]
    #[test_case("a→b:4 from=4" => ""; "the end")]
    #[test_case("a→b:8 from=0" => ""; "all")]
    #[test_case("a→b:4 from=5" => "CT1 `a` has 8 cells, so there are no 4 from cell 5 on, counted from 0"; "one cell too far")]
    #[test_case("a→b:1 from=18446744073709551615" => "CT1 `a` has 8 cells, so there are no 1 from cell 18446744073709551615 on, counted from 0"; "a very large number")]
    #[test_case("a→b:0 from=0" => "CT1 `b` must have at least one cell"; "nothing")]
    fn cells_of_a_cut(attrs: &str) -> String {
        says(&format!("cut x[a, h/chip] {attrs}"), &["{a:8, h:4/chip} f64"])
    }

    #[test_case(["win, h/chip", "h/chip, pick"], ["{win:4, h:4/chip} f64", "{h:4/chip, pick:3} f64"], "win,pick" => ""; "axes in another order")]
    #[test_case(["a, h", "a, h"], ["{a:4, h:4} f64", "{a:3, h:4} f64"], "a,a" => ""; "axes of one name")]
    #[test_case(["a, h", "b"], ["{a:4, h:4} f64", "{b:3} f64"], "a,b" => "JN1 the operands must have the same axes besides those that are joined, but `x` has `[h]` and `y` has `[]`"; "an axis that one operand lacks")]
    #[test_case(["a, h", "b, h/chip"], ["{a:4, h:4} f64", "{b:3, h:4/chip} f64"], "a,b" => "JN1 axis `h` must have the same size and split in both inputs, found `h:4` and `h:4/chip`"; "another split")]
    #[test_case(["a", "b"], ["{a:4} f64", "{b:3} f32"], "a,b" => "DT5 the operands must have one element type, but `x` is `f64` and `y` is `f32` / convert one of them, and read what that makes"; "other element types")]
    #[test_case(["a", "b"], ["{a:4} f64", "{b:3} f64"], "a" => "JN1 every operand needs the name of its axis before the arrow: 2 operands, 1 name"; "an operand without an axis")]
    fn operands_of_a_join(read: [&str; 2], types: [&str; 2], from: &str) -> String {
        says(&format!("join x[{}], y[{}] {from}→at", read[0], read[1]), &types)
    }
}
