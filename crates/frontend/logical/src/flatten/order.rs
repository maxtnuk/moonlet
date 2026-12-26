//! The order of the axes of a result, as the head of its function says it.
//!
//! What a computation gives has its axes in an order that follows from its operands. If the head of the function that is placed says another
//! one, the cells are moved at the end:
//!
//! ```
//! let text = "\
//! turn(x : {tok:4, h:2}) -> {h, tok}:
//!   return silu(x)
//! ";
//! let (flat, _) = moonlet_logical::flatten(&text.parse().unwrap(), Default::default()).unwrap();
//! assert_eq!(flat.to_string(), "\
//! dim one_1:1
//!
//! turn(x : {tok:4, h:2} f32):
//!   turn_2 = silu(x)
//!   turn_position = position(one_1)
//!   turn_one = turn_position + 1
//!   turn_one_2 = convert(turn_one, to=f32)
//!   turn_table = outer(turn_one_2, turn_2)
//!   turn_position_2 = position(h)
//!   turn_none = turn_position_2 ⊙ 0
//!   turn = turn_table[one_1 = turn_none]
//!   return turn
//! ");
//! ```
//!
//! A lookup gives the axes of its numbers first, and then the others of the table. So the numbers have the axes that must come first. They
//! are all 0, the only entry of an axis that the value gets for this. What both sides have can be divided in any way, and the axis that is
//! looked up never is, so this needs no communication, whatever is divided.

use super::body::{Body, Claim, Scope, Wish, Work};
use super::value::{Tensor, Val};
use super::{Checker, Reported, Res};
use crate::flat::{Compute, LineName};
use crate::syntax::{Function, Pos, Type};
use moonlet::dtype::i32 as whole_numbers;

/// How many axes of `to` have to be in front, so that the others follow in the order that they have in `from`.
fn in_front(from: &[String], to: &[String]) -> usize {
    (0..to.len()).find(|&n| from.iter().filter(|a| !to[..n].contains(a)).eq(&to[n..])).unwrap_or(to.len())
}

/// The name for a result that has the cells of `t`, and what the lines of `g` call it. If `renamed`, the lines now mean the result by the name of
/// `t`, so it takes the name over, unless `t` is an input.
fn name_of(g: &Function, b: &mut Body, pos: Pos, t: &Tensor, renamed: bool) -> (Wish, Vec<LineName>) {
    let read = b.steps.iter().any(|s| s.reads.contains(&t.id));
    let old = &mut b.values[t.id];
    let made = Wish { claim: Claim::Made, ..old.wish.clone() };
    match old.wish.claim {
        _ if !renamed => (made, vec![]),
        // the input keeps its name, and next to it the result is called x.new
        Claim::Input => (made, vec![LineName { function: g.name.to_string(), name: old.wish.name.clone(), pos }]),
        // a line of the placement about this name is for all who read the value
        _ => (std::mem::replace(&mut old.wish, made), if read { old.written.clone() } else { std::mem::take(&mut old.written) }),
    }
}

impl Checker<'_> {
    /// The results of a function that is placed, with their axes in the order of its head. One that has it already stays as it is.
    pub(super) fn in_order(&mut self, g: &Function, b: &mut Body, sc: &Scope, results: Vec<Tensor>) -> Res<Vec<Tensor>> {
        let mut wanted = vec![None; results.len()];
        for ((ty, t), want) in g.returns.iter().zip(&results).zip(&mut wanted) {
            if let (Type::Shape(pos, ..), Val::Tensor(w)) = (ty, self.val(ty, sc, 0)?) {
                *want = (w.axes != t.axes).then_some((*pos, w.axes));
            }
        }
        // what is returned as it is keeps its name
        let kept: Vec<usize> = results.iter().zip(&wanted).filter(|(_, w)| w.is_none()).map(|(t, _)| t.id).collect();
        let all = results.into_iter().zip(wanted);
        all.map(|(t, w)| {
            let Some((pos, to)) = w else { return Ok(t) };
            let name = name_of(g, b, pos, &t, !kept.contains(&t.id));
            self.moved(b, sc, pos, &t, to, name)
        })
        .collect()
    }

    fn moved(&mut self, b: &mut Body, sc: &Scope, pos: Pos, t: &Tensor, to: Vec<String>, (wish, written): (Wish, Vec<LineName>)) -> Res<Tensor> {
        let line = Scope { line: format!("{}_", wish.name), prefix: String::new(), ..sc.clone() };
        let mut w = Work { parts: vec![].into_iter(), body: b, scope: &line, wish: None };
        let elem = self.computed(sc, pos, &[t])?;
        let (one, unit) = self.unit(&mut w, "one", t, pos, &elem)?;
        let axes = [vec![one.clone()], t.axes.clone()].concat();
        let table = self.tensor(&mut w, "table", pos, (axes, elem.clone()), vec![unit.id, t.id], |_, r| Compute::Outer(r[0].clone(), r[1].clone()))?;
        let mut zeros: Option<Tensor> = None;
        for axis in &to[..in_front(&t.axes, &to)] {
            let of = axis.clone();
            let position = self.tensor(&mut w, "position", pos, (vec![axis.clone()], whole_numbers()), vec![], move |_, _| Compute::Position { axis: of.clone() })?;
            zeros = Some(match zeros {
                None => {
                    let Val::Tensor(none) = self.by(&mut w, "scale", "none", pos, &position, 0.0)? else { return Err(Reported) };
                    self.whole(sc, w.body, &none, pos)?;
                    none
                }
                Some(z) => self.tensor(&mut w, "none", pos, (z.all_axes(&position), whole_numbers()), vec![z.id, position.id], |_, r| Compute::Outer(r[0].clone(), r[1].clone()))?,
            });
        }
        let zeros = zeros.expect("the order is another one, so an axis has to be in front");
        w.wish = Some(wish);
        let made = self.tensor(&mut w, "", pos, (to, elem), vec![table.id, zeros.id], move |_, r| Compute::Lookup { table: r[0].clone(), axis: one.clone(), ids: r[1].clone() })?;
        w.body.values[made.id].written = written;
        Ok(made)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flatten::tests::{read, strings, Grouped};
    use crate::{flatten, flatten_with, Options};
    use test_case::test_case;

    #[test_case("a b c", "a b c" => 0; "nothing to do")]
    #[test_case("a b c", "b a c" => 1; "one goes to the front")]
    #[test_case("a b c", "a c b" => 2; "one goes to the second place")]
    #[test_case("a b c", "c b a" => 2; "all turned round")]
    #[test_case("a b c d", "d a b c" => 1; "the last one first")]
    fn axes_in_front(from: &str, to: &str) -> usize {
        let axes = |t: &str| strings(&t.split(' ').collect::<Vec<_>>());
        in_front(&axes(from), &axes(to))
    }

    /// The results with their axes, and the names that the lines give them.
    fn results(model: &str) -> Vec<String> {
        let flat = flatten(&read(&format!("dim t:4, h:2\n{model}")), Options::default()).unwrap().0;
        // the text can be read again, and has no head that says an order
        assert_eq!(flatten(&read(&flat.to_string()), Options::default()).unwrap().0.to_string(), flat.to_string());
        let f = flat.functions.last().unwrap();
        let steps = || f.steps.iter().flat_map(|s| s.outputs.iter().zip(&s.written));
        let of = |r: &String| {
            let names = steps().filter(|(v, _)| v.name == *r).flat_map(|(_, w)| w.0.iter().map(|n| n.name.as_str())).collect::<Vec<_>>().join(" ");
            let axes = f.inputs.iter().map(|i| &i.value).chain(steps().map(|(v, _)| v)).find(|v| v.name == *r).unwrap().axes.iter().map(|a| a.0.as_str()).collect::<Vec<_>>().join(" ");
            format!("{r}: {axes} ({names})")
        };
        f.returns.iter().map(of).collect()
    }

    #[test_case("f(x : {t, h}) -> {h, t}:\n  y = silu(x)\n  return y\n" => strings(&["y: h t (y)"]); "the result has the name")]
    #[test_case("f(x : {t, h}) -> {h, t}, {t, h}:\n  y = silu(x)\n  return y, y\n" => strings(&["y_2: h t ()", "y: t h (y)"]); "what is returned as it is keeps the name")]
    #[test_case("f(x : {t, h}) -> {h, t}, {h, t}:\n  y = silu(x)\n  return y, x\n" => strings(&["y: h t (y)", "x_2: h t (x)"]); "an input")]
    #[test_case("f(x : {t, h}) -> {t, h}:\n  y = silu(x)\n  return y\n" => strings(&["y: t h (y)"]); "the order is that already")]
    #[test_case("f(x : {t, h}):\n  return g(x)\ng(x) -> {h, t}:\n  y = silu(x)\n  return y\n" => strings(&["g_y: t h (y)"]); "a function that is called says only which axes there are")]
    #[test_case("f(x : {t, h}, w : {l:2, h}) -> {h, t}:\n  return repeat g over l (x, w)\ng(x, w) -> {h, t}:\n  return x * w\n" => strings(&["f: h t ()"]); "one that is repeated too")]
    fn order_and_names(model: &str) -> Vec<String> {
        results(model)
    }

    /// Who else reads the value keeps the name of the line, because the placement can say something about it.
    #[test_case("silu(x)" => 1; "nobody else")]
    #[test_case("silu(y)" => 2; "another line")]
    fn values_with_the_name(z: &str) -> usize {
        let model = format!("dim t:4, h:2\nf(x : {{t, h}}) -> {{h, t}}, {{t, h}}:\n  y = exp(x)\n  z = {z}\n  return y, z\n");
        let flat = flatten(&read(&model), Options::default()).unwrap().0;
        flat.functions[0].steps.iter().flat_map(|s| &s.written).flat_map(|w| &w.0).filter(|n| n.name == "y").count()
    }

    /// For another order, a value is multiplied by 1, and such a type cannot be.
    #[test]
    fn cells_that_share_a_scale() {
        let mut dtypes = moonlet::dtype::DTypes::standard();
        dtypes.add(Grouped).unwrap();
        let file = read("dim t:16, h:2\nf(x : {t, h} grouped4(t)) -> {h, t}:\n  return x\n");
        let all = flatten_with(&file, Options::default(), &dtypes).unwrap_err();
        assert!(all[0].message.contains("cannot be added") && all[0].pos.byte().is_some(), "{all:?}");
    }
}
