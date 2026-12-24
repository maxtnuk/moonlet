//! What the layers of a `repeat` give besides the value that they pass on. It is one value for each layer until something reads all of
//! them: then it is a tensor with the axis of the layers in front, as in `last, all = repeat step over tok (x ; w)` and `all * 2`.

use super::body::{Body, Claim, Scope, Wish, Work};
use super::value::{Tensor, Val};
use super::{Checker, Reported, Res};
use crate::error::Problem;
use crate::flat::{Compute, LineName};
use crate::syntax::Pos;
use moonlet::dtype::{i32 as whole_numbers, Elem};
use std::rc::Rc;

#[derive(Debug, Clone)]
pub(super) struct Stack {
    pub(super) axis: String,
    /// The number of the first layer.
    pub(super) first: usize,
    pub(super) all: Rc<Vec<Val>>,
    /// What a line calls it, if one does.
    pub(super) named: Option<(Wish, LineName)>,
}

impl Stack {
    /// The number of the last layer. There is at least one.
    pub(super) fn last(&self) -> usize {
        self.first + self.all.len() - 1
    }

    pub(super) fn layer(&self, n: usize) -> Option<&Val> {
        n.checked_sub(self.first).and_then(|k| self.all.get(k))
    }
}

impl Checker<'_> {
    /// The values of all layers as one tensor. IR has no instruction that makes a new axis, so each is multiplied by a 1 that has an axis
    /// with one entry, and these are joined.
    pub(super) fn stacked(&mut self, s: &Stack, b: &mut Body, sc: &Scope, pos: Pos) -> Res<Tensor> {
        let mut each = vec![];
        for v in s.all.iter() {
            match v {
                Val::Tensor(t) => each.push(t.clone()),
                Val::Unknown => return Err(Reported),
                _ => return Err(self.fail(sc, pos, "a tensor is needed here, but this is a group of weights for each layer")),
            }
        }
        if self.sizes.get(&s.axis) != Some(&each.len()) {
            let p = Problem::error(pos, format!("this has only {} {} to {}, so it is no tensor with the axis {}", s.axis, s.first, s.last(), s.axis));
            return Err(self.report(p.help(format!("select one with [{}=number]", s.axis)), &sc.calls));
        }
        let ids: Vec<usize> = each.iter().map(|t| t.id).collect();
        if let Some(t) = b.stacks.get(&ids) {
            return Ok(t.clone());
        }
        let first = each[0].clone();
        if first.axes.contains(&s.axis) {
            return Err(self.fail(sc, pos, format!("the value of each layer has the axis {} already, so all of them are no tensor", s.axis)));
        }
        let elem = self.computed(sc, pos, &[&first])?;
        let mut w = Work { parts: vec![].into_iter(), body: b, scope: sc, wish: None };
        let (one, unit) = self.unit(&mut w, &s.axis, &first, pos, &elem)?;
        let front = |a: &str| std::iter::once(a.to_string()).chain(first.axes.iter().cloned()).collect::<Vec<_>>();
        let mut parts = vec![];
        for t in &each {
            self.whole(sc, w.body, t, pos)?;
            parts.push(self.tensor(&mut w, "part", pos, (front(&one), elem.clone()), vec![unit.id, t.id], |_, r| Compute::Outer(r[0].clone(), r[1].clone()))?.id);
        }
        w.wish = Some(match &s.named {
            Some((wish, _)) => wish.clone(),
            None => Wish { name: format!("{}{}all", sc.prefix, sc.line), claim: Claim::Made },
        });
        let made = if let [only] = parts[..] {
            // one layer: its part is all of the axis
            let (from, to) = (one, s.axis.clone());
            self.tensor(&mut w, "all", pos, (front(&s.axis), elem), vec![only], move |_, r| Compute::Rename { input: r[0].clone(), from: from.clone(), to: to.clone(), until: None, same: None })?
        } else {
            let (from, to) = (vec![one; parts.len()], s.axis.clone());
            self.tensor(&mut w, "all", pos, (front(&s.axis), elem), parts, move |_, r| Compute::Join { inputs: r.to_vec(), from: from.clone(), to: to.clone() })?
        };
        if let Some((_, line)) = &s.named {
            w.body.values[made.id].written.push(line.clone());
        }
        w.body.stacks.insert(ids, made.clone());
        Ok(made)
    }

    /// A 1 of this type that has an axis with one entry, called after `like`, and that axis. `t` does not have it, so the product of both is
    /// `t` with one axis more.
    pub(super) fn unit(&mut self, w: &mut Work, like: &str, t: &Tensor, pos: Pos, elem: &Elem) -> Res<(String, Tensor)> {
        // a name that is free, or that such an axis has already
        let free = |a: &String| !t.axes.contains(a) && a != like && (!self.known(a) || self.sizes.get(a) == Some(&1));
        let one = (1..).map(|n| format!("{like}_{n}")).find(free).expect("there are more numbers than axes");
        self.sizes.insert(one.clone(), 1);
        let of = one.clone();
        let position = self.tensor(w, "position", pos, (vec![one.clone()], whole_numbers()), vec![], move |_, _| Compute::Position { axis: of.clone() })?;
        let Val::Tensor(mut unit) = self.by(w, "offset", "one", pos, &position, 1.0)? else { return Err(Reported) };
        self.whole(w.scope, w.body, &unit, pos)?;
        if elem != unit.stored() {
            let to = elem.clone();
            unit = self.tensor(w, "one", pos, (vec![one.clone()], elem.clone()), vec![unit.id], move |_, r| Compute::Convert { input: r[0].clone(), to: to.clone() })?;
        }
        Ok((one, unit))
    }

    /// A value that something reads as it is: the layers of a stack become one tensor.
    pub(super) fn solid(&mut self, v: Val, b: &mut Body, sc: &Scope, pos: Pos) -> Res<Val> {
        if let Val::Stacked(s) = &v { self.stacked(s, b, sc, pos).map(Val::Tensor) } else { Ok(v) }
    }

    /// Makes one tensor, which is read afterwards.
    pub(super) fn tensor(&mut self, w: &mut Work, label: &str, pos: Pos, made: super::value::Made, reads: Vec<usize>, make: impl Fn(&[String], &[String]) -> Compute + 'static) -> Res<Tensor> {
        let Val::Tensor(t) = self.make(w, label, pos, made, reads, make)? else { return Err(Reported) };
        self.whole(w.scope, w.body, &t, pos)?;
        Ok(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flatten::tests::{checker, computed, messages, read, wish};
    use crate::flatten::usual;
    use crate::syntax::File;
    use moonlet::dtype;
    use test_case::test_case;

    /// Layers from `first` on, each a value with these axes.
    fn stack(b: &mut Body, first: usize, layers: usize, axes: &[&str], elem: dtype::Elem) -> Stack {
        let all = (0..layers).map(|_| Val::Tensor(computed(b, "s", axes, elem.clone()))).collect();
        Stack { axis: "l".into(), first, all: Rc::new(all), named: None }
    }

    #[test_case(0 => None; "before the first")]
    #[test_case(1 => Some(0); "the first")]
    #[test_case(2 => Some(1); "the last")]
    #[test_case(3 => None; "behind the last")]
    fn one_layer(n: usize) -> Option<usize> {
        let s = stack(&mut Body::default(), 1, 2, &[], usual());
        assert_eq!(s.last(), 2);
        s.layer(n).map(|v| if let Val::Tensor(t) = v { t.id } else { panic!("a tensor") })
    }

    /// The axis of the layers comes first, and only what is no whole number needs a 1 of another type.
    #[test_case("dim l:2, h:4", &["h"], usual() => Ok((vec!["l".to_string(), "h".into()], 6)); "a value for each layer")]
    #[test_case("dim l:2, h:4", &["h"], dtype::i32() => Ok((vec!["l".to_string(), "h".into()], 5)); "whole numbers")]
    #[test_case("dim l:2", &[], usual() => Ok((vec!["l".to_string()], 6)); "a number for each layer")]
    #[test_case("dim l:3, h:4", &["h"], usual() => Err("this has only l 0 to 1, so it is no tensor with the axis l".to_string()); "some of the layers")]
    #[test_case("dim l:2, h:4", &["h", "l"], usual() => Err("the value of each layer has the axis l already, so all of them are no tensor".to_string()); "the axis is there")]
    fn a_tensor_of_all_layers(dims: &str, axes: &[&str], elem: dtype::Elem) -> Result<(Vec<String>, usize), String> {
        let file = read(dims);
        let mut c = checker(&file);
        let (mut b, sc) = (Body::default(), c.scope("f"));
        let s = stack(&mut b, 0, 2, axes, elem);
        c.stacked(&s, &mut b, &sc, Pos::NONE).map(|t| (t.axes, b.steps.len())).map_err(|_| messages(&c).remove(0))
    }

    /// Whoever reads it again gets the same tensor. It is called as the line says.
    #[test]
    fn it_is_made_once() {
        let file = read("dim l:2, h:4");
        let mut c = checker(&file);
        let (mut b, sc) = (Body::default(), c.scope("f"));
        let line = LineName { function: "f".into(), name: "o".into(), pos: Pos::NONE };
        let s = Stack { named: Some((wish("o", Claim::Own), line)), ..stack(&mut b, 0, 2, &["h"], usual()) };
        let mut ids = [0, 1].map(|_| if let Ok(Val::Tensor(t)) = c.solid(Val::Stacked(s.clone()), &mut b, &sc, Pos::NONE) { t.id } else { panic!("a tensor") });
        assert_eq!((ids[0], b.steps.len()), (ids[1], 6));
        assert_eq!((b.values[ids[0]].wish.name.as_str(), b.values[ids[0]].written.len()), ("o", 1));
        // other values are another tensor
        let other = stack(&mut b, 0, 2, &["h"], usual());
        ids[1] = c.stacked(&other, &mut b, &sc, Pos::NONE).map(|t| t.id).unwrap_or_default();
        assert_ne!(ids[0], ids[1]);
    }

    /// The axis with one entry does not take the name of another one.
    #[test_case("dim l:2, h:4", &["h"] => "l_1"; "free")]
    #[test_case("dim l:2, l_1:4", &["l_1"] => "l_2"; "an axis of the value")]
    #[test_case("dim l:2, l_1:1", &["l_1"] => "l_2"; "an axis of the value with one entry")]
    #[test_case("dim l:2, h:4, l_1:4", &["h"] => "l_2"; "an axis of something else")]
    fn the_name_of_the_new_axis(dims: &str, axes: &[&str]) -> String {
        let file = read(dims);
        let mut c = checker(&file);
        let (mut b, sc) = (Body::default(), c.scope("f"));
        let s = stack(&mut b, 0, 2, axes, usual());
        assert!(c.stacked(&s, &mut b, &sc, Pos::NONE).is_ok());
        b.values[2].axes[0].clone()
    }

    /// Weights that are looked up in each layer are no tensor.
    #[test]
    fn a_group_for_each_layer() {
        let file = File::default();
        let mut c = checker(&file);
        let (mut b, sc) = (Body::default(), c.scope("f"));
        let s = Stack { axis: "l".into(), first: 0, all: Rc::new(vec![Val::Group(Rc::new(vec![]))]), named: None };
        assert!(c.stacked(&s, &mut b, &sc, Pos::NONE).is_err());
        assert_eq!(messages(&c), ["a tensor is needed here, but this is a group of weights for each layer"]);
    }
}
