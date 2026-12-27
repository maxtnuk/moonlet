//! `cut` and `join`. What is checked here holds for every machine; whether a division over devices fits is for the compiler to say.

use super::body::{Scope, Work};
use super::value::{Tensor, Val};
use super::{Checker, Res};
use crate::error::Problem;
use crate::flat::Compute;
use crate::syntax::{AxisSize, Expr, Ident, Pos};
use moonlet::dtype::Elem as Stored;
use moonlet::shapes::{self, Row};
use moonlet::Name;

impl<'a> Checker<'a> {
    /// `cut(m, mix -> pre:4, post:4, rest)`. The parts are all of the axis, in this order, so one size can be left out.
    pub(super) fn cut(&mut self, e: &Expr, value: &Expr, axis: &Ident, to: &[AxisSize], w: &mut Work) -> Res<Vec<Val>> {
        let sc = w.scope;
        let (t, new) = self.apart(value, axis, to, "cut", w)?;
        let old = sc.axis(axis);
        let sizes: Vec<Option<usize>> = new.iter().map(|(_, a)| self.sizes.get(a).copied()).collect();
        let open: Vec<usize> = (0..new.len()).filter(|k| sizes[*k].is_none()).collect();
        let written = || new.iter().zip(&sizes).map(|((_, a), n)| n.map_or(a.clone(), |n| format!("{a}:{n}"))).collect::<Vec<_>>().join(", ");
        let Some(known) = sum(sizes.iter().flatten()) else {
            return Err(self.fail(sc, axis.pos, format!("the sum of `{}` is too large", written())));
        };
        match (self.sizes.get(&old).copied(), &open[..]) {
            (Some(n), []) if n != known => {
                let p = Problem::error(axis.pos, format!("`{old}` has the size {n}, but `{}` have the sum {known}", written()));
                return Err(self.report(p.help("the parts are all of the axis: name also those that nothing reads. One size can be left out, and it is computed"), &sc.calls));
            }
            (Some(n), [_]) if known >= n => {
                return Err(self.fail(sc, axis.pos, format!("`{old}` has the size {n}, so nothing is left for `{}`: `{}`", new[open[0]].1, written())));
            }
            (Some(n), [k]) if !self.symbolic.contains(&new[*k].1) => {
                self.sizes.insert(new[*k].1.clone(), n - known);
            }
            (Some(_), [_, second, ..]) => {
                return Err(self.fail(sc, new[*second].0.pos, format!("only one size can be left out, but there are several: `{}`", written())));
            }
            (None, []) if !self.symbolic.contains(&old) => {
                self.sizes.insert(old.clone(), known);
            }
            _ => {}
        }
        let mut made = vec![];
        for (at, a) in &new {
            let axes: Vec<String> = t.axes.iter().map(|x| if *x == old { a } else { x }.clone()).collect();
            let elem = self.along_new(sc, at.pos, t.stored(), &old, a)?;
            self.can_store(&elem, &axes, &format!("the part `{a}`"), at.pos, sc)?;
            made.push((axes, elem));
        }
        let to: Vec<_> = new.into_iter().map(|(_, a)| (self.sizes.get(&a).copied(), a)).map(|(n, a)| (a, n)).collect();
        self.make_all(w, "cut", e.pos, made, vec![t.id], move |_, r| Compute::Cut { input: r[0].clone(), from: old.clone(), to: to.clone() })
    }

    /// `join(near, far, win, pick -> at)`. The axes are in the order of the first value, with the new one in the place of `win`.
    pub(super) fn join(&mut self, e: &Expr, values: &[Expr], axes: &[Ident], to: &Ident, w: &mut Work) -> Res<Val> {
        let sc = w.scope;
        let all: Vec<Res<Tensor>> = values.iter().map(|v| self.one(v, w)).collect();
        let all: Vec<Tensor> = all.into_iter().collect::<Res<_>>()?;
        let old: Vec<String> = axes.iter().map(|a| sc.axis(a)).collect();
        let new = sc.axis(to);
        if all.len() < 2 {
            let p = Problem::error(e.pos, "`join` needs at least two values");
            return Err(self.report(p.help(format!("for another name write `rename(…, {} -> {to})`", axes[0])), &sc.calls));
        }
        for (t, (at, a)) in all.iter().zip(axes.iter().zip(&old)) {
            if !t.axes.contains(a) {
                return Err(self.no_axis(sc, at, "the value", &t.axes));
            }
            self.new_axes(sc, t, std::slice::from_ref(a), &[(to, new.clone())])?;
            self.not_bounded(sc, at, a, "joined with others")?;
        }
        self.not_bounded(sc, to, &new, "made by `join`")?;
        let others = |k: usize| all[k].axes.iter().filter(|x| **x != old[k]).cloned().collect::<Vec<_>>();
        let first = others(0);
        let elem = self.along_new(sc, axes[0].pos, all[0].stored(), &old[0], &new)?;
        for (k, v) in values.iter().enumerate().skip(1) {
            let these = others(k);
            if these.len() != first.len() || !these.iter().all(|a| first.contains(a)) {
                let one = Row::new("first", &all[0].axes).wrong(|a| a != old[0] && !these.iter().any(|x| x == a));
                let this = Row::new("this", &all[k].axes).wrong(|a| a != old[k] && !first.iter().any(|x| x == a));
                let p = Problem::shapes(v.pos, (shapes::instead("this value in `join`", &one, &this), vec![one, this]));
                return Err(self.report(p.help("joined values have the same axes beside those that are joined"), &sc.calls));
            }
            if self.along_new(sc, axes[k].pos, all[k].stored(), &old[k], &new)? != elem {
                let message = format!("joined values have one element type, but the first one is `{}` and this one `{}`", all[0].stored(), all[k].stored());
                return Err(self.unfit(sc, v.pos, message, "nothing is converted by itself; write `convert(…, to=…)`"));
            }
        }
        self.joined_size(&old, (to, &new), sc)?;
        let made: Vec<String> = all[0].axes.iter().map(|a| if *a == old[0] { &new } else { a }.clone()).collect();
        self.can_store(&elem, &made, "the joined value", e.pos, sc)?;
        let reads = all.iter().map(|t| t.id).collect();
        self.make(w, &new.clone(), e.pos, (made, elem), reads, move |_, r| Compute::Join { inputs: r.to_vec(), from: old.clone(), to: new.clone() })
    }

    /// `new` gets the sum of the sizes of `old`, or has it already.
    fn joined_size(&mut self, old: &[String], (to, new): (&Ident, &str), sc: &Scope) -> Res<()> {
        let sizes: Option<Vec<usize>> = old.iter().map(|a| self.sizes.get(a).copied()).collect();
        if let Some(sizes) = sizes {
            let written = || old.iter().zip(&sizes).map(|(a, n)| format!("{a}:{n}")).collect::<Vec<_>>().join(", ");
            match (sum(&sizes), self.sizes.get(new).copied()) {
                (None, _) => return Err(self.fail(sc, to.pos, format!("the sum of `{}` is too large", written()))),
                (Some(n), Some(m)) if n != m => {
                    return Err(self.fail(sc, to.pos, format!("`{}` have the sum {n}, but `{new}` has the size {m}", written())));
                }
                (Some(n), None) if !self.symbolic.contains(new) => drop(self.sizes.insert(new.to_string(), n)),
                _ => {}
            }
        }
        Ok(())
    }

    fn along_new(&mut self, sc: &Scope, pos: Pos, elem: &Stored, old: &str, new: &str) -> Res<Stored> {
        let mut elem = elem.clone();
        if elem.dtype.has_single_scale() {
            let message = format!("all cells of `{elem}` share a scale, so a value cannot be cut or joined");
            return Err(self.unfit(sc, pos, message, "write `convert(…, to=…)` before"));
        }
        if elem.along.as_ref().is_some_and(|a| a.as_str() == old) {
            elem.along = Some(Name::new(new).expect("the names of axes are names in the IR too"));
        }
        Ok(elem)
    }
}

/// `None` if it is too large.
fn sum<'n>(all: impl IntoIterator<Item = &'n usize>) -> Option<usize> {
    all.into_iter().try_fold(0usize, |n, k| n.checked_add(*k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flatten::tests::{checker, computed, expression, ok, read, Grouped};
    use crate::flatten::body::Body;
    use crate::flatten::{usual, Options};
    use moonlet::dtype::DTypes;
    use test_case::test_case;

    /// An axis whose size is a text keeps it, also where a number would follow for it.
    #[test_case("b:4, c:3", "cut(x, b -> c, a)"; "what is left of an axis")]
    #[test_case("b:4, e:3", "join(x, y, b, e -> a)"; "a sum")]
    fn a_symbol_stays(dims: &str, text: &str) {
        let (file, e) = (read(&format!("dim {dims}\ndim a : R")), expression(text));
        let mut c = checker(&file);
        let (mut b, mut sc) = (Body::default(), c.scope("f"));
        sc.vars.insert("x".into(), Val::Tensor(computed(&mut b, "x", &["b", "h"], usual())));
        sc.vars.insert("y".into(), Val::Tensor(computed(&mut b, "y", &["h", "e"], usual())));
        ok(c.eval(&e, &mut b, &sc, None));
        assert_eq!(c.said("a"), "`R`");
    }

    /// Sixteen cells along `f` share a scale: the groups follow the axis, and no part has a piece of one.
    #[test_case("cut(x, f -> a:16, b)", Some(&["a", "b"]); "whole groups")]
    #[test_case("cut(x, f -> a:8, b)", None; "a part of a group")]
    #[test_case("cut(x, h -> a:1, b)", Some(&["f", "f"]); "another axis is cut")]
    #[test_case("join(x, y, f, g -> a)", Some(&["a"]); "groups along the joined axis")]
    #[test_case("join(x, z, f, g -> a)", None; "groups along different axes")]
    fn cells_that_share_a_scale(text: &str, want: Option<&[&str]>) {
        let mut dtypes = DTypes::standard();
        dtypes.add(Grouped).unwrap();
        let (file, e) = (read("dim f:48, g:16, h:16"), expression(text));
        let mut c = Checker::new(&file, Options::default(), &dtypes);
        c.declarations();
        let grouped = |along| Stored { dtype: dtypes.find("grouped4").unwrap(), along: Name::new(along) };
        let (mut b, mut sc) = (Body::default(), c.scope("f"));
        for (name, axis, along) in [("x", "f", "f"), ("y", "g", "g"), ("z", "g", "h")] {
            sc.vars.insert(name.into(), Val::Tensor(computed(&mut b, name, &["h", axis], grouped(along))));
        }
        let made = c.eval(&e, &mut b, &sc, None).ok();
        let along = made.map(|all| all.iter().map(|v| if let Val::Tensor(t) = v { t.stored().along.as_ref().unwrap().to_string() } else { panic!() }).collect::<Vec<_>>());
        assert_eq!(along, want.map(|w| w.iter().map(|a| a.to_string()).collect()));
    }

    struct OneScale;

    impl moonlet::DType for OneScale {
        fn name(&self) -> &str {
            "one_scale"
        }
        fn bytes(&self, cells: u64) -> u64 {
            cells + 4
        }
        fn has_single_scale(&self) -> bool {
            true
        }
        fn supports_addition(&self) -> bool {
            false
        }
        fn precision(&self) -> moonlet::dtype::Precision {
            moonlet::dtype::Precision::Digits(2)
        }
    }

    /// A part would have to keep a scale that is chosen from cells which it does not have.
    #[test_case("cut(x, h -> a:1, b)"; "cut")]
    #[test_case("join(x, x, h, h -> a)"; "joined")]
    fn one_scale_for_all_cells(text: &str) {
        let mut dtypes = DTypes::standard();
        dtypes.add(OneScale).unwrap();
        let (file, e) = (read("dim h:4"), expression(text));
        let mut c = Checker::new(&file, Options::default(), &dtypes);
        c.declarations();
        let elem = Stored { dtype: dtypes.find("one_scale").unwrap(), along: None };
        let (mut b, mut sc) = (Body::default(), c.scope("f"));
        sc.vars.insert("x".into(), Val::Tensor(computed(&mut b, "x", &["h"], elem)));
        assert!(c.eval(&e, &mut b, &sc, None).is_err());
    }

    #[test_case(&[3, 4] => Some(7); "a sum")]
    #[test_case(&[usize::MAX, 1] => None; "too large")]
    fn sums(all: &[usize]) -> Option<usize> {
        sum(all)
    }
}
