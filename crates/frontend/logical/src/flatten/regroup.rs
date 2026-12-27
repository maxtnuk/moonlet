//! `unflatten` and `flatten`. What is checked here holds for every machine; whether a division over devices fits is for the compiler to say.

use super::body::{Scope, Work};
use super::value::{Tensor, Val};
use super::{Checker, Res};
use crate::error::{shape, Problem};
use crate::flat::Compute;
use crate::syntax::{AxisSize, Expr, Ident, Pos};
use moonlet::Name;
use moonlet::dtype::Elem as Stored;

impl<'a> Checker<'a> {
    /// The new axes must all be different, and not in the value. `gone`: the old ones, which the value does not have any more.
    pub(super) fn new_axes(&mut self, sc: &Scope, t: &Tensor, gone: &[String], new: &[(&Ident, String)]) -> Res<()> {
        for (k, (at, a)) in new.iter().enumerate() {
            if new[..k].iter().any(|(_, b)| a == b) {
                return Err(self.fail(sc, at.pos, format!("`{a}` is there twice")));
            }
            if t.axes.contains(a) {
                let p = Problem::error(at.pos, format!("the value has an axis `{a}` already: `{}`", shape(&t.axes)));
                let p = if gone.contains(a) { p.help("give the new axis another name: an axis has one size in the whole file") } else { p };
                return Err(self.report(p, &sc.calls));
            }
        }
        Ok(())
    }

    /// Cells that share a scale must still be neighbours along one axis. If they do along `f`, `flatten(x, h, f -> b)` keeps them
    /// together, and `flatten(x, f, h -> b)` puts them `h` cells apart.
    fn still_together(&mut self, sc: &Scope, pos: Pos, t: &Tensor, old: &[String], new: &[String]) -> Res<Stored> {
        let mut elem = t.stored().clone();
        let Some(along) = elem.along.as_ref().map(|a| a.to_string()).filter(|a| old.contains(a)) else { return Ok(elem) };
        let (block, kind) = (elem.dtype.block_size(), elem.dtype.name().to_string());
        // of several axes, neighbours are along the last one that has more than one entry
        let least = |all: &[String]| all.iter().rev().find(|a| self.sizes.get(*a) != Some(&1)).or(all.last()).cloned();
        let several = if old.len() > 1 { old } else { new };
        let last = least(several).unwrap_or_default();
        if (old.len() > 1 && last != along) || self.sizes.get(&last).is_some_and(|n| !n.is_multiple_of(block)) {
            let p = Problem::error(pos, format!("{block} neighbouring cells of `{kind}` along `{along}` share a scale, and they have to stay together"));
            return Err(self.report(p.help(format!("the last of the axes has to hold a multiple of {block} of them; or write `convert(…, to=…)` before")), &sc.calls));
        }
        let to = if old.len() > 1 { &new[0] } else { &last };
        elem.along = Some(Name::new(to).expect("the names of axes are names in the IR too"));
        Ok(elem)
    }

    /// Not for an axis whose size is known only when the program starts.
    pub(super) fn not_bounded(&mut self, sc: &Scope, at: &Ident, axis: &str, what: &str) -> Res<()> {
        let Some(max) = self.bounds.get(axis) else { return Ok(()) };
        let p = Problem::error(at.pos, format!("`{axis}` cannot be {what}: its size is known only when the program starts (at most {max})"));
        Err(self.report(p.help(format!("use another axis, or write a number in the `dim` line of `{axis}`")), &sc.calls))
    }

    /// The value that is divided along `axis`, and the new axes as they are written and as they are called here.
    pub(super) fn apart<'e>(&mut self, value: &Expr, axis: &Ident, to: &'e [AxisSize], what: &str, w: &mut Work) -> Res<(Tensor, Vec<(&'e Ident, String)>)> {
        let sc = w.scope;
        let t = self.one(value, w)?;
        let old = sc.axis(axis);
        if !t.axes.contains(&old) {
            return Err(self.no_axis(sc, axis, "the value", &t.axes));
        }
        let new: Vec<(&Ident, String)> = to.iter().map(|a| (&a.axis, sc.axis(&a.axis))).collect();
        if new.len() < 2 {
            let p = Problem::error(to[0].axis.pos, format!("`{what}` makes at least two axes"));
            return Err(self.report(p.help(format!("for another name write `rename(…, {axis} -> {})`", to[0].axis)), &sc.calls));
        }
        self.new_axes(sc, &t, std::slice::from_ref(&old), &new)?;
        self.not_bounded(sc, axis, &old, "taken apart")?;
        for (at, a) in &new {
            self.not_bounded(sc, at, a, &format!("made by `{what}`"))?;
        }
        for (a, (at, name)) in to.iter().zip(&new) {
            if let Some(n) = a.size {
                self.size(at, name, n)?;
            }
        }
        Ok((t, new))
    }

    /// `unflatten(x, hidden -> head:4, hd)`
    pub(super) fn unflatten(&mut self, e: &Expr, value: &Expr, axis: &Ident, to: &[AxisSize], w: &mut Work) -> Res<Val> {
        let sc = w.scope;
        let (t, new) = self.apart(value, axis, to, "unflatten", w)?;
        let old = sc.axis(axis);
        let sizes: Vec<Option<usize>> = new.iter().map(|(_, a)| self.sizes.get(a).copied()).collect();
        let open: Vec<usize> = (0..new.len()).filter(|k| sizes[*k].is_none()).collect();
        let written = || new.iter().zip(&sizes).map(|((_, a), n)| n.map_or(a.clone(), |n| format!("{a}:{n}"))).collect::<Vec<_>>().join(", ");
        let Some(known) = sizes.iter().flatten().try_fold(1usize, |n, k| n.checked_mul(*k)) else {
            return Err(self.fail(sc, axis.pos, format!("the product of `{}` is too large", written())));
        };
        match (self.sizes.get(&old).copied(), &open[..]) {
            (Some(n), []) if n != known => {
                let p = Problem::error(axis.pos, format!("`{old}` has the size {n}, but `{}` have the product {known}", written()));
                return Err(self.report(p.help("leave out one of the sizes, and it is computed"), &sc.calls));
            }
            (Some(n), [_]) if known == 0 || !n.is_multiple_of(known) => {
                return Err(self.fail(sc, axis.pos, format!("`{old}` has the size {n}, which does not divide by {known}: `{}`", written())));
            }
            (Some(n), [k]) if !self.symbolic.contains(&new[*k].1) => {
                self.sizes.insert(new[*k].1.clone(), n / known);
            }
            (Some(_), [_, second, ..]) => {
                return Err(self.fail(sc, new[*second].0.pos, format!("only one size can be left out, but there are several: `{}`", written())));
            }
            (None, []) if !self.symbolic.contains(&old) => {
                self.sizes.insert(old.clone(), known);
            }
            _ => {}
        }
        let names: Vec<String> = new.into_iter().map(|(_, a)| a).collect();
        let axes = t.axes.iter().flat_map(|a| if *a == old { names.clone() } else { vec![a.clone()] }).collect();
        let to: Vec<_> = names.iter().map(|a| (a.clone(), self.sizes.get(a).copied())).collect();
        let elem = self.still_together(sc, axis.pos, &t, std::slice::from_ref(&old), &names)?;
        self.make(w, &names.join("_"), e.pos, (axes, elem), vec![t.id], move |_, r| Compute::Unflatten { input: r[0].clone(), from: old.clone(), to: to.clone() })
    }

    /// `flatten(h, head, hd -> hidden)`. The new axis is where the first of the old ones was.
    pub(super) fn flatten(&mut self, e: &Expr, value: &Expr, axes: &[Ident], to: &Ident, w: &mut Work) -> Res<Val> {
        let sc = w.scope;
        let t = self.one(value, w)?;
        let old: Vec<String> = axes.iter().map(|a| sc.axis(a)).collect();
        for (k, (at, a)) in axes.iter().zip(&old).enumerate() {
            if !t.axes.contains(a) {
                return Err(self.no_axis(sc, at, "the value", &t.axes));
            }
            if old[..k].contains(a) {
                return Err(self.fail(sc, at.pos, format!("`{a}` is there twice")));
            }
        }
        let new = sc.axis(to);
        if old.len() < 2 {
            let p = Problem::error(axes[0].pos, "`flatten` needs at least two axes");
            return Err(self.report(p.help(format!("for another name write `rename(…, {} -> {to})`", axes[0])), &sc.calls));
        }
        self.new_axes(sc, &t, &old, &[(to, new.clone())])?;
        for (at, a) in axes.iter().zip(&old).chain([(to, &new)]) {
            self.not_bounded(sc, at, a, "put together with others")?;
        }
        let sizes: Option<Vec<usize>> = old.iter().map(|a| self.sizes.get(a).copied()).collect();
        if let Some(sizes) = sizes {
            let written = || old.iter().zip(&sizes).map(|(a, n)| format!("{a}:{n}")).collect::<Vec<_>>().join(", ");
            match (sizes.iter().try_fold(1usize, |n, k| n.checked_mul(*k)), self.sizes.get(&new).copied()) {
                (None, _) => return Err(self.fail(sc, to.pos, format!("the product of `{}` is too large", written()))),
                (Some(n), Some(m)) if n != m => {
                    return Err(self.fail(sc, to.pos, format!("`{}` have the product {n}, but `{new}` has the size {m}", written())));
                }
                (Some(n), None) if !self.symbolic.contains(&new) => drop(self.sizes.insert(new.clone(), n)),
                _ => {}
            }
        }
        let made = t.axes.iter().filter(|a| !old[1..].contains(a)).map(|a| if *a == old[0] { new.clone() } else { a.clone() }).collect();
        let elem = self.still_together(sc, axes[0].pos, &t, &old, std::slice::from_ref(&new))?;
        self.make(w, &new.clone(), e.pos, (made, elem), vec![t.id], move |_, r| Compute::Flatten { input: r[0].clone(), from: old.clone(), to: new.clone() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flatten::tests::{checker, computed, expression, ok, read, strings, Grouped};
    use crate::flatten::body::Body;
    use crate::flatten::{usual, Options};
    use moonlet::dtype::DTypes;
    use test_case::test_case;

    /// Sixteen cells along `f` share a scale, and they are not together any more.
    #[test_case("a:1, b:1", &["f"], &["a", "b"]; "one entry in each part")]
    #[test_case("f:16", &["f", "h"], &["b"]; "the last axis can have several entries")]
    fn cells_that_share_a_scale(dims: &str, old: &[&str], new: &[&str]) {
        let mut dtypes = DTypes::standard();
        dtypes.add(Grouped).unwrap();
        let file = read(&format!("dim {dims}"));
        let mut c = Checker::new(&file, Options::default(), &dtypes);
        c.declarations();
        let grouped = Stored { dtype: dtypes.find("grouped4").unwrap(), along: Name::new("f") };
        let t = computed(&mut Body::default(), "x", &["t", "h", "f"], grouped);
        let sc = c.scope("f");
        assert!(c.still_together(&sc, Pos::NONE, &t, &strings(old), &strings(new)).is_err());
    }

    /// An axis whose size is a text keeps it, also where a number would follow for it.
    #[test_case("b:4, c:2", "unflatten(x, b -> c, a)"; "what is left of an axis")]
    #[test_case("b:4, e:3", "flatten(x, b, e -> a)"; "a product")]
    fn a_symbol_stays(dims: &str, text: &str) {
        let (file, e) = (read(&format!("dim {dims}\ndim a : R")), expression(text));
        let mut c = checker(&file);
        let (mut b, mut sc) = (Body::default(), c.scope("f"));
        sc.vars.insert("x".into(), Val::Tensor(computed(&mut b, "x", &["b", "e"], usual())));
        ok(c.eval(&e, &mut b, &sc, None));
        assert_eq!(c.said("a"), "`R`");
    }
}
