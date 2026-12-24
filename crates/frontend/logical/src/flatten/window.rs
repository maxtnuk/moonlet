//! `window`: for each entry of an axis its neighbours, as an axis of their own.

use super::body::Work;
use super::value::Val;
use super::{Checker, Res};
use crate::error::Problem;
use crate::flat::Compute;
use crate::syntax::{AxisSize, Expr, Ident, Reach};

impl<'a> Checker<'a> {
    /// `window(x, row -> out, a:3, stride=2, before=1, after=1)`. The axes of the windows come first, as those of the numbers in a lookup.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn window(&mut self, e: &Expr, value: &Expr, axis: &Ident, to: &Ident, by: &AxisSize, reach: Reach, w: &mut Work) -> Res<Val> {
        let sc = w.scope;
        let t = self.one(value, w)?;
        let (old, out, inner) = (sc.axis(axis), sc.axis(to), sc.axis(&by.axis));
        if !t.axes.contains(&old) {
            return Err(self.no_axis(sc, axis, "the value", &t.axes));
        }
        // the windows can have the name of the axis that they are made of, if there are as many
        let new = [(to, out.clone()), (&by.axis, inner.clone())];
        if inner == old || inner == out {
            return Err(self.fail(sc, by.axis.pos, format!("the entries of a window need an axis of their own, and {inner} is another one here")));
        }
        self.new_axes(sc, &t, &[], &new[usize::from(out == old)..])?;
        self.not_bounded(sc, &by.axis, &inner, "the inside of a window")?;
        if let Some(n) = by.size {
            self.size(&by.axis, &inner, n)?;
        }
        let Some(n) = self.sizes.get(&inner).copied() else {
            let p = Problem::error(by.axis.pos, format!("window has to know how many entries {inner} has"));
            return Err(self.report(p.help(format!("write {inner}:<number>")), &sc.calls));
        };
        let as_many = || {
            let span = reach.span(n).unwrap_or(n);
            format!("for as many windows as entries of {old}, without a stride, before= and after= have to be {} together", span - 1)
        };
        if let Some(max) = self.bounds.get(&old).copied() {
            // then the size does not matter: a window ends where its entry is
            if out != old || reach.stride != 1 || reach.after != 0 || reach.windows(max, n) != Some(max) {
                let before = reach.span(n).unwrap_or(n) - 1;
                let p = Problem::error(axis.pos, format!("the size of {old} is known only when the program starts (at most {max}), so only windows that end at each entry are possible"));
                return Err(self.report(p.help(format!("write window(…, {axis} -> {axis}, {}:{n}, before={before}), or a number in the dim line of {old}", by.axis)), &sc.calls));
            }
        } else {
            self.not_bounded(sc, to, &out, "made by window")?;
            let Some(size) = self.sizes.get(&old).copied() else {
                let p = Problem::error(axis.pos, format!("the size of {old} is not known, so the windows cannot be counted"));
                return Err(self.report(p.help(format!("write dim {old}:<number>")), &sc.calls));
            };
            let Some(count) = reach.windows(size, n) else {
                return Err(self.fail(sc, axis.pos, format!("no window of {} entries fits on {old}, which has {size} and {} around them", reach.span(n).unwrap_or(n), reach.before.saturating_add(reach.after))));
            };
            match self.sizes.get(&out).copied() {
                Some(m) if m != count => {
                    let p = Problem::error(to.pos, format!("there are {count} windows on {old}, which has {size} entries, but {out} has the size {m}"));
                    return Err(self.report(p.help(if m == size { as_many() } else { "leave out the size of the new axis, and it is computed".into() }), &sc.calls));
                }
                None if !self.symbolic.contains(&out) => drop(self.sizes.insert(out.clone(), count)),
                _ => {}
            }
        }
        let elem = self.computed(sc, e.pos, &[&t])?;
        let axes = [out.clone(), inner.clone()].into_iter().chain(t.axes.iter().filter(|a| **a != old).cloned()).collect();
        self.make(w, "window", e.pos, (axes, elem), vec![t.id], move |_, r| Compute::Window { input: r[0].clone(), from: old.clone(), to: out.clone(), by: (inner.clone(), n), reach })
    }
}
