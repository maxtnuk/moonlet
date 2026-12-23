//! Element types: which one a value has, and what can be done with it.

use super::body::Scope;
use super::value::Tensor;
use super::{Checker, Reported, Res};
use crate::error::{shape, some, Problem};
use crate::syntax::{Elem, Pos};
use moonlet::dtype::{self, Elem as Stored};
use moonlet::Name;

impl<'a> Checker<'a> {
    /// Element types that do not fit each other.
    pub(super) fn unfit(&mut self, sc: &Scope, pos: Pos, message: String, help: &str) -> Reported {
        if self.assumed { Reported } else { self.report(Problem::error(pos, message).help(help), &sc.calls) }
    }
    /// Looks one up.
    pub(super) fn elem(&mut self, e: &Elem, sc: &Scope) -> Res<Stored> {
        let name = e.dtype.as_str();
        let Some(dtype) = self.dtypes.find(name) else {
            let all = self.dtypes.names();
            let message = format!("there is no element type {name}. There are {}", some(all.iter().copied()));
            return Err(self.unknown(&sc.calls, e.dtype.pos, message, name, all.into_iter()));
        };
        match (&e.along, dtype.block()) {
            (Some(a), 1) => return Err(self.fail(sc, a.pos, format!("every cell of {name} is stored by itself, so it is written without ({a})"))),
            (None, n) if n > 1 => return Err(self.fail(sc, e.dtype.pos, format!("{n} cells of {name} share a scale, so it has to say along which axis: {name}(<axis>)"))),
            _ => {}
        }
        let along = e.along.as_ref().map(|a| Name::new(&sc.axis(a)).expect("the names of axes are names in the IR too"));
        Ok(Stored { dtype, along })
    }
    /// Whether a value with these axes can be stored like this.
    pub(super) fn can_store(&mut self, e: &Stored, axes: &[String], what: &str, pos: Pos, sc: &Scope) -> Res<()> {
        let Some(a) = e.along.as_ref().map(|a| a.as_str()) else { return Ok(()) };
        if !axes.iter().any(|x| x == a) {
            return Err(self.fail(sc, pos, format!("{what} is {}, without the axis {a}, along which cells of {} share a scale", shape(axes), e.dtype.name())));
        }
        let block = e.dtype.block();
        if let Some(max) = self.bounds.get(a) {
            let message = format!("{block} neighbouring cells of {} share a scale, but the size of {a} is known only when the program starts (at most {max}), so the last group can be incomplete", e.dtype.name());
            return Err(self.unfit(sc, pos, message, &format!("use another axis for the groups, or write a number in the dim line of {a}")));
        }
        match self.sizes.get(a) {
            Some(n) if !n.is_multiple_of(block) => Err(self.fail(sc, pos, format!("{block} neighbouring cells of {} share a scale, and the {n} entries of {a} do not make whole groups", e.dtype.name()))),
            _ => Ok(()),
        }
    }
    /// The element type of what is computed from these: that of all whose values can be added.
    pub(super) fn computed(&mut self, sc: &Scope, pos: Pos, from: &[&Tensor]) -> Res<Stored> {
        let mut adds = from.iter().map(|t| t.stored()).filter(|e| e.dtype.adds());
        match (adds.next(), adds.next()) {
            (Some(a), Some(b)) if a != b => Err(self.unfit(sc, pos, format!("the left side is {a} and the right side is {b}"), &format!("nothing is converted by itself; write convert(…, to={a}) or convert(…, to={b})"))),
            (Some(a), _) => Ok(a.clone()),
            (None, _) => {
                let e = from[0].stored();
                Err(self.unfit(sc, pos, format!("the values of {e} cannot be added, so nothing says which element type the result has"), "convert one operand first, as in convert(…, to=f32)"))
            }
        }
    }
    /// The numbers of entries have to be whole.
    pub(super) fn positions(&mut self, sc: &Scope, pos: Pos, ids: &Tensor, axis: &str) -> Res<()> {
        let e = ids.stored();
        if e.dtype.precision() == dtype::Precision::Whole {
            return Ok(());
        }
        Err(self.unfit(sc, pos, format!("these are numbers of entries of {axis}, so they have to be whole numbers, but are {e}"), "write the element type where they come in, as in ids : {tok} i32"))
    }
    /// Each layer or reader gets one entry of `axis`.
    pub(super) fn can_divide(&mut self, sc: &Scope, pos: Pos, t: &Tensor, axis: &str) -> Res<()> {
        match &t.elem {
            Some(e) if e.along.as_ref().is_some_and(|a| a.as_str() == axis) => {
                Err(self.fail(sc, pos, format!("one entry of {axis} cannot be read by itself, because cells of {} share a scale along it", e.dtype.name())))
            }
            _ => Ok(()),
        }
    }
}
